"""TF-IDF distribué PySpark et pont léger de vectorisation de requêtes.

Différence assumée et documentée par rapport aux autres estimateurs TF-IDF :

- ``pyspark.ml.feature.IDF`` (MLlib) calcule ``idf = ln((m + 1) / (df + 1))`` (sans ``+ 1``
  additionnel externe) et ``CountVectorizer`` est un vectoriseur de sacs de mots différent
  du projet (tokenisation MLlib, sans lemmatisation ni n-grammes configurés ici).
- Le projet utilise côté local scikit-learn ``TfidfVectorizer`` (``smooth_idf=True``,
  ``sublinear_tf=True``, ``norm='l2'``). Pour que le TF-IDF distribué produise les mêmes
  poids sur les mêmes termes que ``TfidfModel``, ce module implémente en **DataFrame
  PySpark natif** (``explode``, ``groupBy``, jointure ``broadcast`` du vocabulaire,
  fonctions fenêtres) les formules exactes de scikit-learn :
    - IDF lissé : ``idf(t) = ln((1 + N) / (1 + df(t))) + 1`` (où ``N`` est le nombre total
      de documents du corpus, y compris ceux sans terme retenu) ;
    - TF sublinéaire : ``tf_weight(tf) = 1 + ln(tf)`` (ou ``tf`` si ``sublinear_tf=False``) ;
    - poids : ``w(t, d) = tf_weight(tf(t, d)) * idf(t)`` puis normalisation L2 par document
      (``norm='l2'``).
  La précision de calcul Spark est ``double`` (64 bits) contre ``float32`` côté
  ``TfidfModel`` (écart relatif typique < 1e-6).

Ce qui est collecté vers le driver : **uniquement** le nombre total de documents (un
scalaire) et la petite table vocabulaire/IDF (au plus ``max_features`` lignes, par défaut
120 000 entrées ≈ quelques dizaines de Mo). La matrice terme-document et la table des
fréquences document-terme **ne sont jamais collectées** : le calcul des mots-clés top-k de
chaque document et la table ``tfidf_keywords`` sont intégralement calculés et écrits en
Parquet par Spark.
"""

from __future__ import annotations

import math
from collections import Counter
from numbers import Integral
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from src.config import Config, load_config
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.text_cleaning import clean_text
from src.preprocessing.tokenization import extract_ngrams, tokenize
from src.utils.file_utils import read_json, write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

IDF_FORMULA = "ln((1 + N) / (1 + df)) + 1"
TF_FORMULA_SUBLINEAR = "1 + ln(tf)"
MODEL_FILENAME = "spark_tfidf_model.json"


class SparkTfidfQueryModel:
    """Pont léger côté requête pour un TF-IDF calculé en distribué par Spark.

    Nécessite uniquement le vocabulaire et les poids IDF sauvegardés (aucun démarrage de
    JVM/Spark n'est requis à la recherche). Conserve ``TfidfModel`` (scikit-learn) intact
    pour le chemin local et les tests historiques.

    Détails numériques assumés :
    - ``transform(texts)`` attend des textes **déjà prétraités** (colonne ``processed_text`` :
      jetons lemmatisés sans stopwords séparés par une espace), comme l'entrée de ``TfidfModel``
      à l'entraînement ; ``vectorize_query(query)`` prend une requête brute et applique le même
      nettoyage + tokenisation + retrait stopwords + lemmatisation que le corpus pour que ses
      termes correspondent au vocabulaire lemmatisé indexé.
    - Les poids sont calculés en ``float64`` (64 bits) contre ``float32`` côté sklearn : un score
      situé exactement sur une frontière d'arrondi à 5 décimales peut différer de ``1e-5``.
    - En cas d'égalité de poids (ex æquo), le départage est déterministe par ordre alphabétique
      croissant du terme (là où ``np.argpartition`` de sklearn n'offre pas de départage stable).
    """

    def __init__(
        self,
        cfg: Config | None = None,
        vocabulary: dict[str, int] | None = None,
        idf: Sequence[float] | None = None,
    ):
        self.cfg = cfg
        self.vocabulary_: dict[str, int] = dict(vocabulary or {})
        self.idf_: np.ndarray = np.asarray(idf if idf is not None else [], dtype=np.float64)
        ngram_range = cfg.get("preprocessing.ngram_range", [1, 2]) if cfg is not None else [1, 2]
        self.ngram_range: tuple[int, int] = (int(ngram_range[0]), int(ngram_range[1]))
        self.sublinear_tf: bool = True
        self.n_documents: int = 0
        self.min_token_len: int = int(cfg.get("preprocessing.min_token_len", 2)) if cfg else 2
        self.max_token_len: int = int(cfg.get("preprocessing.max_token_len", 40)) if cfg else 40

    @property
    def vocabulary(self) -> dict[str, int]:
        """Correspondance terme -> indice de colonne (convention identique à ``TfidfModel.vocabulary``)."""
        return self.vocabulary_

    @property
    def shape_columns(self) -> int:
        return len(self.vocabulary_)

    def _terms_from_processed_text(self, processed_text: str) -> list[str]:
        tokens = str(processed_text or "").split()
        terms: list[str] = []
        n_min, n_max = self.ngram_range
        for n in range(n_min, n_max + 1):
            if n == 1:
                terms.extend(tokens)
            else:
                terms.extend(" ".join(gram) for gram in extract_ngrams(tokens, n))
        return terms

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Vectoriser des textes **déjà prétraités** (équivalent de ``processed_text``).

        Les textes doivent utiliser les mêmes jetons lemmatisés et sans stopwords que
        ceux indexés (colonne ``processed_text``). Utiliser ``vectorize_query`` pour une
        requête brute en langage naturel.
        """
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        n_vocab = len(self.vocabulary_)
        for row_idx, text in enumerate(texts):
            counts = Counter(t for t in self._terms_from_processed_text(text) if t in self.vocabulary_)
            if not counts:
                continue
            local: list[tuple[int, float]] = []
            for term, tf in counts.items():
                idx = self.vocabulary_[term]
                tf_w = (1.0 + math.log(tf)) if (self.sublinear_tf and tf > 0) else float(tf)
                local.append((idx, tf_w * float(self.idf_[idx])))
            norm = math.sqrt(sum(w * w for _, w in local))
            if norm <= 0.0:
                continue
            for idx, w in local:
                rows.append(row_idx)
                cols.append(idx)
                values.append(w / norm)
        return sparse.csr_matrix(
            (np.asarray(values, dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
            shape=(len(texts), n_vocab),
            dtype=np.float32,
        )

    def vectorize_query(self, query: str) -> sparse.csr_matrix:
        """Vectoriser une requête brute après le même nettoyage/tokenisation/lemmatisation qu'au corpus."""
        cleaned = clean_text(query)
        tokens = tokenize(
            cleaned,
            min_len=self.min_token_len,
            max_len=self.max_token_len,
        )
        lemmas = lemmatize_tokens(tokens)
        return self.transform([" ".join(lemmas)])

    def top_keywords(self, processed_text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Top-k des poids TF-IDF d'un texte déjà prétraité (ordre poids décroissant)."""
        vec = self.transform([processed_text])
        if vec.nnz == 0:
            return []
        inverse = {idx: term for term, idx in self.vocabulary_.items()}
        pairs = sorted(
            ((inverse[int(i)], round(float(v), 5)) for i, v in zip(vec.indices, vec.data)),
            key=lambda item: (-item[1], item[0]),
        )
        return pairs[:top_k]

    def save(self, directory: Path | str) -> None:
        """Sauvegarder vocabulaire, IDF et paramètres en JSON atomique (sans matrice corpus)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "engine": "PySpark DataFrame SQL (distributed TF/IDF/L2, sklearn-compatible smooth IDF)",
            "vocabulary": self.vocabulary_,
            "idf": [float(x) for x in self.idf_],
            "n_documents": int(self.n_documents),
            "ngram_range": list(self.ngram_range),
            "sublinear_tf": bool(self.sublinear_tf),
            "norm": "l2",
            "min_token_len": self.min_token_len,
            "max_token_len": self.max_token_len,
            "idf_formula": IDF_FORMULA,
            "tf_formula": TF_FORMULA_SUBLINEAR if self.sublinear_tf else "tf",
            "tfidf_type_note": (
                "Formule scikit-learn smooth_idf + sublinear_tf calculee en double (64 bits) dans Spark ; "
                "different de pyspark.ml.feature.IDF qui utilise ln((m+1)/(df+1)) sans +1 externe."
            ),
        }
        write_json(payload, directory / MODEL_FILENAME)
        logger.info("Modèle de requête TF-IDF Spark sauvegardé dans %s (%d termes)", directory, len(self.vocabulary_))

    def load(self, directory: Path | str) -> "SparkTfidfQueryModel":
        """Charger le vocabulaire et l'IDF depuis ``directory`` (sans JVM)."""
        payload = read_json(Path(directory) / MODEL_FILENAME)
        self.vocabulary_ = {str(k): int(v) for k, v in payload["vocabulary"].items()}
        self.idf_ = np.asarray(payload["idf"], dtype=np.float64)
        nr = payload.get("ngram_range", [1, 2])
        self.ngram_range = (int(nr[0]), int(nr[1]))
        self.sublinear_tf = bool(payload.get("sublinear_tf", True))
        self.n_documents = int(payload.get("n_documents", 0))
        self.min_token_len = int(payload.get("min_token_len", 2))
        self.max_token_len = int(payload.get("max_token_len", 40))
        return self

    @classmethod
    def from_directory(cls, directory: Path | str, cfg: Config | None = None) -> "SparkTfidfQueryModel":
        return cls(cfg=cfg).load(directory)


def build_tfidf_spark(
    sdf,
    cfg: Config | None = None,
    text_column: str = "processed_text",
    id_column: str = "node_id",
    top_k: int = 5,
    max_features: int | None = None,
) -> tuple[Any, SparkTfidfQueryModel, dict[str, Any]]:
    """Calculer le TF-IDF distribué d'un DataFrame Spark et ses top-k mots-clés.

    Renvoie ``(tfidf_keywords_sdf, query_model, stats)`` :
    - ``tfidf_keywords_sdf`` : DataFrame Spark ``(node_id, tfidf_keywords, tfidf_scores)``
      (colonnes ``long/string list/double list`` compatibles avec le schéma historique) ;
    - ``query_model`` : ``SparkTfidfQueryModel`` (seules les structures vocabulaire/IDF
      sont rapatriées dans ce petit objet côté driver) ;
    - ``stats`` : dictionnaire de scalaires et paramètres (jamais la matrice).
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    if not hasattr(sdf, "rdd"):
        raise TypeError("build_tfidf_spark exige un DataFrame PySpark.")
    cfg = cfg or load_config()

    n_docs = int(sdf.count())
    min_df_raw = cfg.get("lsa.min_df", 2)
    max_df_raw = cfg.get("lsa.max_df", 0.95)
    # Même convention que sklearn : un int est un effectif absolu, un float une proportion de n_docs.
    min_doc_count = min_df_raw if isinstance(min_df_raw, Integral) else float(min_df_raw) * n_docs
    max_doc_count = max_df_raw if isinstance(max_df_raw, Integral) else float(max_df_raw) * n_docs
    if max_doc_count < min_doc_count:
        raise ValueError(
            f"Paramètres TF-IDF incohérents : max_df ({max_df_raw}) implique un seuil max ({max_doc_count}) "
            f"inférieur au seuil min_df ({min_df_raw} -> {min_doc_count})."
        )

    max_feat = int(max_features if max_features is not None else cfg.get("lsa.max_features", 120000))
    ngram_range = cfg.get("preprocessing.ngram_range", [1, 2])
    n_min, n_max = int(ngram_range[0]), int(ngram_range[1])
    sublinear_tf = True

    base = sdf.select(F.col(id_column), F.col(text_column)).withColumn(
        "__doc_idx", F.monotonically_increasing_id()
    )

    tokens_arr = F.when(
        F.length(F.col(text_column)) > 0,
        # F.split attend une regex Python str en 2e argument (et non un objet Column).
        F.split(F.col(text_column), " "),
    ).otherwise(F.array().cast("array<string>"))

    tf_parts = []
    for n in range(n_min, n_max + 1):
        size_expr = F.size(tokens_arr)
        idx_seq = F.when(
            size_expr >= n,
            F.sequence(F.lit(1), size_expr - n + 1, F.lit(1)),
        ).otherwise(F.array().cast("array<int>"))
        if n == 1:
            terms_expr = F.when(size_expr >= 1, tokens_arr).otherwise(F.array().cast("array<string>"))
        else:
            terms_expr = F.transform(idx_seq, lambda idx: F.concat_ws(" ", F.slice(tokens_arr, idx, n)))
        exploded = base.select("__doc_idx", F.explode(terms_expr).alias("term")).filter(F.col("term") != "")
        tf_parts.append(exploded.groupBy("__doc_idx", "term").agg(F.count("*").alias("tf")))

    if not tf_parts:
        raise ValueError(f"plage de n-grammes TF-IDF invalide : {ngram_range}")

    tf_df = tf_parts[0]
    for part in tf_parts[1:]:
        tf_df = tf_df.unionAll(part)
    tf_df = tf_df.groupBy("__doc_idx", "term").agg(F.sum("tf").alias("tf"))

    # Fréquence documentaire df = nombre de paires (document, terme) distinctes (tf_df est déjà unique par doc/terme).
    term_stats = tf_df.groupBy("term").agg(
        F.count("*").cast("long").alias("df"),
        F.sum("tf").alias("total_tf"),
    )
    filtered_stats = term_stats.filter(
        (F.col("df").cast("double") >= F.lit(float(min_doc_count)))
        & (F.col("df").cast("double") <= F.lit(float(max_doc_count)))
    )

    if max_feat > 0:
        # Sélection distribuée du top max_features par fréquence totale (TakeOrderedAndProject),
        # sans fenêtre globale non partitionnée : même critère tfs que sklearn _limit_features.
        filtered_stats = filtered_stats.orderBy(F.desc("total_tf"), F.asc("term")).limit(max_feat)

    # Formule IDF lissée de scikit-learn calculée en double (64 bits) dans Spark.
    idf_expr = F.log(
        (F.lit(1.0) + F.lit(float(n_docs))) / (F.lit(1.0) + F.col("df").cast("double"))
    ) + F.lit(1.0)
    features_df = filtered_stats.select(F.col("term"), idf_expr.alias("idf"))

    # Seul le vocabulaire (borné à max_features lignes) est trié alphabétiquement et collecté.
    # L'ordre alphabétique fournit directement les indices 0..V-1 comme sklearn (sans fenêtre globale
    # non partitionnée coûteuse). Aucune paire document-terme ni matrice n'est collectée.
    session = sdf.sparkSession
    vocab_rows = features_df.orderBy(F.asc("term")).collect()
    vocabulary = {r["term"]: idx for idx, r in enumerate(vocab_rows)}
    idf_values = [float(r["idf"]) for r in vocab_rows]

    query_model = SparkTfidfQueryModel(cfg=cfg, vocabulary=vocabulary, idf=idf_values)
    query_model.ngram_range = (n_min, n_max)
    query_model.sublinear_tf = sublinear_tf
    query_model.n_documents = n_docs

    # Table de correspondance terme -> idf (petite, issue du vocabulaire collecté) diffusée aux workers
    # en broadcast : évite de recalculer term_stats une seconde fois et évite tout cache laissé en mémoire.
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    vocab_schema = StructType([
        StructField("term", StringType(), False),
        StructField("idf", DoubleType(), False),
    ])
    vocab_lookup = session.createDataFrame(
        [(r["term"], float(r["idf"])) for r in vocab_rows], schema=vocab_schema
    )

    # Jointure distribuée avec le vocabulaire broadcasté : seuls les termes retenus survivent.
    joined = tf_df.join(F.broadcast(vocab_lookup), on="term", how="inner")
    tf_w = (
        F.lit(1.0) + F.log(F.col("tf").cast("double"))
        if sublinear_tf
        else F.col("tf").cast("double")
    )
    weighted = joined.withColumn("weight", tf_w * F.col("idf"))
    w_doc = Window.partitionBy("__doc_idx")
    weighted = weighted.withColumn(
        "norm", F.sqrt(F.sum(F.col("weight") * F.col("weight")).over(w_doc))
    ).withColumn(
        "norm_weight",
        F.when(F.col("norm") > 0.0, F.col("weight") / F.col("norm")).otherwise(F.lit(0.0)),
    )
    w_top = Window.partitionBy("__doc_idx").orderBy(F.desc("norm_weight"), F.asc("term"))
    top_rows = weighted.withColumn("rn", F.row_number().over(w_top)).filter(F.col("rn") <= int(top_k))
    top_agg = top_rows.groupBy("__doc_idx").agg(
        F.sort_array(
            F.collect_list(
                F.struct(
                    F.col("rn").cast("int").alias("rn"),
                    F.round(F.col("norm_weight"), 5).alias("score"),
                    F.col("term"),
                )
            ),
            True,
        ).alias("top_structs")
    ).select(
        "__doc_idx",
        F.transform(F.col("top_structs"), lambda x: x["term"]).alias("tfidf_keywords"),
        F.transform(F.col("top_structs"), lambda x: x["score"]).alias("tfidf_scores"),
    )

    out = (
        base.select("__doc_idx", id_column)
        .join(top_agg, on="__doc_idx", how="left")
        .select(
            F.col(id_column),
            F.coalesce(F.col("tfidf_keywords"), F.array().cast("array<string>")).alias("tfidf_keywords"),
            F.coalesce(F.col("tfidf_scores"), F.array().cast("array<double>")).alias("tfidf_scores"),
        )
        .orderBy(F.col(id_column))
    )

    stats = {
        "n_documents": n_docs,
        "vocab_size": len(vocabulary),
        "ngram_range": [n_min, n_max],
        "min_df": min_df_raw if isinstance(min_df_raw, (int, float)) else str(min_df_raw),
        "max_df": max_df_raw if isinstance(max_df_raw, (int, float)) else str(max_df_raw),
        "max_features": max_feat,
        "top_k": int(top_k),
        "sublinear_tf": sublinear_tf,
        "norm": "l2",
        "idf_formula": IDF_FORMULA,
        "tf_formula": TF_FORMULA_SUBLINEAR,
        "collected_to_driver": "vocabulaire/IDF uniquement (aucune matrice, aucune paire document-terme)",
    }
    logger.info("TF-IDF Spark calculé : N=%d documents, vocabulaire retenu=%d termes", n_docs, len(vocabulary))
    return out, query_model, stats
