"""Tests du prétraitement distribué PySpark (Step A) : parité, PMI, TF-IDF, isolation et strictude.

Ces tests exécutent réellement PySpark (Java 8/11/17, master ``local[2]``) :
- aucun repli pandas n'est toléré lorsque Spark est demandé ;
- les entrées Spark sont des fichiers Parquet lus nativement par ``spark.read.parquet``
  (jamais ``parallelize(list(...))`` d'un corpus Python) ;
- les sorties Spark sont écrites dans des dossiers temporaires pytest hors OneDrive/projet,
  puis relues par ``pd.read_parquet`` (pyarrow) pour vérifier leur compatibilité ;
- une seule ``SparkSession`` partagée au niveau module est créée puis arrêtée en fixture.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, load_config
from src.preprocessing.collocations import (
    compute_collocations,
    compute_collocations_spark,
)
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.pipeline import OUTPUT_COLUMN_ORDER, preprocess_corpus
from src.preprocessing.spark_pipeline import (
    clean_and_tokenize_spark,
    ensure_safe_output_dir,
    run_spark_text_pipeline,
)
from src.preprocessing.stopwords import get_stopwords
from src.preprocessing.text_cleaning import clean_dataframe, clean_text
from src.preprocessing.tokenization import extract_ngrams, tokenize, tokenize_dataframe
from src.text_mining.spark_tfidf import (
    MODEL_FILENAME,
    SparkTfidfQueryModel,
    build_tfidf_spark,
)
from src.text_mining.tfidf import TfidfModel
from src.utils.spark_session import resolve_java_home, start_spark_session


# ---------------------------------------------------------------------------
# Helpers et fixtures partagées au niveau module (un seul démarrage JVM)
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _synthetic_documents() -> pd.DataFrame:
    """Construire 44 documents synthétiques couvrant les cas limites textuels et Parquet."""
    phrases = [
        "graph neural networks for node classification with message passing",
        "neural networks learn representations from citation networks",
        "semantic search with latent semantic analysis and graph embeddings",
        "information retrieval ranking models with probabilistic relevance",
        "attention mechanisms improve graph neural network representations",
        "community detection and spectral clustering in citation graphs",
        "machine learning models for text classification and information extraction",
        "distributed computing with large scale graph processing systems",
        "deep neural networks for link prediction in knowledge graphs",
        "random walks and pagerank algorithms for web graph mining",
    ]
    rng = np.random.RandomState(42)
    rows: list[dict] = []
    for i in range(36):
        a, b, c = phrases[i % 10], phrases[(i * 3 + 1) % 10], phrases[(i * 7 + 2) % 10]
        rows.append(
            {
                "node_id": np.int64(rng.randint(10000, 900000) * 10 + i),
                "paper_id": f"arxiv-{2000 + (i % 7)}.{1000 + i}",
                "title": f"{a} {b}",
                "abstract": f"{b} and {c}. {phrases[(i + 4) % 10]} with networks.",
                "year": np.int32(2015 + (i % 10)),
                "label": np.int16(i % 5),
                "split": "train" if i % 3 else "test",
            }
        )

    edge_cases = [
        (None, "Graph neural networks for representation learning on graphs"),
        ("Neural networks for text retrieval", None),
        (None, None),  # document entièrement vide après nettoyage
        (
            r"The \alpha-model achieves 95% accuracy! https://example.org/paper",
            r"Email author@example.com and visit www.test.org for $\beta$ 2024 results",
        ),
        (
            "State-of-the-art zero-shot pre-training for non-linear models",
            "Not all models fail; no method is without trade-offs and biases.",
        ),
        (
            "Modélisation réseau évaluation naïve",
            "Recherche sémantique et graphe de citations — café façade",
        ),
        ("https://arxiv.org/abs/1234.5678 999 888", "12345 67890"),  # vide après nettoyage
        ("A an the of is are and or", "the of and to in"),
    ]
    for j, (title, abstract) in enumerate(edge_cases):
        i = 36 + j
        rows.append(
            {
                "node_id": np.int64(rng.randint(10000, 900000) * 10 + i),
                "paper_id": f"edge-{j}",
                "title": title,
                "abstract": abstract,
                "year": np.int32(2020),
                "label": np.int16(j % 5),
                "split": "val",
            }
        )

    pdf = pd.DataFrame(rows)
    pdf["node_id"] = pdf["node_id"].astype("int64")
    pdf["year"] = pdf["year"].astype("int32")
    pdf["label"] = pdf["label"].astype("int16")
    return pdf


@pytest.fixture(scope="module")
def spark_session():
    """Session Spark locale sûre (8 Go RAM), partagée par les tests du module puis arrêtée."""
    spark_cfg = {
        "master": "local[2]",
        "driver_memory": "1g",
        "executor_memory": "1g",
        "shuffle_partitions": 4,
        "input_partitions": 2,
    }
    spark = start_spark_session(spark_cfg=spark_cfg, app_name="pytest-stepA-spark")
    yield spark
    spark.stop()


@pytest.fixture(scope="module")
def spark_cfg_base():
    """Configuration de base pointant vers un Parquet temporaire (jamais data/parquet du projet)."""
    cfg = load_config()
    cfg.data["preprocessing"]["spark"]["enabled"] = True
    cfg.data["preprocessing"]["spark"]["input_partitions"] = 2
    return cfg


@pytest.fixture(scope="module")
def synthetic_input(tmp_path_factory, spark_cfg_base) -> tuple[Path, Path, pd.DataFrame]:
    """Écrire deux copies identiques de l'entrée : une pour Spark (lecture seule), une pour local."""
    root = tmp_path_factory.mktemp("spark_stepA_entrees")
    pdf = _synthetic_documents()
    in_spark_dir = root / "entree_spark"
    in_local_dir = root / "entree_local"
    in_spark_dir.mkdir(parents=True)
    in_local_dir.mkdir(parents=True)
    parquet_spark = in_spark_dir / "documents.parquet"
    pdf.to_parquet(parquet_spark, index=False, engine="pyarrow")
    pdf.to_parquet(in_local_dir / "documents.parquet", index=False, engine="pyarrow")
    spark_cfg_base.data["paths"]["parquet_dir"] = str(in_spark_dir)
    spark_cfg_base._resolve_paths()
    return parquet_spark, in_local_dir / "documents.parquet", pdf


@pytest.fixture(scope="module")
def processed_spark_bundle(spark_session, spark_cfg_base, synthetic_input, tmp_path_factory):
    """Exécuter une fois la chaîne Spark nettoyage/tokenisation/lemmatisation/n-grammes et Parquet.

    PMI et TF-IDF (SQL Spark pur, sans UDF Python) sont ensuite calculés à partir de la
    relecture native de ce Parquet écrit par Spark : les UDF Python ne sont pas ré-exécutées.
    """
    parquet_spark, _, _ = synthetic_input
    out_dir = tmp_path_factory.mktemp("spark_stepA_processed")

    sdf_raw = spark_session.read.parquet(str(parquet_spark)).repartition(2)
    assert hasattr(sdf_raw, "rdd")

    # Vérifier séparément que clean_dataframe et tokenize_dataframe préservent le type Spark.
    sdf_clean_step = clean_dataframe(sdf_raw.limit(5), spark_cfg_base)
    assert hasattr(sdf_clean_step, "rdd") and "clean_text" in sdf_clean_step.columns
    sdf_tok_step = tokenize_dataframe(sdf_clean_step, spark_cfg_base, text_column="clean_text")
    assert hasattr(sdf_tok_step, "rdd") and "tokens" in sdf_tok_step.columns

    sdf_processed = clean_and_tokenize_spark(sdf_raw, spark_cfg_base)
    processed_dir = out_dir / "processed_documents.parquet"
    sdf_processed.write.mode("overwrite").parquet(str(processed_dir))

    # Relecture native Spark : sans cache mémoire et sans relancer les UDF Python.
    sdf_reloaded = spark_session.read.parquet(str(processed_dir))
    pdf_read_back = pd.read_parquet(processed_dir)  # relecture pyarrow par pandas (vérification)
    return sdf_reloaded, pdf_read_back, processed_dir, out_dir


# ---------------------------------------------------------------------------
# 1. Nettoyage, tokenisation, stopwords, lemmatisation, n-grammes et Parquet
# ---------------------------------------------------------------------------


def test_spark_text_pipeline_parity_and_schema(spark_cfg_base, synthetic_input, processed_spark_bundle):
    """Parité ligne à ligne Spark vs fonctions locales et conformité du schéma des 15 colonnes."""
    from pyspark.sql.types import IntegerType, LongType, ShortType, StringType

    _, _, pdf_ref = synthetic_input
    sdf_reloaded, pdf_spark, processed_dir, _ = processed_spark_bundle

    # Schéma Spark exact : ordre des colonnes et types physiques (token_count en LongType).
    assert list(sdf_reloaded.columns) == OUTPUT_COLUMN_ORDER
    assert list(pdf_spark.columns) == OUTPUT_COLUMN_ORDER
    fields = {f.name: f.dataType for f in sdf_reloaded.schema.fields}
    assert isinstance(fields["node_id"], LongType)
    assert isinstance(fields["year"], IntegerType)
    assert isinstance(fields["label"], ShortType)
    assert isinstance(fields["clean_text"], StringType)
    assert isinstance(fields["token_count"], LongType)
    assert str(pdf_spark["token_count"].dtype) == "int64"

    assert len(pdf_spark) == len(pdf_ref) == 44
    assert pdf_spark["node_id"].is_unique
    assert set(pdf_spark["node_id"]) == set(pdf_ref["node_id"])
    assert (processed_dir / "_SUCCESS").exists()  # dossier Parquet écrit par Spark

    # Référence locale par les fonctions historiques du projet (mêmes entrées brutes).
    local_clean = clean_dataframe(pdf_ref, spark_cfg_base)
    local_tok = tokenize_dataframe(local_clean, spark_cfg_base, text_column="clean_text")
    stop = get_stopwords()
    expected_by_id = {}
    for _, row in local_tok.iterrows():
        # Vérifier explicitement que les stopwords (hors négations conservées) sont retirés.
        raw_tokens = tokenize(row["clean_text"], min_len=2, max_len=40, stopwords=stop)
        assert raw_tokens == row["tokens"]
        lemmas = lemmatize_tokens(list(row["tokens"]))
        big = " ".join(" ".join(g) for g in extract_ngrams(lemmas, 2))
        tri = " ".join(" ".join(g) for g in extract_ngrams(lemmas, 3))
        expected_by_id[int(row["node_id"])] = (
            row["clean_title"], row["clean_abstract"], row["clean_text"],
            lemmas, big, tri, len(lemmas), " ".join(lemmas),
        )

    assert clean_text(None) == "" and clean_text(float("nan")) == ""

    mismatches = 0
    empty_docs = 0
    for _, srow in pdf_spark.iterrows():
        exp = expected_by_id[int(srow["node_id"])]
        got = (
            srow["clean_title"], srow["clean_abstract"], srow["clean_text"],
            [str(t) for t in srow["tokens"]], srow["bigrams"], srow["trigrams"],
            int(srow["token_count"]), srow["processed_text"],
        )
        if exp != got:
            mismatches += 1
        if len(got[3]) == 0 and got[7] == "" and got[6] == 0:
            empty_docs += 1

    assert mismatches == 0
    assert empty_docs >= 2  # les documents vides sont bien produits avec tokens=[] et token_count=0

    # Vérifier spécifiquement que les négations KEEP_TOKENS sont conservées.
    neg_doc = pdf_spark.loc[pdf_spark["paper_id"] == "edge-4"].iloc[0]
    assert "not" in list(neg_doc["tokens"])


# ---------------------------------------------------------------------------
# 2. PMI / PPMI distribués vs calcul local
# ---------------------------------------------------------------------------


def test_spark_collocations_pmi_parity_and_types(spark_session, spark_cfg_base, processed_spark_bundle, tmp_path):
    """Comparer unigrammes, bigrammes/trigrammes PMI et PPMI calculés en Spark au local."""
    from pyspark.sql.types import DoubleType, LongType

    sdf_proc, pdf_spark, _, _ = processed_spark_bundle
    spark_tables = compute_collocations(sdf_proc, spark_cfg_base, spark=spark_session)
    direct_tables = compute_collocations_spark(sdf_proc, spark_cfg_base, spark=spark_session)

    local_tokens = [[str(t) for t in row_tokens] for row_tokens in pdf_spark["tokens"].tolist()]
    # Référence locale calculée à partir des listes de jetons produites (même corpus).
    local_ref = compute_collocations(local_tokens, spark_cfg_base, spark=None)

    assert set(spark_tables.keys()) == {"unigrams", "bigrams_pmi", "trigrams_pmi"}
    for key, sdf in spark_tables.items():
        assert hasattr(sdf, "rdd"), f"{key} doit être un DataFrame PySpark"
        assert hasattr(direct_tables[key], "rdd")

    # Schémas Spark et relecture Parquet par pandas des tables PMI écrites par Spark.
    pmi_out = tmp_path / "pmi_spark"
    for key, sdf in spark_tables.items():
        sdf.write.mode("overwrite").parquet(str(pmi_out / f"{key}.parquet"))
        reread = pd.read_parquet(pmi_out / f"{key}.parquet")
        assert len(reread) == len(local_ref[key])

    uni_fields = {f.name: f.dataType for f in spark_tables["unigrams"].schema.fields}
    assert set(uni_fields) == {"token", "count"}
    assert isinstance(uni_fields["count"], LongType)

    uni_local = {r["token"]: int(r["count"]) for _, r in local_ref["unigrams"].iterrows()}
    uni_spark_pdf = spark_tables["unigrams"].toPandas()
    uni_spark = {r["token"]: int(r["count"]) for _, r in uni_spark_pdf.iterrows()}
    assert uni_spark == uni_local

    for key in ("bigrams_pmi", "trigrams_pmi"):
        fields = {f.name: f.dataType for f in spark_tables[key].schema.fields}
        assert list(fields) == ["ngram", "count", "pmi", "ppmi"]
        assert isinstance(fields["count"], LongType) and isinstance(fields["pmi"], DoubleType)

        local_map = {
            r["ngram"]: (int(r["count"]), float(r["pmi"]), float(r["ppmi"]))
            for _, r in local_ref[key].iterrows()
        }
        spark_pdf = spark_tables[key].toPandas()  # petite table filtrée par min_count (test 44 docs)
        assert len(spark_pdf) > 0, f"{key} ne doit pas être vide sur ce corpus synthétique répétitif"
        spark_map = {
            r["ngram"]: (int(r["count"]), float(r["pmi"]), float(r["ppmi"]))
            for _, r in spark_pdf.iterrows()
        }
        assert len(spark_map) == len(spark_pdf), f"{key}: ngrams dupliqués"
        assert set(spark_map.keys()) == set(local_map.keys()), f"{key}: ensembles de n-grammes différents"
        for gram, (cnt_s, pmi_s, ppmi_s) in spark_map.items():
            cnt_l, pmi_l, ppmi_l = local_map[gram]
            assert cnt_s == cnt_l
            assert math.isclose(pmi_s, pmi_l, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(ppmi_s, ppmi_l, rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(ppmi_s, max(0.0, pmi_s), abs_tol=1e-12)

    # Refus explicite d'une liste Python / Series pandas quand Spark est demandé (pas de parallelize déguisé).
    with pytest.raises(TypeError, match="DataFrame PySpark"):
        compute_collocations([["graph", "neural"]], spark_cfg_base, spark=spark_session)
    with pytest.raises(TypeError, match="DataFrame PySpark"):
        compute_collocations_spark(pd.Series([["graph"]]), spark_cfg_base)


# ---------------------------------------------------------------------------
# 3. TF-IDF Spark vs scikit-learn, docs vides, bridge requête sans JVM
# ---------------------------------------------------------------------------


def _assert_keywords_consistent(kw_pdf: pd.DataFrame, qm: SparkTfidfQueryModel, texts_by_id: dict[int, str], top_k: int) -> None:
    """Vérifier que chaque top-k Spark correspond bien aux scores TF-IDF du modèle (tolérant aux ex æquo)."""
    assert kw_pdf["node_id"].is_unique
    for _, row in kw_pdf.iterrows():
        nid = int(row["node_id"])
        kws = [str(k) for k in row["tfidf_keywords"]]
        scs = [float(s) for s in row["tfidf_scores"]]
        assert len(kws) == len(scs)
        assert len(kws) <= top_k
        assert len(set(kws)) == len(kws), f"Doublons de mots-clés pour le document {nid}"
        assert all(k in qm.vocabulary for k in kws)
        assert scs == sorted(scs, reverse=True)

        vec = qm.transform([texts_by_id[nid]])
        inv = {v: k for k, v in qm.vocabulary.items()}
        exact_w = {inv[int(i)]: float(v) for i, v in zip(vec.indices, vec.data)}
        for k, s in zip(kws, scs):
            assert abs(s - round(exact_w[k], 5)) <= 2e-5

        if not exact_w:
            assert kws == [] and scs == []
        elif len(exact_w) <= top_k:
            assert set(kws) == set(exact_w.keys())
        else:
            # Aucun terme omis ne doit dépasser le plus petit score retenu (au-delà de la tolérance d'arrondi).
            cutoff = min(exact_w[k] for k in kws)
            omitted_max = max(w for k, w in exact_w.items() if k not in kws)
            assert omitted_max <= cutoff + 2e-4


def test_spark_tfidf_matches_sklearn_and_handles_empty_docs(
    spark_session, spark_cfg_base, processed_spark_bundle, tmp_path
):
    """Comparer vocabulaire, IDF, vecteurs L2 et top-k Spark avec TfidfModel (scikit-learn)."""
    sdf_proc, _, _, _ = processed_spark_bundle
    cfg = load_config()
    cfg.data["lsa"]["min_df"] = 2
    cfg.data["lsa"]["max_df"] = 0.95
    cfg.data["lsa"]["max_features"] = 120000
    cfg.data["preprocessing"]["ngram_range"] = [1, 2]

    kw_sdf, qm, stats = build_tfidf_spark(sdf_proc, cfg, text_column="processed_text", id_column="node_id", top_k=5)
    assert hasattr(kw_sdf, "rdd")
    assert kw_sdf.columns == ["node_id", "tfidf_keywords", "tfidf_scores"]

    # Écriture et relecture Parquet de la table TF-IDF (schéma historique).
    out_parquet = tmp_path / "tfidf_keywords.parquet"
    kw_sdf.write.mode("overwrite").parquet(str(out_parquet))
    kw_pdf = pd.read_parquet(out_parquet)

    n_docs = int(sdf_proc.count())
    assert stats["n_documents"] == n_docs and len(kw_pdf) == n_docs
    assert stats["vocab_size"] == len(qm.vocabulary) and len(qm.vocabulary) > 20
    assert qm.n_documents == n_docs

    # Référence scikit-learn TfidfModel du projet sur exactement les mêmes processed_text.
    proc_ref = pd.read_parquet(processed_spark_bundle[2]).set_index("node_id")
    texts_by_id = {int(nid): str(row["processed_text"]) for nid, row in proc_ref.iterrows()}
    ordered_ids = sorted(texts_by_id.keys())
    texts_ordered = [texts_by_id[nid] for nid in ordered_ids]

    model = TfidfModel(cfg)
    sk_mat = model.fit_transform(texts_ordered)
    sk_vocab = model.vocabulary

    # Même ensemble de termes retenus que sklearn (min_df / max_df / token_pattern compatibles).
    assert set(qm.vocabulary.keys()) == set(sk_vocab.keys())

    # Indices de vocabulaire du modèle Spark triés alphabétiquement de 0 à V-1.
    terms_by_idx = [t for t, _ in sorted(qm.vocabulary.items(), key=lambda kv: kv[1])]
    assert list(range(len(qm.vocabulary))) == [qm.vocabulary[t] for t in terms_by_idx]
    assert terms_by_idx == sorted(terms_by_idx)

    # IDF alignés par terme (sklearn idf_ est en float32, Spark en double 64 bits).
    sk_idf_aligned = np.array([model.vectorizer.idf_[sk_vocab[t]] for t in terms_by_idx], dtype=np.float64)
    assert np.allclose(qm.idf_, sk_idf_aligned, rtol=1e-6, atol=1e-6)

    # Matrices complètes alignées colonne par colonne (norme L2 par document, TF sublinéaire).
    qm_mat = qm.transform(texts_ordered)
    assert qm_mat.shape == (n_docs, len(qm.vocabulary))
    sk_cols = [sk_vocab[t] for t in terms_by_idx]
    assert np.allclose(qm_mat.toarray(), sk_mat[:, sk_cols].toarray(), rtol=1e-5, atol=1e-5)

    # Documents non vides ont norme L2 == 1, documents vides vecteur nul.
    norms = np.sqrt(qm_mat.multiply(qm_mat).sum(axis=1)).A1
    expected_nonempty = np.array([1.0 if t.strip() else 0.0 for t in texts_ordered])
    assert np.allclose(norms, expected_nonempty, atol=1e-6)

    # Cohérence de chaque ligne tfidf_keywords (jointe sur node_id à SON propre processed_text).
    assert set(int(n) for n in kw_pdf["node_id"]) == set(texts_by_id.keys())
    _assert_keywords_consistent(kw_pdf, qm, texts_by_id, top_k=5)

    # Documents vides : [], [] (jointure left, pas de ligne perdue ni de NaN).
    empty_ids = [nid for nid, t in texts_by_id.items() if not t.strip()]
    assert len(empty_ids) >= 2
    kw_by_id = {int(r["node_id"]): r for _, r in kw_pdf.iterrows()}
    for nid in empty_ids:
        assert list(kw_by_id[nid]["tfidf_keywords"]) == []
        assert list(kw_by_id[nid]["tfidf_scores"]) == []

    # Plafond max_features respecté.
    _, qm_cap, stats_cap = build_tfidf_spark(sdf_proc, cfg, top_k=3, max_features=15)
    assert 0 < len(qm_cap.vocabulary) <= 15 and stats_cap["vocab_size"] == len(qm_cap.vocabulary)

    with pytest.raises(TypeError, match="DataFrame PySpark"):
        build_tfidf_spark(pd.DataFrame({"node_id": [1], "processed_text": ["graph"]}), cfg)


def test_spark_tfidf_query_model_save_load_without_pyspark_or_jvm(
    spark_session, spark_cfg_base, processed_spark_bundle, tmp_path
):
    """Sauvegarder/charger SparkTfidfQueryModel puis l'utiliser dans un sous-processus SANS pyspark ni Java."""
    sdf_proc, _, _, _ = processed_spark_bundle
    cfg = load_config()
    cfg.data["lsa"]["min_df"] = 2
    _, qm, _ = build_tfidf_spark(sdf_proc, cfg, top_k=5)

    model_dir = tmp_path / "modele_requete"
    qm.save(model_dir)
    assert (model_dir / MODEL_FILENAME).is_file()

    loaded = SparkTfidfQueryModel.from_directory(model_dir, cfg=cfg)
    assert loaded.vocabulary == qm.vocabulary
    assert np.allclose(loaded.idf_, qm.idf_)
    assert loaded.n_documents == qm.n_documents

    # Test local rapide de vectorize_query (requête brute -> nettoyage + lemmatisation -> vecteur L2).
    qv = loaded.vectorize_query("Graph neural networks for node classification")
    assert qv.shape == (1, len(loaded.vocabulary))
    if qv.nnz > 0:
        assert math.isclose(float(np.sqrt(qv.multiply(qv).sum())), 1.0, rel_tol=1e-5)
    assert loaded.vectorize_query("zzzzqqqq").nnz == 0  # aucun terme du vocabulaire -> vecteur nul

    # Preuve en sous-processus : interdiction totale d'importer pyspark et JAVA_HOME invalide.
    code = (
        "import sys\n"
        "class _BlockPySpark:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'pyspark' or fullname.startswith('pyspark.'):\n"
        "            raise AssertionError('Import pyspark interdit dans le test du pont requete')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySpark())\n"
        "assert 'pyspark' not in sys.modules\n"
        "from src.text_mining.spark_tfidf import SparkTfidfQueryModel\n"
        f"m = SparkTfidfQueryModel.from_directory({str(model_dir)!r})\n"
        "v = m.vectorize_query('graph neural networks classification')\n"
        "assert v.shape == (1, len(m.vocabulary))\n"
        "print('OK_SANS_PYSPARK', v.shape[1])\n"
    )
    env = dict(os.environ)
    env["JAVA_HOME"] = str(tmp_path / "java_inexistant_pour_requete")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK_SANS_PYSPARK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Sondes workers et API preprocess_corpus(use_spark=True) isolée
# ---------------------------------------------------------------------------


def test_spark_workers_python_version_and_no_torch_or_pandas(spark_session, processed_spark_bundle):
    """Sonder l'environnement réel des workers PySpark (Python aligné, ni torch ni pandas)."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import BooleanType, StringType, StructField, StructType

    from src.preprocessing.spark_functions import probe_worker_environment

    sdf_proc, _, _, _ = processed_spark_bundle
    schema = StructType(
        [
            StructField("python_version", StringType(), False),
            StructField("torch_loaded", BooleanType(), False),
            StructField("pandas_loaded", BooleanType(), False),
        ]
    )
    probe_udf = F.udf(probe_worker_environment, schema)
    rows = (
        sdf_proc.repartition(2)
        .select(probe_udf(F.col("node_id") * 0).alias("p"))
        .select("p.*")
        .distinct()
        .limit(8)
        .collect()
    )
    assert len(rows) >= 1
    for r in rows:
        worker_major_minor = tuple(int(x) for x in r["python_version"].split(".")[:2])
        assert worker_major_minor == sys.version_info[:2]
        assert r["torch_loaded"] is False
        assert r["pandas_loaded"] is False


def test_preprocess_corpus_spark_isolated_output_and_local_unchanged(
    spark_session, spark_cfg_base, synthetic_input, tmp_path
):
    """preprocess_corpus(use_spark=True) écrit dans un dossier isolé et préserve l'entrée et le mode local."""
    parquet_spark, parquet_local, _ = synthetic_input
    in_spark_dir = parquet_spark.parent
    before_files = sorted(p.name for p in in_spark_dir.iterdir())
    before_hash = _sha256(parquet_spark)

    spark_out = tmp_path / "sortie_spark_isolee"
    out_spark = preprocess_corpus(spark_cfg_base, use_spark=True, output_dir=spark_out, limit=None)
    assert isinstance(out_spark, pd.DataFrame)
    assert len(out_spark) == 44 and list(out_spark.columns) == OUTPUT_COLUMN_ORDER

    # L'entrée Spark et son dossier n'ont reçu aucune écriture.
    assert sorted(p.name for p in in_spark_dir.iterdir()) == before_files
    assert _sha256(parquet_spark) == before_hash

    # Tous les artefacts attendus sont dans le dossier isolé et relus par pyarrow.
    for fname in (
        "processed_documents.parquet",
        "unigrams.parquet",
        "bigrams_pmi.parquet",
        "trigrams_pmi.parquet",
        "tfidf_keywords.parquet",
    ):
        df = pd.read_parquet(spark_out / fname)
        assert isinstance(df, pd.DataFrame)
    assert len(pd.read_parquet(spark_out / "processed_documents.parquet")) == 44
    assert (spark_out / "tfidf_spark_model" / MODEL_FILENAME).is_file()
    assert (spark_out / "spark_run_report.json").is_file()

    # La session partagée n'a pas été arrêtée par run_spark_text_pipeline (elle ne lui appartient pas).
    assert spark_session.sparkContext._jsc.sc().isStopped() is False
    assert spark_session.range(1).count() == 1

    # Le chemin local historique (use_spark=False) fonctionne toujours et écrit dans SON dossier parquet_dir.
    local_dir = tmp_path / "local_dedie"
    local_dir.mkdir()
    import shutil

    shutil.copy2(parquet_local, local_dir / "documents.parquet")
    local_cfg = load_config()
    local_cfg.data["paths"]["parquet_dir"] = str(local_dir)
    local_cfg._resolve_paths()
    local_cfg.data["preprocessing"]["spark"]["enabled"] = False
    local_cfg.data["preprocessing"]["min_pmi_count"] = spark_cfg_base.get("preprocessing.min_pmi_count")
    local_cfg.data["preprocessing"]["min_trigram_count"] = spark_cfg_base.get("preprocessing.min_trigram_count")
    out_local = preprocess_corpus(local_cfg, use_spark=False)
    assert isinstance(out_local, pd.DataFrame)
    assert len(out_local) == len(out_spark)

    # Concorder les contenus textuels Spark vs local après tri sur node_id.
    s_sorted = out_spark.sort_values("node_id").reset_index(drop=True)
    l_sorted = out_local.sort_values("node_id").reset_index(drop=True)
    assert list(s_sorted["clean_text"]) == list(l_sorted["clean_text"])
    assert list(s_sorted["processed_text"]) == list(l_sorted["processed_text"])
    assert [list(t) for t in s_sorted["tokens"]] == [list(t) for t in l_sorted["tokens"]]
    assert (s_sorted["token_count"].to_numpy() == l_sorted["token_count"].to_numpy()).all()


def test_compute_collocations_pandas_local_contract_unchanged(spark_cfg_base):
    """compute_collocations local (spark=None) renvoie toujours des DataFrames pandas."""
    tables = compute_collocations([["graph", "neural"], ["graph", "model"], ["graph", "neural"]], spark_cfg_base)
    assert set(tables) == {"unigrams", "bigrams_pmi", "trigrams_pmi"}
    assert all(isinstance(v, pd.DataFrame) and not hasattr(v, "rdd") for v in tables.values())


# ---------------------------------------------------------------------------
# 5. Sécurité des dossiers de sortie : protection de dev et de l'entrée
# ---------------------------------------------------------------------------


def test_ensure_safe_output_dir_refuses_protected_paths(tmp_path):
    """Refuser data/parquet, ses sous-dossiers, models, results, la racine et tout chevauchement d'entrée."""
    cfg = load_config()  # chemins réels du projet (juste testés, jamais créés ni modifiés)
    protected_candidates = [
        PROJECT_ROOT / "data" / "parquet",
        PROJECT_ROOT / "data" / "parquet" / "sous_dossier_interdit",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "models" / "tfidf",
        PROJECT_ROOT / "results",
        PROJECT_ROOT / "results" / "tables",
        PROJECT_ROOT / "indexes",
        PROJECT_ROOT,  # racine du projet (et ancêtre de tous les dossiers protégés)
    ]
    for bad in protected_candidates:
        with pytest.raises(ValueError, match="protégé"):
            ensure_safe_output_dir(bad, cfg=cfg, project_root=PROJECT_ROOT)

    # Chevauchement avec le chemin d'entrée : même chemin, dossier parent englobant l'entrée,
    # ou sous-dossier de l'entrée (lorsque l'entrée est un dossier Parquet Spark).
    inp = tmp_path / "entree" / "documents.parquet"
    for overlap in (inp, inp.parent, inp / "sous_dossier_entree"):
        with pytest.raises(ValueError, match="chevauche"):
            ensure_safe_output_dir(overlap, input_path=inp, cfg=cfg, project_root=PROJECT_ROOT)

    # Cas d'un dossier Parquet Spark en entrée : sous-dossier refusé, dossier frère accepté.
    parquet_dir_in = tmp_path / "table_parquet"
    with pytest.raises(ValueError, match="chevauche"):
        ensure_safe_output_dir(parquet_dir_in / "parties", input_path=parquet_dir_in, cfg=cfg, project_root=PROJECT_ROOT)
    sibling = tmp_path / "table_parquet_sauvegarde"  # préfixe textuel commun mais PAS de recouvrement de chemin
    assert ensure_safe_output_dir(sibling, input_path=parquet_dir_in, cfg=cfg, project_root=PROJECT_ROOT) == sibling.resolve()

    # Un dossier isolé dédié et sans recouvrement est accepté (sans être créé par la validation).
    safe = tmp_path / "sorties_isolees" / "cas_ok"
    resolved = ensure_safe_output_dir(safe, input_path=inp, cfg=cfg, project_root=PROJECT_ROOT)
    assert resolved == safe.resolve()
    assert not safe.exists()


def test_pipeline_and_preprocess_refuse_protected_dir_before_spark(tmp_path):
    """run_spark_text_pipeline et preprocess_corpus lèvent ValueError avant tout démarrage Spark."""
    from pyspark.sql import SparkSession

    had_active = SparkSession.getActiveSession() is not None
    cfg = load_config()
    target = PROJECT_ROOT / "data" / "parquet" / "interdit_jamais_cree"
    assert not target.exists()

    with pytest.raises(ValueError, match="protégé"):
        run_spark_text_pipeline(cfg, output_dir=target)
    assert not target.exists()

    with pytest.raises(ValueError, match="protégé"):
        preprocess_corpus(cfg, use_spark=True, output_dir=PROJECT_ROOT / "results" / "interdit_jamais_cree")
    assert not (PROJECT_ROOT / "results" / "interdit_jamais_cree").exists()

    # Aucune session Spark n'a été créée par ces appels refusés.
    assert (SparkSession.getActiveSession() is not None) == had_active


# ---------------------------------------------------------------------------
# 6. Aucun repli silencieux quand Spark est demandé (tests en sous-processus)
# ---------------------------------------------------------------------------


def test_cli_fails_cleanly_without_fallback_when_java_invalid(tmp_path):
    """CLI avec Java invalide : code retour non nul, message français explicite, zéro sortie produite."""
    input_parquet = tmp_path / "entree_cli" / "documents.parquet"
    input_parquet.parent.mkdir(parents=True)
    _synthetic_documents().head(5).to_parquet(input_parquet, index=False)

    out_dir = tmp_path / "sortie_cli_ne_doit_pas_exister"
    bogus_java = tmp_path / "java_inexistant_cli"

    pipeline_log = PROJECT_ROOT / "results" / "logs" / "pipeline.log"
    log_hash_before = _sha256(pipeline_log) if pipeline_log.exists() else None

    env = dict(os.environ)
    env["JAVA_HOME"] = str(bogus_java)
    env["SEARCH_SPARK_JAVA_HOME"] = str(bogus_java)
    env["PYSPARK_PYTHON"] = sys.executable
    env["PYSPARK_DRIVER_PYTHON"] = sys.executable
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_spark_textmining.py"),
            "--input", str(input_parquet),
            "--output-dir", str(out_dir),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert proc.returncode != 0, f"La CLI aurait dû échouer sans repli. stdout={proc.stdout}"
    assert "repli" in combined and ("java" in combined or "spark" in combined)
    assert not out_dir.exists(), "Aucun dossier de sortie (ni log, ni Parquet pandas) ne doit être créé en cas de refus Java"
    assert list(tmp_path.rglob("processed_documents.parquet")) == []
    if log_hash_before is not None:
        assert _sha256(pipeline_log) == log_hash_before, "results/logs/pipeline.log ne doit pas être modifié"


def test_preprocess_corpus_spark_failure_never_falls_back_to_pandas(tmp_path):
    """preprocess_corpus(use_spark=True) avec heap JVM invalide échoue par exception (aucun pandas)."""
    input_dir = tmp_path / "entree_heap_invalide"
    input_dir.mkdir()
    _synthetic_documents().head(8).to_parquet(input_dir / "documents.parquet", index=False)
    out_dir = tmp_path / "sortie_heap_invalide"

    java_home, _ = resolve_java_home({"java_home": None})
    # Ne pas forcer java_home invalide ici : on veut échouer AU démarrage JVM (heap invalide).
    env = dict(os.environ)
    env.pop("SEARCH_SPARK_JAVA_HOME", None)
    env["JAVA_HOME"] = str(java_home)
    env["PYSPARK_PYTHON"] = sys.executable
    env["PYSPARK_DRIVER_PYTHON"] = sys.executable
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "from src.config import load_config\n"
        "from src.preprocessing.pipeline import preprocess_corpus\n"
        "cfg = load_config()\n"
        f"cfg.data['paths']['parquet_dir'] = {str(input_dir)!r}\n"
        "cfg._resolve_paths()\n"
        "cfg.data['preprocessing']['spark']['driver_memory'] = 'invalid_heap_value'\n"
        "cfg.data['preprocessing']['spark']['executor_memory'] = 'invalid_heap_value'\n"
        "cfg.data['preprocessing']['spark']['master'] = 'local[2]'\n"
        f"df = preprocess_corpus(cfg, use_spark=True, output_dir={str(out_dir)!r})\n"
        "print('SUCCES_INATTENDU', len(df), flush=True)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    low = combined.lower()
    assert proc.returncode != 0, f"Aucune exception levée alors que Spark a échoué !\n{combined[-3000:]}"
    assert "SUCCES_INATTENDU" not in combined
    assert "repli" in low and "pyspark" in low, f"Message d'erreur français de non-repli absent :\n{combined[-3000:]}"
    # Aucun Parquet produit en mode pandas dans le dossier de sortie demandé.
    assert not (out_dir / "processed_documents.parquet").is_file()
    if out_dir.exists():
        for p in out_dir.rglob("*.parquet"):
            pytest.fail(f"Un fichier Parquet de repli a été écrit malgré l'échec Spark : {p}")
