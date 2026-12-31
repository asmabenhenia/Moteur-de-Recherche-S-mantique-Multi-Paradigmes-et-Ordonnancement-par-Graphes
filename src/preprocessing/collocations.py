"""Détection de collocations par information mutuelle ponctuelle (PMI).

PMI(w1, w2) = log( P(w1, w2) / (P(w1) * P(w2)) )

Les probabilités sont estimées à partir des effectifs du corpus :
    P(w)       = C(w)  / N_unigrams
    P(w1, w2)  = C(w1, w2) / N_bigrams
Les paires rares (en dessous de ``min_pmi_count``) sont exclues afin d'éviter une
PMI gonflée par des coïncidences isolées.

Deux chemins d'exécution distincts et explicites :
- ``spark=None`` : calcul local Python/pandas (``compute_collocations`` sur listes locales) ;
- ``spark`` fourni (ou appel direct à ``compute_collocations_spark``) : calcul **100 % distribué
  PySpark DataFrame** (``explode``, ``groupBy``, jointures marginales ``broadcast``) à partir
  d'une colonne ``tokens`` d'un DataFrame Spark. Aucun ``parallelize(list(...))``, aucun
  ``Counter`` collecté du corpus et aucun ``toPandas`` ne sont utilisés.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable, Sequence

import pandas as pd

from src.config import Config
from src.preprocessing.tokenization import extract_ngrams
from src.utils.file_utils import write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def count_ngrams_local(token_lists: Iterable[Sequence[str]], n: int) -> Counter:
    counts: Counter = Counter()
    for tokens in token_lists:
        if n == 1:
            counts.update(tokens)
        else:
            counts.update(extract_ngrams(tokens, n))
    return counts


def _ngram_windows_expr(tokens_column: str, n: int):
    """Expression Spark SQL produisant un tableau de fenêtres de ``n`` jetons (``[]`` si doc court)."""
    from pyspark.sql import functions as F

    tokens_col = F.col(tokens_column)
    size_expr = F.size(tokens_col)
    # Garde size >= n indispensable : sequence() à pas positif ne doit jamais être appelé avec start > stop.
    idx_seq = F.when(
        size_expr >= n,
        F.sequence(F.lit(1), size_expr - n + 1, F.lit(1)),
    ).otherwise(F.array().cast("array<int>"))
    return F.transform(idx_seq, lambda idx: F.slice(tokens_col, idx, n))


def ngram_string_expr(tokens_column: str, n: int):
    """Expression Spark SQL équivalente à ``" ".join(" ".join(ng) for ng in extract_ngrams(t, n))``."""
    from pyspark.sql import functions as F

    windows = _ngram_windows_expr(tokens_column, n)
    return F.concat_ws(" ", F.transform(windows, lambda w: F.concat_ws(" ", w)))


def _ngram_counts_positions_spark(sdf, n: int, tokens_column: str = "tokens"):
    """Compter les n-grammes en DataFrame Spark ; colonnes de sortie ``w0..w_{n-1}, count``."""
    from pyspark.sql import functions as F

    if n < 1:
        raise ValueError(f"La longueur de n-gramme doit être >= 1, reçu : {n}")
    if not hasattr(sdf, "rdd"):
        raise TypeError("count_ngrams_spark attend un DataFrame PySpark (pas une liste Python/pandas).")
    if n == 1:
        exploded = sdf.select(F.explode(F.col(tokens_column)).alias("w0"))
    else:
        windows = _ngram_windows_expr(tokens_column, n)
        exploded = sdf.select(F.explode(windows).alias("g")).select(
            *[F.col("g")[i].alias(f"w{i}") for i in range(n)]
        )
    group_cols = [f"w{i}" for i in range(n)]
    return exploded.groupBy(*group_cols).agg(F.count("*").alias("count"))


def count_ngrams_spark(sdf, n: int, tokens_column: str = "tokens"):
    """Comptage distribué des n-grammes via Spark DataFrame ``explode`` + ``groupBy``.

    Renvoie un DataFrame Spark ``(ngram, count)`` (schéma ``string, long``) sans rien
    collecter vers le driver.
    """
    from pyspark.sql import functions as F

    counts = _ngram_counts_positions_spark(sdf, n, tokens_column=tokens_column)
    wcols = [F.col(f"w{i}") for i in range(n)]
    return counts.select(F.concat_ws(" ", *wcols).alias("ngram"), F.col("count").cast("long").alias("count"))


def _empty_pmi_sdf(spark):
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

    schema = StructType(
        [
            StructField("ngram", StringType(), False),
            StructField("count", LongType(), False),
            StructField("pmi", DoubleType(), False),
            StructField("ppmi", DoubleType(), False),
        ]
    )
    return spark.createDataFrame([], schema)


def _compute_pmi_spark(
    counts_df,
    n: int,
    unigram_df,
    n_unigrams: int,
    n_ngrams: int,
    min_count: int,
    spark,
):
    """Calcul Spark SQL de PMI/PPMI aligné formule par formule sur ``compute_pmi``."""
    from pyspark.sql import functions as F

    if n_unigrams == 0 or n_ngrams == 0:
        return _empty_pmi_sdf(spark)

    uni_view = unigram_df.select(
        F.col("token").alias("u_tok"),
        F.col("count").cast("long").alias("u_count"),
    )
    joined = counts_df.filter(F.col("count") >= int(min_count))
    p_indep = F.lit(1.0)
    for i in range(n):
        rhs = uni_view.alias(f"u{i}")
        joined = joined.join(F.broadcast(rhs), F.col(f"w{i}") == F.col(f"u{i}.u_tok"), how="left")
        p_indep = p_indep * (F.col(f"u{i}.u_count").cast("double") / F.lit(float(n_unigrams)))

    # p_joint et p_indep dans l'ordre exact de compute_pmi : count/n_ngrams, puis produit marginal gauche -> droite.
    p_joint = F.col("count").cast("double") / F.lit(float(n_ngrams))
    pmi_expr = F.log(p_joint / p_indep)
    wcols = [F.col(f"w{i}") for i in range(n)]
    return (
        joined.filter(F.coalesce(p_indep, F.lit(0.0)) > 0.0)
        .select(
            F.concat_ws(" ", *wcols).alias("ngram"),
            F.col("count").cast("long").alias("count"),
            pmi_expr.alias("pmi"),
            F.greatest(F.lit(0.0), pmi_expr).alias("ppmi"),
        )
        .orderBy(F.desc("pmi"), F.asc("ngram"))
    )


def compute_collocations_spark(
    sdf,
    cfg: Config,
    tokens_column: str = "tokens",
    spark=None,
) -> dict[str, Any]:
    """Calculer les tables ``unigrams``, ``bigrams_pmi`` et ``trigrams_pmi`` en PySpark DataFrame.

    Ne collecte que les totaux scalaires ``N_unigrams`` et ``N_ngrams`` ; les tables
    résultantes sont des DataFrames Spark prêts à être écrits en Parquet par Spark.
    """
    from pyspark.sql import functions as F

    if not hasattr(sdf, "rdd"):
        raise TypeError("compute_collocations_spark exige un DataFrame PySpark en entrée.")
    session = spark if spark is not None else sdf.sparkSession

    uni_counts = _ngram_counts_positions_spark(sdf, 1, tokens_column=tokens_column).select(
        F.col("w0").alias("token"), F.col("count").cast("long").alias("count")
    )
    # Le total des occurrences d'unigrammes est aussi le total de tokens ; calculé en SQL Scalaire Spark.
    n_unigrams = int(uni_counts.agg(F.sum("count").alias("total")).first()["total"] or 0)

    unigram_out = uni_counts.orderBy(F.desc("count"), F.asc("token"))

    results: dict[str, Any] = {"unigrams": unigram_out}
    for n, min_key, default_min, out_key in (
        (2, "preprocessing.min_pmi_count", 5, "bigrams_pmi"),
        (3, "preprocessing.min_trigram_count", 3, "trigrams_pmi"),
    ):
        counts_df = _ngram_counts_positions_spark(sdf, n, tokens_column=tokens_column)
        n_ngrams = int(counts_df.agg(F.sum("count").alias("total")).first()["total"] or 0)
        min_count = int(cfg.get(min_key, default_min))
        results[out_key] = _compute_pmi_spark(
            counts_df, n, uni_counts, n_unigrams, n_ngrams, min_count, session
        )
        logger.info("Collocations Spark %s : total n-grammes=%d, min_count=%d", out_key, n_ngrams, min_count)

    return results


def compute_pmi(
    ngram_counts: Counter[tuple[str, ...]],
    unigram_counts: Counter[tuple[str, ...]],
    n: int = 2,
    min_count: int = 5,
) -> pd.DataFrame:
    """Calculer la PMI et la PPMI pour une table d'effectifs de n-grammes.

    Pour n > 2, la probabilité au numérateur est la fréquence observée du n-gramme
    et le dénominateur est le produit de ses marginales d'unigrammes (approximation
    standard pour les collocations d'ordre supérieur).
    """
    n_unigrams = sum(unigram_counts.values())
    n_ngrams = sum(ngram_counts.values())
    if n_unigrams == 0 or n_ngrams == 0:
        return pd.DataFrame(columns=["ngram", "count", "pmi", "ppmi"])

    records: list[dict[str, object]] = []
    for gram, count in ngram_counts.items():
        if count < min_count:
            continue
        p_joint = count / n_ngrams
        p_indep = 1.0
        for token in gram:
            p_indep *= unigram_counts.get(token, 0) / n_unigrams
        if p_indep <= 0.0:
            continue
        pmi = math.log(p_joint / p_indep)
        records.append(
            {"ngram": " ".join(gram), "count": count, "pmi": pmi, "ppmi": max(0.0, pmi)}
        )
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("pmi", ascending=False).reset_index(drop=True)
    return df


def compute_collocations(
    token_lists: Iterable[Sequence[str]],
    cfg: Config,
    spark=None,
) -> dict[str, Any]:
    """Renvoyer les tables ``unigrams``, ``bigrams_pmi`` et ``trigrams_pmi``.

    - ``spark is None`` : ``token_lists`` est un itérable local et le résultat est un
      dictionnaire de DataFrames **pandas** (comportement historique inchangé).
    - ``spark`` fourni : ``token_lists`` doit être un **DataFrame PySpark** possédant une
      colonne ``tokens`` (sinon ``TypeError``) ; le résultat est un dictionnaire de
      DataFrames **PySpark** calculés en distribué (aucun ``parallelize`` d'une liste locale).
    """
    if spark is not None or hasattr(token_lists, "rdd"):
        if not hasattr(token_lists, "rdd"):
            raise TypeError(
                "Avec spark non nul, compute_collocations exige un DataFrame PySpark contenant la colonne "
                "'tokens' (jamais une liste Python sérialisée via parallelize). Pour une liste locale, "
                "appeler avec spark=None."
            )
        session = spark if spark is not None else token_lists.sparkSession
        return compute_collocations_spark(token_lists, cfg, tokens_column="tokens", spark=session)

    local_lists = list(token_lists)
    uni = count_ngrams_local(local_lists, 1)
    bi = count_ngrams_local(local_lists, 2)
    tri = count_ngrams_local(local_lists, 3)

    unigram_df = pd.DataFrame(
        sorted(uni.items(), key=lambda kv: -kv[1]), columns=["token", "count"]
    )
    bigram_df = compute_pmi(bi, uni, n=2, min_count=cfg.get("preprocessing.min_pmi_count", 5))
    trigram_df = compute_pmi(tri, uni, n=3, min_count=cfg.get("preprocessing.min_trigram_count", 3))
    logger.info(
        "Collocations : %d unigrammes, %d bigrammes (PMI >= seuil), %d trigrammes (PMI >= seuil)",
        len(unigram_df), len(bigram_df), len(trigram_df),
    )
    return {"unigrams": unigram_df, "bigrams_pmi": bigram_df, "trigrams_pmi": trigram_df}


def save_collocations(tables: dict[str, pd.DataFrame], cfg: Config, output_dir=None) -> None:
    """Sauvegarder les tables pandas locales (mode local explicite uniquement)."""
    parquet_dir = output_dir if output_dir is not None else cfg.path("parquet_dir")
    for key, df in tables.items():
        write_parquet(df, parquet_dir / f"{key}.parquet")
