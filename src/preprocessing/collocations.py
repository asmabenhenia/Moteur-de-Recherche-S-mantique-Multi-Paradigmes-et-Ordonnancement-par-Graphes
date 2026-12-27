"""Collocation detection with Pointwise Mutual Information (PMI).

PMI(w1, w2) = log( P(w1, w2) / (P(w1) * P(w2)) )

Probabilities are estimated from corpus counts:
    P(w)       = C(w)  / N_unigrams
    P(w1, w2)  = C(w1, w2) / N_bigrams
Rare pairs (below ``min_pmi_count``) are excluded to avoid inflated PMI on
singleton coincidences.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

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


def count_ngrams_spark(spark, token_lists: Iterable[Sequence[str]], n: int) -> Counter:
    """Distributed n-gram counting via Spark RDD flatMap + reduceByKey."""
    rdd = spark.sparkContext.parallelize(list(token_lists))
    if n == 1:
        pairs = rdd.flatMap(lambda toks: [(tok, 1) for tok in toks])
    else:
        pairs = rdd.flatMap(lambda toks: [(ng, 1) for ng in extract_ngrams(toks, n)])
    aggregated = pairs.reduceByKey(lambda a, b: a + b).collect()
    return Counter({ng: int(c) for ng, c in aggregated})


def compute_pmi(
    ngram_counts: Counter[tuple[str, ...]],
    unigram_counts: Counter[tuple[str, ...]],
    n: int = 2,
    min_count: int = 5,
) -> pd.DataFrame:
    """Compute PMI and PPMI for an n-gram count table.

    For n > 2 the numerator probability is the observed n-gram frequency and
    the denominator is the product of its unigram marginals (a standard
    approximation for higher-order collocations).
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
) -> dict[str, pd.DataFrame]:
    """Return unigram counts, bigram PMI, and trigram PMI tables."""
    token_lists = list(token_lists)
    counter_fn = count_ngrams_spark if spark is not None else count_ngrams_local
    uni = counter_fn(token_lists, 1)
    bi = counter_fn(token_lists, 2)
    tri = counter_fn(token_lists, 3)

    unigram_df = pd.DataFrame(
        sorted(uni.items(), key=lambda kv: -kv[1]), columns=["token", "count"]
    )
    bigram_df = compute_pmi(bi, uni, n=2, min_count=cfg.get("preprocessing.min_pmi_count", 5))
    trigram_df = compute_pmi(tri, uni, n=3, min_count=cfg.get("preprocessing.min_trigram_count", 3))
    logger.info(
        "Collocations: %d unigrams, %d bigrams (PMI>=count), %d trigrams (PMI>=count)",
        len(unigram_df), len(bigram_df), len(trigram_df),
    )
    return {"unigrams": unigram_df, "bigrams_pmi": bigram_df, "trigrams_pmi": trigram_df}


def save_collocations(tables: dict[str, pd.DataFrame], cfg: Config) -> None:
    parquet_dir = cfg.path("parquet_dir")
    for key, df in tables.items():
        write_parquet(df, parquet_dir / f"{key}.parquet")
