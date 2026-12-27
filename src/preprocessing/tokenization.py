"""Regex tokenization and bigram/trigram extraction."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Sequence

from src.config import Config
from src.preprocessing.stopwords import get_stopwords, remove_stopwords

_TOKEN_RE = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)?")


@lru_cache(maxsize=16)
def _compiled_token_pattern(min_len: int, max_len: int) -> re.Pattern[str]:
    return re.compile(rf"[a-z][a-z0-9]*(?:-[a-z0-9]+)?{{0,{max_len - 1}}}")


def tokenize(
    text: str,
    min_len: int = 2,
    max_len: int = 40,
    stopwords: set[str] | None = None,
    remove_stops: bool = True,
) -> list[str]:
    """Tokenize normalized text into lowercase alphanumeric tokens."""
    if not text:
        return []
    raw = _TOKEN_RE.findall(str(text).lower())
    tokens = [t.strip("-") for t in raw if min_len <= len(t.strip("-")) <= max_len]
    if remove_stops:
        tokens = remove_stopwords(tokens, stopwords if stopwords is not None else get_stopwords())
    return tokens


def extract_ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """Extract contiguous n-grams from a token sequence."""
    if n < 1 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def tokenize_dataframe(df, cfg: Config, text_column: str = "clean_text"):
    """Tokenize a pandas DataFrame or a Spark DataFrame.

    For pandas the result is a list-of-strings column ``tokens``.
    For Spark, tokenization occurs in a Python UDF before collecting to pandas.
    """
    min_len = cfg.get("preprocessing.min_token_len", 2)
    max_len = cfg.get("preprocessing.max_token_len", 40)
    stop = get_stopwords()

    def _tok(text: str) -> list[str]:
        return tokenize(text or "", min_len=min_len, max_len=max_len, stopwords=stop)

    if hasattr(df, "rdd"):  # PySpark DataFrame
        from pyspark.sql import functions as F
        from pyspark.sql.types import ArrayType, StringType

        udf = F.udf(_tok, ArrayType(StringType()))
        pdf = df.withColumn("tokens", udf(F.col(text_column))).toPandas()
    else:
        pdf = df.copy()
        pdf["tokens"] = [_tok(t) for t in pdf[text_column].fillna("")]
    return pdf
