"""Tokenisation par expressions régulières et extraction de bigrammes/trigrammes."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Sequence

from src.config import Config
from src.preprocessing.stopwords import get_stopwords, remove_stopwords
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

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
    """Tokeniser un texte normalisé en jetons alphanumériques minuscules."""
    if not text:
        return []
    raw = _TOKEN_RE.findall(str(text).lower())
    tokens = [t.strip("-") for t in raw if min_len <= len(t.strip("-")) <= max_len]
    if remove_stops:
        tokens = remove_stopwords(tokens, stopwords if stopwords is not None else get_stopwords())
    return tokens


def extract_ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """Extraire les n-grammes contigus d'une séquence de jetons."""
    if n < 1 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def tokenize_dataframe(df, cfg: Config, text_column: str = "clean_text"):
    """Tokeniser un DataFrame pandas ou un DataFrame Spark en préservant son type.

    - DataFrame pandas : renvoie un DataFrame pandas avec la colonne ``tokens`` ;
    - DataFrame PySpark (détecté via ``rdd``) : ajoute ``tokens`` via une UDF PySpark
      s'exécutant dans les workers et **renvoie un DataFrame PySpark** (aucune collecte
      ``toPandas`` vers le driver).
    """
    min_len = cfg.get("preprocessing.min_token_len", 2)
    max_len = cfg.get("preprocessing.max_token_len", 40)

    if hasattr(df, "rdd"):  # DataFrame PySpark
        from functools import partial

        from pyspark.sql import functions as F
        from pyspark.sql.types import ArrayType, StringType

        from src.preprocessing.spark_functions import tokenize_only_text

        tok_udf = F.udf(partial(tokenize_only_text, min_len=min_len, max_len=max_len), ArrayType(StringType()))
        logger.info("Tokenisation distribuée PySpark (UDF workers, sans collecte driver)")
        return df.withColumn("tokens", tok_udf(F.col(text_column)))

    stop = get_stopwords()
    pdf = df.copy()
    pdf["tokens"] = [
        tokenize(t, min_len=min_len, max_len=max_len, stopwords=stop) for t in pdf[text_column].fillna("")
    ]
    return pdf
