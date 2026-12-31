"""Orchestration du prétraitement de bout en bout -> ``processed_documents.parquet``."""

from __future__ import annotations

import pandas as pd

from src.config import Config, load_config
from src.preprocessing.collocations import compute_collocations, save_collocations
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.text_cleaning import clean_dataframe, try_start_spark
from src.preprocessing.tokenization import extract_ngrams, tokenize_dataframe
from src.utils.file_utils import read_parquet, write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def preprocess_corpus(cfg: Config | None = None, use_spark: bool | None = None) -> pd.DataFrame:
    """Nettoyer, tokeniser, lemmatiser, extraire les n-grammes et calculer les collocations par PMI.

    Si ``use_spark`` vaut True (ou automatiquement en mode full lorsque l'option est
    activée dans la configuration), le nettoyage/la tokenisation et le comptage des
    n-grammes passent par PySpark ; sinon, le mode local documenté est utilisé.
    """
    cfg = cfg or load_config()
    docs = read_parquet(cfg.path("parquet_dir") / "documents.parquet")
    spark = None
    enable_spark = use_spark if use_spark is not None else bool(cfg.get("preprocessing.spark.enabled", False))
    if enable_spark:
        spark = try_start_spark(cfg)

    try:
        cleaned = clean_dataframe(docs, cfg, spark=spark)
        tokenized = tokenize_dataframe(cleaned, cfg, text_column="clean_text") if spark is None else _spark_tokenize(cleaned, cfg, spark)
    finally:
        if spark is not None:
            spark.stop()

    tokenized["tokens"] = [lemmatize_tokens(t) for t in tokenized["tokens"]]
    tokenized["bigrams"] = [" ".join(" ".join(ng) for ng in extract_ngrams(t, 2)) for t in tokenized["tokens"]]
    tokenized["trigrams"] = [" ".join(" ".join(ng) for ng in extract_ngrams(t, 3)) for t in tokenized["tokens"]]
    tokenized["token_count"] = tokenized["tokens"].map(len)
    tokenized["processed_text"] = [" ".join(t) for t in tokenized["tokens"]]

    out = tokenized[
        [
            "node_id", "paper_id", "title", "abstract", "year", "label", "split",
            "clean_title", "clean_abstract", "clean_text", "processed_text", "tokens",
            "bigrams", "trigrams", "token_count",
        ]
    ]
    write_parquet(out, cfg.path("parquet_dir") / "processed_documents.parquet")
    logger.info("Enregistrement de processed_documents.parquet (%d lignes)", len(out))

    collocations = compute_collocations(out["tokens"], cfg)
    save_collocations(collocations, cfg)
    return out


def _spark_tokenize(df: pd.DataFrame, cfg: Config, spark) -> pd.DataFrame:
    from pyspark.sql import functions as F
    from pyspark.sql.types import ArrayType, StringType

    from src.preprocessing.stopwords import get_stopwords
    from src.preprocessing.tokenization import tokenize

    stop = get_stopwords()
    min_len, max_len = cfg.get("preprocessing.min_token_len", 2), cfg.get("preprocessing.max_token_len", 40)

    def _tok(text: str) -> list[str]:
        return tokenize(text or "", min_len=min_len, max_len=max_len, stopwords=stop)

    sdf = spark.createDataFrame(df)
    sdf = sdf.withColumn("tokens", F.udf(_tok, ArrayType(StringType()))(F.col("clean_text")))
    return sdf.toPandas()


if __name__ == "__main__":
    result = preprocess_corpus()
    print(result[["node_id", "title", "token_count"]].head())
