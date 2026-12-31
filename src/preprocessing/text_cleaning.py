"""Normalisation et nettoyage des textes avec exécution PySpark optionnelle.

PySpark est utilisé lorsqu'une SparkSession peut être démarrée (mode full sur un
JDK compatible) ; sinon, un chemin d'exécution local pandas clairement journalisé
est employé afin que le projet reste exécutable sur la station Windows 10 / Java 26 cible.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import pandas as pd

from src.config import Config
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

_LATEX_CMD = re.compile(r"\\([a-zA-Z]+)")
_LATEX_BRACES = re.compile(r"[{}]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_NON_ALPHA = re.compile(r"[^a-z0-9\s\-\.]")
_MULTI_SPACE = re.compile(r"\s+")
_DIGIT_TOKEN = re.compile(r"\b\d+\b")


def clean_text(text: object) -> str:
    """Normaliser une chaîne titre/résumé ; traite correctement None/NaN."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _URL.sub(" ", s)
    s = _EMAIL.sub(" ", s)
    s = _LATEX_CMD.sub(r" \1 ", s)
    s = _LATEX_BRACES.sub(" ", s)
    s = _NON_ALPHA.sub(" ", s)
    s = _DIGIT_TOKEN.sub(" ", s)
    s = _MULTI_SPACE.sub(" ", s).strip()
    return s


def clean_series(series: Iterable[object]) -> list[str]:
    return [clean_text(x) for x in series]


def try_start_spark(cfg: Config):
    """Démarrer une SparkSession locale si l'option est activée et si l'environnement la prend en charge ; renvoyer None sinon.

    Spark 3.5 ne prend pas en charge Java 26 (il requiert Java 8/11/17). En cas
    d'échec du démarrage, le motif est journalisé et les appelants basculent vers
    le mode local documenté.
    """
    spark_cfg = cfg.get("preprocessing.spark", {})
    if not spark_cfg.get("enabled", False):
        return None
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import col, udf
        from pyspark.sql.types import StringType

        builder = (
            SparkSession.builder.master(spark_cfg.get("master", "local[*]"))
            .appName("OGBN-Arxiv Preprocessing")
            .config("spark.driver.memory", spark_cfg.get("driver_memory", "4g"))
            .config("spark.executor.memory", spark_cfg.get("executor_memory", "4g"))
            .config("spark.sql.shuffle.partitions", str(spark_cfg.get("shuffle_partitions", 4)))
            .config("spark.sql.session.timeZone", "UTC")
        )
        session = builder.getOrCreate()
        session.sparkContext.setLogLevel("ERROR")
        logger.info("Session PySpark active : %s (Java %s)", session.version, _java_version())
        return session
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "PySpark indisponible (%s : %s). Bascule vers le mode local pandas documenté.",
            type(exc).__name__, str(exc)[:200],
        )
        return None


def _java_version() -> str:
    import subprocess

    try:
        out = subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT, text=True, timeout=10)
        return out.splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def clean_dataframe(df: pd.DataFrame, cfg: Config, spark=None) -> pd.DataFrame:
    """Ajouter les colonnes ``clean_title`` / ``clean_abstract`` / ``clean_text``.

    Utilise une UDF PySpark lorsque ``spark`` est fourni ; sinon, un traitement
    local de type pandas. Les deux chemins implémentent exactement la même fonction
    ``clean_text``.
    """
    out = df.copy()
    if spark is not None:
        from pyspark.sql import functions as F
        from pyspark.sql.types import StringType

        clean_udf = F.udf(clean_text, StringType())
        sdf = spark.createDataFrame(out[["node_id", "title", "abstract"]])
        sdf = sdf.withColumn("clean_title", clean_udf(F.col("title")))
        sdf = sdf.withColumn("clean_abstract", clean_udf(F.col("abstract")))
        sdf = sdf.withColumn("clean_text", F.concat_ws(" ", F.col("clean_title"), F.col("clean_abstract")))
        cleaned = sdf.toPandas()
        out = out.merge(
            cleaned[["node_id", "clean_title", "clean_abstract", "clean_text"]],
            on="node_id", how="left", validate="one_to_one",
        )
        logger.info("%d documents nettoyés à l'aide d'une UDF PySpark", len(out))
    else:
        out["clean_title"] = clean_series(out["title"])
        out["clean_abstract"] = clean_series(out["abstract"])
        out["clean_text"] = (out["clean_title"] + " " + out["clean_abstract"]).str.strip()
        logger.info("%d documents nettoyés en mode local", len(out))
    return out
