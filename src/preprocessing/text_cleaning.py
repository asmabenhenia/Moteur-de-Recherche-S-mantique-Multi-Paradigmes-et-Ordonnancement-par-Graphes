"""Normalisation et nettoyage des textes (PySpark distribué ou local pandas explicite).

Règle stricte : lorsque Spark est demandé (``preprocessing.spark.enabled: true`` ou
``use_spark=True``), PySpark doit réellement démarrer et exécuter les UDF. Aucun échec
Java/Spark n'entraîne de bascule silencieuse vers pandas : une erreur en français est
levée. Le chemin local pandas n'est emprunté que lorsque le mode local est explicitement
choisi (``use_spark=False`` ou ``spark.enabled: false``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import TYPE_CHECKING, Iterable

from src.utils.logging_config import get_logger

if TYPE_CHECKING:  # Importé uniquement pour le typage (évite de charger pandas/yaml dans les workers)
    import pandas as pd

    from src.config import Config

logger = get_logger(__name__)

_LATEX_CMD = re.compile(r"\\([a-zA-Z]+)")
# Commandes de mise en forme ou de référence, sans contenu : supprimées. Les autres noms
# (lettres grecques, opérateurs comme \alpha ou \log) restent des mots.
_LATEX_FORMAT = re.compile(
    r"\\(?:textit|textbf|texttt|textsc|textrm|textsf|text|emph|em|bf|it|rm|sc|cal|"
    r"mathcal|mathbb|mathbf|mathrm|mathsf|mathit|boldsymbol|left|right|frac|cite|ref|label)(?![a-zA-Z])"
)
_LATEX_BRACES = re.compile(r"[{}]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_NON_ALPHA = re.compile(r"[^a-z0-9\s\-\.]")
_MULTI_SPACE = re.compile(r"\s+")
_DIGIT_TOKEN = re.compile(r"\b\d+\b")


def clean_text(text: object) -> str:
    """Normaliser une chaîne titre/résumé ; traite correctement None/NaN."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = str(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _URL.sub(" ", s)
    s = _EMAIL.sub(" ", s)
    s = _LATEX_FORMAT.sub(" ", s)
    s = _LATEX_CMD.sub(r" \1 ", s)
    s = _LATEX_BRACES.sub(" ", s)
    s = _NON_ALPHA.sub(" ", s)
    s = _DIGIT_TOKEN.sub(" ", s)
    s = _MULTI_SPACE.sub(" ", s).strip()
    return s


def clean_series(series: Iterable[object]) -> list[str]:
    return [clean_text(x) for x in series]


def get_spark_for_config(cfg: Config) -> tuple[object, bool]:
    """Démarrer ou réutiliser une SparkSession pour le prétraitement, de façon stricte.

    Renvoie ``(session, est_proprietaire)``. Lève ``SparkStartupError`` si Spark ne
    peut pas démarrer (Java absent ou non 8/11/17, échec JVM, etc.) : jamais de repli
    silencieux vers pandas.
    """
    from src.utils.spark_session import get_spark_session

    return get_spark_session(spark_cfg=cfg.get("preprocessing.spark", {}))


def _java_version() -> str:
    """Version de Java effectivement utilisée par Spark (interroge ``JAVA_HOME`` en priorité)."""
    from src.utils.spark_session import _java_version as _impl

    return _impl()


def clean_dataframe(df, cfg: Config, spark=None):
    """Ajouter les colonnes ``clean_title`` / ``clean_abstract`` / ``clean_text``.

    Préserve le type du DataFrame d'entrée :
    - DataFrame PySpark (détecté via ``rdd``) : nettoyage par UDF distribuée, renvoie un
      DataFrame PySpark (aucune collecte ``toPandas``) ;
    - DataFrame pandas : traitement local identique à l'historique du projet.

    Les deux chemins appellent exactement la même fonction ``clean_text``. L'argument
    ``spark`` est conservé pour la compatibilité des appels existants.
    """
    if hasattr(df, "rdd"):
        from pyspark.sql import functions as F
        from pyspark.sql.types import StringType

        clean_udf = F.udf(clean_text, StringType())
        out = df.withColumn("clean_title", clean_udf(F.col("title")))
        out = out.withColumn("clean_abstract", clean_udf(F.col("abstract")))
        # ``trim`` est indispensable : ``concat_ws`` laisse une espace initiale si clean_title est vide.
        return out.withColumn(
            "clean_text", F.trim(F.concat_ws(" ", F.col("clean_title"), F.col("clean_abstract")))
        )

    out = df.copy()
    out["clean_title"] = clean_series(out["title"])
    out["clean_abstract"] = clean_series(out["abstract"])
    out["clean_text"] = (out["clean_title"] + " " + out["clean_abstract"]).str.strip()
    logger.info("%d documents nettoyés en mode local", len(out))
    return out
