"""Orchestration du prétraitement -> ``processed_documents.parquet`` et collocations PMI.

Deux modes explicitement distincts, sans jamais basculer silencieusement de l'un à l'autre :
- mode local explicite (``use_spark=False`` ou ``preprocessing.spark.enabled: false``) :
  chemin historique pandas/NLTK, écrit les fichiers Parquet du dossier configuré ;
- mode Spark demandé (``use_spark=True`` ou ``preprocessing.spark.enabled: true``) :
  tout est calculé et écrit en PySpark (nettoyage, tokenisation, stopwords, lemmatisation,
  n-grammes, PMI/PPMI, TF-IDF) dans un **dossier isolé** validé par ``ensure_safe_output_dir``.
  Les artefacts ``data/parquet`` du projet ne sont jamais modifiés par ce chemin. Pour
  préserver la signature historique ``-> pd.DataFrame`` de ``preprocess_corpus``, seul le
  Parquet final ``processed_documents.parquet`` déjà écrit par Spark est relu à la fin ;
  pour les gros corpus, préférer directement ``run_spark_text_pipeline`` ou le script
  ``scripts/run_spark_textmining.py`` qui ne chargent jamais le corpus dans un DataFrame pandas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config, load_config
from src.preprocessing.collocations import compute_collocations, save_collocations
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.text_cleaning import clean_dataframe
from src.preprocessing.tokenization import extract_ngrams, tokenize_dataframe
from src.utils.file_utils import read_parquet, write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

OUTPUT_COLUMN_ORDER: list[str] = [
    "node_id", "paper_id", "title", "abstract", "year", "label", "split",
    "clean_title", "clean_abstract", "clean_text", "processed_text", "tokens",
    "bigrams", "trigrams", "token_count",
]


def preprocess_corpus(
    cfg: Config | None = None,
    use_spark: bool | None = None,
    output_dir: Path | str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Nettoyer, tokeniser, lemmatiser, extraire les n-grammes et calculer les collocations par PMI.

    - ``use_spark=True`` (ou ``preprocessing.spark.enabled: true``) : exécute PySpark de bout
      en bout SANS repli silencieux et écrit toutes les sorties dans ``output_dir`` s'il est
      fourni (sinon dans un dossier isolé sous le dossier temporaire système). Toute erreur
      Java/Spark lève une exception en français. Ne touche jamais ``data/parquet``.
    - ``use_spark=False`` (défaut de ``configs/config.yaml``) : exécute le traitement local
      pandas historique et écrit dans ``cfg.path('parquet_dir')`` (ou ``output_dir``).
    """
    cfg = cfg or load_config()
    enable_spark = use_spark if use_spark is not None else bool(cfg.get("preprocessing.spark.enabled", False))

    if enable_spark:
        from src.preprocessing.spark_pipeline import (
            default_isolated_output_dir,
            ensure_safe_output_dir,
            run_spark_text_pipeline,
        )

        source_path = cfg.path("parquet_dir") / "documents.parquet"
        target_dir = Path(output_dir) if output_dir is not None else default_isolated_output_dir(cfg)
        safe_dir = ensure_safe_output_dir(
            target_dir,
            input_path=source_path if source_path.exists() else None,
            cfg=cfg,
            project_root=cfg.project_root,
        )
        summary = run_spark_text_pipeline(
            cfg,
            output_dir=safe_dir,
            input_path=source_path,
            limit=limit,
        )
        logger.info(
            "Prétraitement Spark terminé dans le dossier isolé %s (PMI=%s, TF-IDF lignes=%s) ; "
            "relecture pandas uniquement du Parquet final pour compatibilité du type de retour.",
            safe_dir,
            summary["collocations_rows"],
            summary["tfidf_keywords_rows"],
        )
        return read_parquet(safe_dir / "processed_documents.parquet")

    # Mode local pandas explicite (chemin historique).
    docs = read_parquet(cfg.path("parquet_dir") / "documents.parquet")
    if limit is not None:
        docs = docs.head(int(limit)).copy()

    cleaned = clean_dataframe(docs, cfg)
    tokenized = tokenize_dataframe(cleaned, cfg, text_column="clean_text")
    tokenized["tokens"] = [lemmatize_tokens(t) for t in tokenized["tokens"]]
    tokenized["bigrams"] = [" ".join(" ".join(ng) for ng in extract_ngrams(t, 2)) for t in tokenized["tokens"]]
    tokenized["trigrams"] = [" ".join(" ".join(ng) for ng in extract_ngrams(t, 3)) for t in tokenized["tokens"]]
    tokenized["token_count"] = tokenized["tokens"].map(len)
    tokenized["processed_text"] = [" ".join(t) for t in tokenized["tokens"]]

    out = tokenized[OUTPUT_COLUMN_ORDER]
    target_dir = Path(output_dir) if output_dir is not None else cfg.path("parquet_dir")
    target_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(out, target_dir / "processed_documents.parquet")
    logger.info("Enregistrement de processed_documents.parquet (%d lignes, mode local)", len(out))

    collocations = compute_collocations(out["tokens"], cfg)
    save_collocations(collocations, cfg, output_dir=target_dir)
    return out


if __name__ == "__main__":
    result = preprocess_corpus()
    print(result[["node_id", "title", "token_count"]].head())
