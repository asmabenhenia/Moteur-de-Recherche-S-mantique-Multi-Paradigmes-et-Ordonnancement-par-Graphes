"""Exécute le prétraitement textuel distribué PySpark dans un dossier de sortie isolé.

Exemples (depuis la racine du projet, avec Python 3.10 de l'environnement du projet) :

    # Petit échantillon réel de 200 documents (lecture seule de data/parquet/documents.parquet)
    python scripts/run_spark_textmining.py --limit 200 --output-dir "%TEMP%/spark_stepA/sample200"

    # Test sur 20 000 documents vers un dossier isolé hors OneDrive (jamais dans data/parquet)
    python scripts/run_spark_textmining.py --limit 20000 --output-dir "%TEMP%/spark_stepA/dev20k"

    # Sur Kaggle (Linux, ~30 Go RAM, Java 11/17 préinstallé) :
    python scripts/run_spark_textmining.py --master "local[4]" --driver-memory 4g --output-dir /tmp/spark_full

Règles garanties par ce script :
- ``--output-dir`` est **obligatoire** et doit être un dossier isolé : tout chemin protégé du
  projet (``data/parquet``, ``data/processed``, ``models``, ``indexes``, ``results``, etc.)
  ou chevauchant l'entrée est refusé avant le démarrage de Spark (code retour 1).
- Aucun repli silencieux vers pandas : si Java 8/11/17 est introuvable, si la session Spark
  ou une étape Spark échoue, le script échoue avec un code retour non nul et un message en français.
- Les journaux sont écrits uniquement dans ``<output_dir>/logs/spark_textmining.log`` :
  ``results/logs/pipeline.log`` n'est jamais ouvert ni modifié.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.preprocessing.spark_pipeline import ensure_safe_output_dir, run_spark_text_pipeline
from src.utils.spark_session import SparkStartupError, resolve_java_home


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prétraitement distribué PySpark (nettoyage, tokenisation, lemmatisation, PMI, TF-IDF) vers un dossier isolé."
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Dossier de sortie isolé OBLIGATOIRE (hors data/parquet, results, models, indexes et hors du dépôt).",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Parquet d'entrée lu en lecture seule (défaut : data/parquet/documents.parquet).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Nombre maximal de documents à lire (ex. 200 ou 20000).")
    parser.add_argument("--mode", choices=["dev", "full"], default=None, help="Mode de configuration (défaut : config.yaml).")
    parser.add_argument("--config", default=None, help="Chemin YAML de configuration alternatif.")
    parser.add_argument("--top-k-tfidf", type=int, default=5, help="Nombre de mots-clés TF-IDF par document (défaut : 5).")
    parser.add_argument("--skip-tfidf", action="store_true", help="Ignorer uniquement l'étape TF-IDF (non recommandé pour Step A).")
    parser.add_argument("--master", default=None, help='Master Spark (défaut config : "local[2]"; sur Kaggle : "local[4]").')
    parser.add_argument("--driver-memory", default=None, help='Mémoire driver JVM (défaut : "1g"; sur Kaggle : "4g").')
    parser.add_argument("--executor-memory", default=None, help='Mémoire exécuteur (défaut : "1g").')
    parser.add_argument("--shuffle-partitions", type=int, default=None, help="Partitions de shuffle Spark (défaut : 8).")
    parser.add_argument("--input-partitions", type=int, default=None, help="Partitions de calcul UDF (défaut : 2 pour local[2], aligné sur les cœurs).")
    parser.add_argument("--java-home", default=None, help="Forcer JAVA_HOME vers un Java 8/11/17 précis (échec strict sinon).")
    return parser


def configure_isolated_logging(output_dir: Path) -> logging.Logger:
    """Configurer les logs sur console UTF-8 et dans <output_dir>/logs/spark_textmining.log uniquement."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root_logger.addHandler(stream)

    file_handler = RotatingFileHandler(
        log_dir / "spark_textmining.log", maxBytes=10 * 1024 * 1024, backupCount=2, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root_logger.addHandler(file_handler)
    return logging.getLogger("run_spark_textmining")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)
    cfg = load_config(config_path=args.config, mode=args.mode)

    spark_overrides: dict = {}
    for cli_key, cfg_key in (
        (args.master, "master"),
        (args.driver_memory, "driver_memory"),
        (args.executor_memory, "executor_memory"),
        (args.shuffle_partitions, "shuffle_partitions"),
        (args.input_partitions, "input_partitions"),
        (args.java_home, "java_home"),
    ):
        if cli_key is not None:
            spark_overrides[cfg_key] = cli_key

    merged_spark_cfg = dict(cfg.get("preprocessing.spark", {}) or {})
    merged_spark_cfg.update(spark_overrides)

    source_input = Path(args.input) if args.input else (cfg.path("parquet_dir") / "documents.parquet")

    # Vérifications bloquantes AVANT de créer le moindre dossier ou fichier journal :
    # 1) sécurité du chemin de sortie ; 2) présence d'un Java 8/11/17 compatible.
    try:
        safe_output = ensure_safe_output_dir(
            args.output_dir,
            input_path=source_input,
            cfg=cfg,
            project_root=cfg.project_root,
        )
        java_home, java_version_line = resolve_java_home(merged_spark_cfg)
    except (ValueError, SparkStartupError) as exc:
        print(f"ERREUR (aucun repli pandas effectué) : {exc}", file=sys.stderr, flush=True)
        return 1

    logger = configure_isolated_logging(safe_output)
    logger.info("Java retenu pour PySpark : %s (%s)", java_version_line, java_home)

    try:
        summary = run_spark_text_pipeline(
            cfg,
            output_dir=safe_output,
            input_path=source_input,
            limit=args.limit,
            top_k_tfidf=args.top_k_tfidf,
            skip_tfidf=args.skip_tfidf,
            spark_overrides=spark_overrides,
        )
    except Exception as exc:  # noqa: BLE001 - code retour 1 garanti, jamais de repli silencieux
        logger.error("ÉCHEC PySpark sans repli vers pandas : %s: %s", type(exc).__name__, exc)
        traceback.print_exc(file=sys.stderr)
        print(
            f"ERREUR : l'exécution PySpark a échoué ({type(exc).__name__} : {exc}). "
            "Aucun repli vers pandas n'a été effectué et aucun artefact dev n'a été modifié.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
