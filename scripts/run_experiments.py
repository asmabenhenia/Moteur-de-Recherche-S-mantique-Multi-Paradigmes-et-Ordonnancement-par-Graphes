"""Exécute les quatre expériences obligatoires (1..4) et enregistre les tableaux et figures réels.

Utilisation :
    python scripts/run_experiments.py --mode dev --experiments 1 2 3 4
    python scripts/run_experiments.py --mode dev --experiments 4

Avec ``SEARCH_CONFIG`` et ``preprocessing.spark.enabled: true``, les expériences lisent les
sorties produites par les étapes Spark (documents, mots-clés TF-IDF Spark, TextRank, BM25,
graphe, PageRank et plongements/index FAISS) et écrivent tableaux, figures et journaux
uniquement dans ``tables_dir``, ``figures_dir`` et ``logs_dir`` de cette configuration.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import torch  # noqa: F401 - charger torch avant sklearn/nltk/OGB sous Windows (WinError 1114)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.evaluation.convergence_analysis import run_convergence_analysis
from src.evaluation.embedding_benchmark import run_embedding_benchmark
from src.evaluation.pagerank_evaluation import run_pagerank_impact
from src.evaluation.textrank_evaluation import run_textrank_evaluation
from src.preprocessing.spark_pipeline import ensure_safe_output_dir
from src.utils.logging_config import configure_script_logging
from src.utils.spark_session import SparkStartupError

# Logger sans fichier à l'import : le fichier est posé dans main() dans cfg.path('logs_dir').
logger = logging.getLogger("experiments")

EXPERIMENTS = {
    1: ("Comparaison des plongements", lambda cfg: run_embedding_benchmark(cfg)),
    2: ("Impact de PageRank", lambda cfg: run_pagerank_impact(cfg)),
    3: ("TextRank vs TF-IDF", lambda cfg: run_textrank_evaluation(cfg)),
    4: ("Convergence de PageRank", lambda cfg: run_convergence_analysis(cfg)),
}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Exécuter les expériences obligatoires")
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    parser.add_argument("--experiments", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    parser.add_argument("--method", default="transformer", help="Plongement utilisé pour l'expérience 2")
    args = parser.parse_args(argv)
    cfg = load_config(mode=args.mode)
    spark_enabled = bool(cfg.get("preprocessing.spark.enabled", False))

    if spark_enabled:
        try:
            for key in ("logs_dir", "tables_dir", "figures_dir"):
                ensure_safe_output_dir(cfg.path(key), input_path=None, cfg=cfg, project_root=cfg.project_root)
        except (ValueError, SparkStartupError) as exc:
            print(f"ERREUR expériences (aucun repli pandas, aucun artefact dev modifié) : {exc}", file=sys.stderr, flush=True)
            return 1

    cfg.ensure_dirs()
    active_logger = configure_script_logging(cfg.path("logs_dir"), name="experiments")
    timings = {}
    try:
        for number in args.experiments:
            name, fn = EXPERIMENTS[number]
            active_logger.info("=== EXPÉRIENCE %d : %s (mode=%s) ===", number, name, cfg.mode)
            start = time.perf_counter()
            if number == 2:
                result = run_pagerank_impact(cfg, method=args.method)
            else:
                result = fn(cfg)
            elapsed = round(time.perf_counter() - start, 3)
            timings[f"exp{number}"] = {"name": name, "elapsed_sec": elapsed}
            summary = result.get("summary", result.get("comparison_table", result.get("table", {})))
            active_logger.info("EXPÉRIENCE %d terminée en %.3f s", number, elapsed)
            print(json.dumps({"experiment": number, "name": name, "elapsed_sec": elapsed, "summary": summary}, indent=2, default=str, ensure_ascii=False), flush=True)
    except Exception as exc:  # noqa: BLE001 - code retour non nul garanti, aucun masquage d'erreur
        active_logger.error("ÉCHEC des expériences : %s: %s", type(exc).__name__, exc)
        traceback.print_exc(file=sys.stderr)
        print(f"ERREUR : échec des expériences ({type(exc).__name__} : {exc}). Aucun artefact dev du projet n'a été modifié.", file=sys.stderr, flush=True)
        return 1

    from src.utils.file_utils import write_json
    write_json(timings, cfg.path("logs_dir") / "experiment_timings.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
