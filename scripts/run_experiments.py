"""Exécute les quatre expériences obligatoires (1..4) et enregistre les tableaux et figures réels.

Utilisation :
    python scripts/run_experiments.py --mode dev --experiments 1 2 3 4
    python scripts/run_experiments.py --mode dev --experiments 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from src.utils.logging_config import setup_logging

logger = setup_logging("experiments", log_dir=PROJECT_ROOT / "results" / "logs")

EXPERIMENTS = {
    1: ("Comparaison des plongements", lambda cfg: run_embedding_benchmark(cfg)),
    2: ("Impact de PageRank", lambda cfg: run_pagerank_impact(cfg)),
    3: ("TextRank vs TF-IDF", lambda cfg: run_textrank_evaluation(cfg)),
    4: ("Convergence de PageRank", lambda cfg: run_convergence_analysis(cfg)),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Exécuter les expériences obligatoires")
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    parser.add_argument("--experiments", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    parser.add_argument("--method", default="transformer", help="Plongement utilisé pour l'expérience 2")
    args = parser.parse_args()
    cfg = load_config(mode=args.mode)
    cfg.ensure_dirs()
    timings = {}
    for number in args.experiments:
        name, fn = EXPERIMENTS[number]
        logger.info("=== EXPÉRIENCE %d : %s (mode=%s) ===", number, name, cfg.mode)
        start = time.perf_counter()
        if number == 2:
            from src.evaluation.pagerank_evaluation import run_pagerank_impact
            result = run_pagerank_impact(cfg, method=args.method)
        else:
            result = fn(cfg)
        elapsed = round(time.perf_counter() - start, 3)
        timings[f"exp{number}"] = {"name": name, "elapsed_sec": elapsed}
        summary = result.get("summary", result.get("comparison_table", result.get("table", {})))
        print(json.dumps({"experiment": number, "name": name, "elapsed_sec": elapsed, "summary": summary}, indent=2, default=str))
    from src.utils.file_utils import write_json
    write_json(timings, cfg.path("logs_dir") / "experiment_timings.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
