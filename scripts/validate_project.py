"""Validation finale du projet : vérification de la structure, des artefacts, des dépendances et des rapports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch  # noqa: F401 - charger torch avant sklearn/nltk/OGB sous Windows (WinError 1114)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.utils.file_utils import read_json
from src.utils.logging_config import setup_logging

logger = setup_logging("validate", log_dir=PROJECT_ROOT / "results" / "logs")

REQUIRED_DIRS = [
    "src/data_ingestion", "src/preprocessing", "src/text_mining", "src/embeddings",
    "src/graph", "src/ranking", "src/evaluation", "src/utils", "app/pages",
    "app/components", "notebooks", "scripts", "tests", "configs",
    "results/figures", "results/tables", "data/raw/ogbn_arxiv", "data/parquet",
]
REQUIRED_FILES = [
    "requirements.txt", "README.md", "run.py", "configs/config.yaml",
    "configs/queries.json", "results/tables/exp1_embedding_comparison.csv",
    "results/tables/exp2_summary.csv", "results/tables/exp3_textrank_vs_tfidf.csv",
    "results/tables/exp4_convergence_summary.csv",
    "results/figures/exp4_convergence_curves.png",
]

PARQUET_FILES = [
    "documents.parquet", "edges.parquet", "node_mapping.parquet",
    "processed_documents.parquet", "tfidf_keywords.parquet", "textrank_keywords.parquet",
    "unigrams.parquet", "bigrams_pmi.parquet", "trigrams_pmi.parquet",
]


def validate(mode: str | None = None) -> dict:
    cfg = load_config(mode=mode)
    checks: dict[str, bool | str] = {}
    for d in REQUIRED_DIRS:
        checks[f"dir:{d}"] = (PROJECT_ROOT / d).is_dir()
    for f in REQUIRED_FILES:
        checks[f"file:{f}"] = (PROJECT_ROOT / f).is_file()
    for f in PARQUET_FILES:
        checks[f"parquet:{f}"] = (cfg.path("parquet_dir") / f).is_file()
    for method in ("lsa", "fasttext", "transformer"):
        checks[f"embeddings:{method}"] = (cfg.path("models_dir") / method / f"{method}_embeddings.npy").is_file()
        checks[f"faiss:{method}"] = (cfg.path("indexes_dir") / method / "faiss.index").is_file()
    checks["bm25"] = (cfg.path("models_dir") / "bm25" / "bm25_tf.npz").is_file()
    checks["global_pagerank"] = (cfg.path("processed_dir") / "global_pagerank.npy").is_file()

    report_path = cfg.path("dataset_report")
    checks["dataset_report"] = report_path.is_file()
    if report_path.is_file():
        rep = read_json(report_path)
        checks["min_100k_matched"] = bool(rep.get("full_corpus", {}).get("num_matched_paper_ids", 0) >= 100000)
        checks["zero_invalid_edges"] = rep.get("invalid_graph_references", 1) == 0
    else:
        checks["min_100k_matched"] = False
        checks["zero_invalid_edges"] = False

    passed = sum(1 for v in checks.values() if v is True)
    failed = {k: v for k, v in checks.items() if v is not True}
    out = {
        "mode": cfg.mode,
        "passed": passed,
        "total": len(checks),
        "all_passed": not failed,
        "failed": failed,
    }
    out_path = cfg.path("logs_dir") / "validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Validation : %d/%d vérifications réussies ; rapport=%s", passed, len(checks), out_path)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    args = parser.parse_args()
    res = validate(args.mode)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["all_passed"] else 1)
