"""EXPÉRIENCE 1 — LSA vs. FastText vs. Sentence Transformers.

Mesure le temps d'entraînement, le temps d'encodage, la taille de l'index,
la latence moyenne d'inférence des requêtes et le chevauchement Top-10 sur
les dix requêtes de référence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config, load_config
from src.ranking.search_engine import SearchEngine
from src.utils.file_utils import read_json, write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)
METHODS = ("lsa", "fasttext", "transformer")


def run_embedding_benchmark(cfg: Config | None = None, top_k: int = 10) -> dict:
    cfg = cfg or load_config()
    queries = cfg.load_queries()
    engine = SearchEngine(cfg)
    rows = []
    per_query: dict[str, dict[str, dict]] = {}
    for method in METHODS:
        stats = read_json(cfg.path("results_dir") / "tables" / f"embedding_stats_{method}.json")
        # S'assurer que l'encodeur et l'index sont chargés avant de chronométrer les requêtes
        engine.encode_query(queries[0]["query"], method)
        engine.load_index(method)
        latencies = []
        results = {}
        for q in queries:
            start = time.perf_counter()
            node_ids, scores = engine.semantic_candidates(q["query"], method, top_k=top_k)
            latencies.append(time.perf_counter() - start)
            results[q["id"]] = {
                "query": q["query"],
                "category": q["category"],
                "node_ids": node_ids.tolist(),
                "scores": [round(float(s), 5) for s in scores],
            }
        per_query[method] = results
        rows.append(
            {
                "method": method,
                "model": stats["model_name"],
                "embedding_dim": stats["embedding_dim"],
                "num_documents": stats["num_documents"],
                "training_sec": round(float(stats["training_sec"]), 3),
                "encoding_sec": round(float(stats["encoding_sec"]), 3),
                "index_type": stats["index_type"],
                "index_size_mb": round(stats["index_bytes"] / 1e6, 3),
                "avg_query_ms": round(1000.0 * sum(latencies) / len(latencies), 3),
                "min_query_ms": round(1000.0 * min(latencies), 3),
                "max_query_ms": round(1000.0 * max(latencies), 3),
            }
        )
        logger.info("Évaluation comparative de %s : latence moyenne des requêtes %.2f ms", method, rows[-1]["avg_query_ms"])

    table = pd.DataFrame(rows)
    tables_dir = cfg.path("tables_dir")
    figures_dir = cfg.path("figures_dir")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / "exp1_embedding_comparison.csv", index=False)

    # Chevauchement Top-10 (Jaccard) entre paires de méthodes sur l'ensemble des requêtes
    overlap = []
    for a, b in (("lsa", "fasttext"), ("lsa", "transformer"), ("fasttext", "transformer")):
        vals = []
        for q in queries:
            s1, s2 = set(per_query[a][q["id"]]["node_ids"]), set(per_query[b][q["id"]]["node_ids"])
            vals.append(len(s1 & s2) / max(len(s1 | s2), 1))
        overlap.append({"pair": f"{a} vs {b}", "mean_top10_jaccard": round(sum(vals) / len(vals), 4)})
    pd.DataFrame(overlap).to_csv(tables_dir / "exp1_top10_overlap.csv", index=False)

    _plot_bar(
        table, "method", "training_sec", "Temps d'entraînement + d'encodage (s)",
        "Expérience 1 — Temps de construction par famille de plongements", figures_dir / "exp1_training_time.png",
    )
    _plot_bar(
        table, "method", "avg_query_ms", "Inférence moyenne par requête (ms)",
        "Expérience 1 — Latence moyenne des requêtes", figures_dir / "exp1_query_latency.png",
    )
    _plot_bar(
        table, "method", "index_size_mb", "Taille de l'index (Mo)",
        "Expérience 1 — Taille de l'index enregistré", figures_dir / "exp1_index_size.png",
    )

    write_json(
        {
            "queries": queries,
            "comparison_table": rows,
            "top10_overlap": overlap,
            "top10_results": per_query,
            "mode": cfg.mode,
        },
        tables_dir / "exp1_embedding_benchmark.json",
    )
    return {"table": rows, "overlap": overlap}


def _plot_bar(df: pd.DataFrame, x: str, y: str, ylabel: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df[x], df[y], color=["#2b6cb0", "#dd6b20", "#2f855a"][: len(df)])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for i, val in enumerate(df[y]):
        ax.text(i, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run_embedding_benchmark(), indent=2))
