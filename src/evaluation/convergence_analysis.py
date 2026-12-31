"""EXPÉRIENCE 4 — Convergence de PageRank pour alpha dans {0.5, 0.85, 0.95}.

Enregistre l'historique complet de l'erreur L1 ||r(t+1) - r(t)||_1, le nombre
d'itérations, le temps CPU, le nombre de nœuds pendants et l'erreur finale.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config, load_config
from src.graph.graph_builder import build_citation_graph
from src.graph.pagerank_scratch import pagerank_power_iteration
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def run_convergence_analysis(cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    graph = build_citation_graph(cfg)
    alphas = [float(a) for a in cfg.get("experiments.convergence_alphas", [0.5, 0.85, 0.95])]
    tol = float(cfg.get("experiments.convergence_tol", 1e-6))
    max_iter = int(cfg.get("experiments.convergence_max_iter", 100))

    summaries, histories = [], []
    for alpha in alphas:
        res = pagerank_power_iteration(graph.adj, alpha=alpha, tol=tol, max_iter=max_iter)
        summaries.append(
            {
                "alpha": alpha,
                "iterations": res.iterations,
                "converged": res.converged,
                "final_l1_error": res.final_l1_error,
                "elapsed_sec": round(res.elapsed_sec, 4),
                "dangling_nodes": res.dangling_nodes,
                "rank_sum": round(float(res.ranks.sum()), 8),
                "mean_spmv_sec": round(res.elapsed_sec / max(res.iterations, 1), 6),
            }
        )
        for t, err in enumerate(res.l1_errors, start=1):
            histories.append({"alpha": alpha, "iteration": t, "l1_error": err})
        logger.info("alpha=%.2f -> %d itérations, %.3fs, convergence=%s", alpha, res.iterations, res.elapsed_sec, res.converged)

    summary_df = pd.DataFrame(summaries)
    history_df = pd.DataFrame(histories)
    tables_dir, figures_dir = cfg.path("tables_dir"), cfg.path("figures_dir")
    summary_df.to_csv(tables_dir / "exp4_convergence_summary.csv", index=False)
    history_df.to_csv(tables_dir / "exp4_l1_history.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for alpha in alphas:
        sub = history_df[history_df["alpha"] == alpha]
        ax.plot(sub["iteration"], sub["l1_error"], marker="o", markersize=3, label=f"alpha = {alpha}")
    ax.axhline(tol, color="red", linestyle="--", linewidth=1, label=f"tol = {tol:.0e}")
    ax.set_yscale("log")
    ax.set_xlabel("Itération de puissance t")
    ax.set_ylabel("||r(t+1) - r(t)||_1 (échelle logarithmique)")
    ax.set_title("Expérience 4 — Convergence de PageRank selon le facteur d'amortissement")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "exp4_convergence_curves.png", dpi=140)
    plt.close(fig)

    out = {
        "mode": cfg.mode,
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "tol": tol,
        "max_iter": max_iter,
        "summary": summaries,
        "analysis": (
            "L'erreur L1 se contracte approximativement de façon géométrique à un rythme régi "
            "par alpha ; une valeur plus élevée d'alpha ralentit la convergence et accroît tant "
            "le nombre d'itérations que le temps CPU, tout en conservant davantage de poids à la "
            "structure des liens de citation par rapport à la téléportation."
        ).replace("thecitation", "the citation"),
    }
    write_json(out, tables_dir / "exp4_convergence.json")
    return out


if __name__ == "__main__":
    print(json.dumps(run_convergence_analysis(), indent=2))
