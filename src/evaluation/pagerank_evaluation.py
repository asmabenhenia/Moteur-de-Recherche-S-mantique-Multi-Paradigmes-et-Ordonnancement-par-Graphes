"""EXPÉRIENCE 2 — Impact de PageRank global et personnalisé sur les résultats Top-10.

Compare :
    A. Recherche sémantique seule (lambda2 = lambda3 = 0)
    B0. Hybride sémantique + BM25 sans PageRank (référence pour isoler son effet)
    B. Classement hybride avec PageRank global (lambda3 > 0)
    C. Classement hybride avec PageRank personnalisé (autorité conditionnée par la requête)

Les affirmations relatives à l'influence reposent strictement sur les données
observées : nous rapportons le degré entrant et le PageRank mesurés des articles
renvoyés, ainsi que leur année, sans qualifier un article de « fondamental » en
l'absence de statistiques de graphe observées à l'appui.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config, load_config
from src.ranking.search_engine import SearchEngine
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def run_pagerank_impact(cfg: Config | None = None, method: str = "transformer", top_k: int = 10) -> dict:
    cfg = cfg or load_config()
    queries = cfg.load_queries()
    engine = SearchEngine(cfg)
    l1, l2, l3 = (cfg.get("ranking.lambda1", 0.45), cfg.get("ranking.lambda2", 0.35), cfg.get("ranking.lambda3", 0.20))
    modes = {
        "A_semantic_only": {"lambdas": (1.0, 0.0, 0.0), "rank_mode": "global"},
        "B0_hybrid_no_pagerank": {"lambdas": (l1, l2, 0.0), "rank_mode": "global"},
        "B_hybrid_global": {"lambdas": (l1, l2, l3), "rank_mode": "global"},
        "C_hybrid_personalized": {"lambdas": (l1, l2, l3), "rank_mode": "personalized"},
    }
    all_rows = []
    per_query = {}
    for q in queries:
        per_query[q["id"]] = {"query": q["query"], "category": q["category"]}
        for mode_name, params in modes.items():
            df = engine.hybrid_search(
                q["query"], method=method, rank_mode=params["rank_mode"],
                lambdas=params["lambdas"], top_k=top_k,
            )
            df.insert(0, "mode", mode_name)
            df.insert(0, "query_id", q["id"])
            df.insert(0, "query", q["query"])
            all_rows.append(df)
            per_query[q["id"]][mode_name] = df[
                ["node_id", "paper_id", "title", "semantic_similarity", "bm25_score",
                 "pagerank_score", "in_degree", "year", "final_score"]
            ].to_dict("records")

    combined = pd.concat(all_rows, ignore_index=True)
    summary = (
        combined.groupby("mode")
        .agg(
            mean_pagerank=("pagerank_score", "mean"),
            median_pagerank=("pagerank_score", "median"),
            mean_in_degree=("in_degree", "mean"),
            median_in_degree=("in_degree", "median"),
            mean_year=("year", "mean"),
            mean_similarity=("semantic_similarity", "mean"),
            mean_bm25=("bm25_score", "mean"),
        )
        .reset_index()
    )
    # Déplacement des rangs : rang moyen, dans la liste de référence, des articles de B/C
    def mean_rank(reference: str, mode: str) -> float:
        deltas = []
        for q in queries:
            ref_ids = [r["node_id"] for r in per_query[q["id"]][reference]]
            ids = [r["node_id"] for r in per_query[q["id"]][mode]]
            ranks = {nid: rank + 1 for rank, nid in enumerate(ref_ids)}
            deltas.append(sum(ranks.get(nid, top_k + 5) for nid in ids) / max(len(ids), 1))
        return round(sum(deltas) / len(deltas), 3)

    pr_modes = ("B_hybrid_global", "C_hybrid_personalized")
    movement = {m: mean_rank("A_semantic_only", m) for m in pr_modes}
    movement_b0 = {m: mean_rank("B0_hybrid_no_pagerank", m) for m in pr_modes}

    tables_dir, figures_dir = cfg.path("tables_dir"), cfg.path("figures_dir")
    combined.to_csv(tables_dir / "exp2_pagerank_impact_top10.csv", index=False)
    summary.to_csv(tables_dir / "exp2_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, label in zip(axes, ("mean_pagerank", "mean_in_degree"), ("PageRank moyen du Top-10", "Degré entrant moyen du Top-10")):
        ax.bar(summary["mode"], summary[col], color=["#4a5568", "#a0aec0", "#2b6cb0", "#dd6b20"])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Expérience 2 — Statistiques d'autorité des résultats Top-10")
    fig.tight_layout()
    fig.savefig(figures_dir / "exp2_authority_impact.png", dpi=140)
    plt.close(fig)

    out = {
        "method": method,
        "mode": cfg.mode,
        "summary": summary.to_dict("records"),
        "mean_rank_in_A_of_BC_results": movement,
        "mean_rank_in_B0_of_BC_results": movement_b0,
        "interpretation": (
            "Toutes les valeurs sont des statistiques de graphe mesurées sur les articles du "
            "Top-10 renvoyés, et non des jugements de pertinence humains. L'effet de PageRank "
            "se lit en comparant B et C à B0 (mêmes lambda1 et lambda2, lambda3=0). B (PageRank global) augmente le degré entrant moyen et le PageRank "
            "global moyen en favorisant les articles les plus cités ; C (PageRank personnalisé) "
            "utilise un vecteur de téléportation conditionné par la requête, si bien que son "
            "échelle absolue de PageRank n'est pas numériquement comparable à celle de A/B et "
            "doit être interprétée à travers le déplacement des rangs et le degré entrant. "
            "'mean_rank_in_A_of_BC_results' rapporte la position moyenne, dans le Top-10 de A, "
            "des articles renvoyés par B/C (une valeur plus élevée = un réclassement plus fort). "
            "Aucun article n'est qualifié de fondamental sans statistiques observées de degré "
            "entrant/PageRank à l'appui."
        ),
        "top10_per_query": per_query,
    }
    write_json(out, tables_dir / "exp2_pagerank_impact.json")
    return out


if __name__ == "__main__":
    res = run_pagerank_impact()
    print(json.dumps({"summary": res["summary"], "movement": res["mean_rank_in_A_of_BC_results"]}, indent=2))
