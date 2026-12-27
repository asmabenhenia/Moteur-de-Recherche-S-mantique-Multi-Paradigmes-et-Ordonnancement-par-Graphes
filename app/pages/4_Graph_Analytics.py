"""Analytique du graphe — statistiques PageRank, articles les mieux classés et PageRank personnalisé."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.components.common import get_cached_engine, header, metric_row, read_results_json, require_artifact
from app.components.styles import apply_styles
from src.config import load_config
from src.utils.file_utils import read_parquet

st.set_page_config(page_title="Analytique du graphe", page_icon="🕸️", layout="wide")
apply_styles()
cfg = load_config()
header("Analytique du graphe", "Graphe de citations OGBN-Arxiv, PageRank global et PageRank personnalisé")

stats = read_results_json("data/processed/graph_stats.json")
pr_report = read_results_json("data/processed/global_pagerank_report.json")
require_artifact(stats is not None and pr_report is not None, "Artefacts du graphe / PageRank", "python scripts/run_pipeline.py --stage graph")
if stats is None or pr_report is None:
    st.stop()

metric_row(
    [
        ("Nœuds", f"{stats['num_nodes']:,}"),
        ("Arêtes de citation", f"{stats['num_edges']:,}"),
        ("Nœuds pendants", f"{stats['dangling_nodes']:,}"),
        ("Itérations de PageRank", pr_report["iterations"]),
    ]
)
with st.expander("Statistiques du graphe (graph_stats.json)"):
    st.json(stats)
with st.expander("Convergence de PageRank (global_pagerank_report.json)"):
    st.json(pr_report)

comp = read_results_json("data/processed/pagerank_comparison.json")
if comp:
    st.markdown("#### Comparaison entre PageRank depuis zéro et NetworkX")
    st.json(comp)

ranks_path = cfg.path("processed_dir") / "global_pagerank.npy"
if ranks_path.is_file():
    ranks = np.load(ranks_path)
    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet", columns=["node_id", "paper_id", "title", "year"])
    top_idx = np.argsort(ranks)[-20:][::-1]
    top = docs[docs["node_id"].isin(top_idx)].copy()
    top["pagerank_score"] = top["node_id"].map(lambda n: float(ranks[int(n)]))
    st.markdown("#### Articles au PageRank global le plus élevé dans le corpus actif")
    st.dataframe(top.sort_values("pagerank_score", ascending=False), use_container_width=True, hide_index=True)

st.markdown("#### PageRank personnalisé pour une requête")
query = st.text_input("Requête", value="graph neural networks")
method = st.selectbox("Embedding des graines sémantiques", ["transformer", "lsa", "fasttext"])
if st.button("Calculer le PageRank personnalisé", type="primary"):
    engine = get_cached_engine(cfg.mode)
    try:
        ppr = engine.personalized_ranks(query, method)
        seeds, sims = engine.semantic_candidates(query, method, top_k=cfg.get("graph.personalization_top_k", 20))
        st.caption(
            f"Vecteur de personnalisation orienté vers {len(seeds)} articles du Top-K sémantique "
            f"(alpha = {cfg.get('graph.personalization_alpha', 0.85)})"
        )
        df = pd.DataFrame({"seed_node_id": seeds, "semantic_similarity": sims, "ppr_score": ppr[seeds]})
        st.dataframe(df, use_container_width=True, hide_index=True)
    except (FileNotFoundError, RuntimeError) as exc:
        require_artifact(False, "Artefacts du PageRank personnalisé", "python scripts/run_pipeline.py --stage pipeline")
        st.error(str(exc))
