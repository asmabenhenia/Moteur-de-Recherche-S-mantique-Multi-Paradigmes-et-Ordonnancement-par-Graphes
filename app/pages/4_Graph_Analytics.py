"""Analytique du graphe — résultats `full` (scratch, NetworkX, GraphFrames) et calculs interactifs locaux `dev`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.components.common import (
    FULL_PROCESSED_DIR,
    fr_int,
    get_cached_engine,
    header,
    metric_row,
    read_results_json,
    require_artifact,
    show_full_banner,
    show_local_dev_banner,
)
from app.components.styles import apply_styles
from src.utils.file_utils import read_parquet

st.set_page_config(page_title="Analytique du graphe", page_icon="🕸️", layout="wide")
apply_styles()
header("Analytique du graphe", "Graphe de citations OGBN-Arxiv, PageRank global, GraphFrames et PageRank personnalisé")

# ---------------------------------------------------------------------------
# Section 1 : résultats réels du run `full` (lecture seule depuis results/full)
# ---------------------------------------------------------------------------
st.markdown("## Résultats du run `full` (graphe officiel complet)")
show_full_banner()

stats = read_results_json(f"{FULL_PROCESSED_DIR}/graph_stats.json")
pr_report = read_results_json(f"{FULL_PROCESSED_DIR}/global_pagerank_report.json")
require_artifact(
    stats is not None and pr_report is not None,
    "Rapports `full` du graphe / PageRank",
    "python scripts/run_pipeline.py --mode full --stage graph",
)

if stats is not None and pr_report is not None:
    metric_row(
        [
            ("Nœuds (`full`)", fr_int(stats["num_nodes"])),
            ("Arêtes de citation (`full`)", fr_int(stats["num_edges"])),
            ("Nœuds pendants (`full`)", f"{fr_int(stats['dangling_nodes'])} ({stats['dangling_nodes'] / stats['num_nodes']:.2%})"),
            ("Itérations PageRank scratch", pr_report["iterations"]),
        ]
    )
    with st.expander("Statistiques du graphe `full` (graph_stats.json)"):
        st.json(stats)
    with st.expander("Convergence de PageRank from-scratch `full` (global_pagerank_report.json)"):
        st.json(pr_report)

comp = read_results_json(f"{FULL_PROCESSED_DIR}/pagerank_comparison.json")
if comp:
    st.markdown("#### PageRank from-scratch contre NetworkX (`pagerank_comparison.json`, run `full`)")
    st.caption(
        "NetworkX est appelé ici via pagerank_networkx avec sa tolérance par défaut (tol = 1e-9) : "
        "nx.pagerank s'arrête quand l'erreur L1 de l'itération passe sous N × tol."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Implémentation": comp.get("library_method", "networkx.pagerank"),
                    "Écart L1 vs scratch": comp.get("l1_difference"),
                    "Écart L2": comp.get("l2_difference"),
                    "Écart max absolu": comp.get("max_absolute_difference"),
                    "Corrélation de Spearman": comp.get("spearman_correlation"),
                    "Recouvrement Top-10": f"{comp.get('top10_overlap', 0)}/10",
                    "Temps scratch (s)": comp.get("scratch_time_sec"),
                    "Temps bibliothèque (s)": comp.get("library_time_sec"),
                }
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

gf_report = read_results_json(f"{FULL_PROCESSED_DIR}/graphframes_pagerank_report.json")
gf_comp = read_results_json(f"{FULL_PROCESSED_DIR}/graphframes_vs_scratch_pagerank.json")
if gf_report is not None and gf_comp is not None:
    st.markdown("#### PageRank GraphFrames natif (GraphX) contre from-scratch (`full`)")
    dead = gf_comp.get("dead_end_analysis", {})
    nx_cross = gf_comp.get("networkx_crosscheck", {})
    quasi = gf_comp.get("vs_scratch_quasi_exact", {})

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Méthode": f"GraphFrames natif (mode {gf_report.get('mode')}, max_iter = {gf_report.get('max_iter')})",
                    "Itérations": gf_report.get("iterations_executed"),
                    "Temps (s)": round(float(gf_report.get("elapsed_total_graphframes_sec", 0.0)), 3),
                    "Rang min (normalisé)": gf_report.get("min"),
                    "Rang max (normalisé)": gf_report.get("max"),
                    "Somme (normalisée)": gf_report.get("sum_after_normalization"),
                },
                {
                    "Méthode": "From-scratch (configuration, tol = 1e-6)",
                    "Itérations": gf_comp.get("scratch_iterations"),
                    "Temps (s)": round(float(gf_comp.get("scratch_elapsed_sec", 0.0)), 4),
                    "Rang min (normalisé)": gf_comp.get("scratch_min"),
                    "Rang max (normalisé)": gf_comp.get("scratch_max"),
                    "Somme (normalisée)": gf_comp.get("scratch_sum"),
                },
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Accords numériques entre implémentations**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Comparaison": "GraphFrames vs from-scratch (config, tol = 1e-6)",
                    "Écart L1": gf_comp.get("l1_difference"),
                    "Écart L2": gf_comp.get("l2_difference"),
                    "Écart max absolu": gf_comp.get("max_absolute_difference"),
                    "Spearman": gf_comp.get("spearman_correlation"),
                    "Top-10 / Top-100": f"{gf_comp.get('top10_overlap')}/10 · {gf_comp.get('top100_overlap')}/100",
                },
                {
                    "Comparaison": f"GraphFrames vs scratch quasi-exact (tol = {quasi.get('reference_tol')}, {quasi.get('reference_iterations')} itérations)",
                    "Écart L1": quasi.get("l1_difference"),
                    "Écart L2": quasi.get("l2_difference"),
                    "Écart max absolu": quasi.get("max_absolute_difference"),
                    "Spearman": quasi.get("spearman_correlation"),
                    "Top-10 / Top-100": f"{quasi.get('top10_overlap')}/10 · {quasi.get('top100_overlap')}/100",
                },
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        f"- **Statut de convergence GraphX** : `converged_reported_by_graphx = {gf_report.get('converged_reported_by_graphx')}` — "
        "en mode `max_iter`, GraphX exécute exactement `maxIter` pas sans renvoyer de booléen de convergence. "
        f"Le résidu L1 de Google calculé après exécution vaut **{gf_report.get('residual_l1_google_post_run'):.3e}** "
        f"(inférieur à `tol = {gf_report.get('tol')}` : **{gf_report.get('residual_l1_lt_tol')}**).\n"
        f"- **Normalisation GraphX** : somme brute des rangs avant normalisation = **{gf_report.get('raw_ranks_sum_before_normalization'):.1f}** "
        "(GraphX normalise la somme brute à N, pas à 1), puis somme = 1 après division par la somme.\n"
        f"- **Nœuds pendants** : {fr_int(dead.get('dangling_nodes', 0))} ({dead.get('dangling_fraction', 0):.2%} du graphe). "
        f"Masse totale des nœuds pendants après normalisation : GraphFrames = **{dead.get('graphframes_dangling_mass_normalized', 0):.6f}**, "
        f"scratch = **{dead.get('scratch_dangling_mass_normalized', 0):.6f}**. Pendant les itérations GraphX, les nœuds pendants "
        "n'émettent pas leur masse (pas de redistribution `s(t)·v` comme dans le scratch) ; la téléportation est un scalaire constant "
        "`resetProbability = 1 - alpha = 0,15` ajouté à chaque sommet.\n"
        "- **Pourquoi `networkx_crosscheck` affiche L1 ≈ 0,106 alors que l'étape `graph` donne 6,52·10⁻⁴ ?** "
        "Dans `run_graphframes_comparison`, NetworkX est appelé avec `tol = 1e-6` (la tolérance de la configuration) ; "
        "or `nx.pagerank` arrête l'itération dès que la variation L1 par pas descend sous `N × tol` = "
        f"{gf_report.get('num_nodes', 169343) * gf_report.get('tol', 1e-6):.3f}. Il s'arrête donc très tôt, ce qui produit le même "
        f"écart L1 d'environ **{nx_cross.get('scratch_vs_networkx_l1', 0.0):.3f}** aussi bien contre GraphFrames que contre le scratch "
        f"(Spearman = {nx_cross.get('graphframes_vs_networkx_spearman', 0.0):.6f}). Dans l'étape `graph`, NetworkX est appelé avec "
        "`tol = 1e-9` (seuil N × tol ≈ 1,69·10⁻⁴), d'où un écart L1 de 6,52·10⁻⁴."
    )

    with st.expander("Rapport GraphFrames complet (graphframes_pagerank_report.json)"):
        st.json(gf_report)
    with st.expander("Comparaison GraphFrames / scratch / NetworkX (graphframes_vs_scratch_pagerank.json)"):
        st.json(gf_comp)

# ---------------------------------------------------------------------------
# Section 2 : calculs interactifs locaux — explicitement étiquetés données `dev`
# ---------------------------------------------------------------------------
st.divider()
st.markdown("## Données `dev` locales (calculs interactifs sur ce PC)")
show_local_dev_banner()

engine_cfg_path = ROOT / "data" / "processed" / "global_pagerank.npy"
require_artifact(
    engine_cfg_path.is_file(),
    "Vecteur PageRank local",
    "python run.py --mode dev --stage graph",
)
if engine_cfg_path.is_file():
    ranks = np.load(engine_cfg_path)
    local_docs = read_parquet(
        ROOT / "data" / "parquet" / "processed_documents.parquet",
        columns=["node_id", "paper_id", "title", "year"],
    )
    top_idx = np.argsort(ranks)[-20:][::-1]
    top = local_docs[local_docs["node_id"].isin(top_idx)].copy()
    top["pagerank_score"] = top["node_id"].map(lambda n: float(ranks[int(n)]))
    st.markdown("#### Top-20 PageRank sur le corpus local `dev` (20 000 documents, 15 974 arêtes internes)")
    st.caption(
        "Ces classements diffèrent du Top-20 `full` : seules les citations entre les 20 000 documents "
        "locaux `dev` sont comptées dans ce graphe local."
    )
    st.dataframe(
        top.sort_values("pagerank_score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

st.markdown("#### PageRank personnalisé interactif (graines sémantiques du corpus local `dev`)")
query = st.text_input("Requête", value="graph neural networks")
method = st.selectbox("Embedding des graines sémantiques", ["transformer", "lsa", "fasttext"])
if st.button("Calculer le PageRank personnalisé", type="primary"):
    if not query.strip():
        st.warning("Veuillez saisir une requête non vide pour calculer le PageRank personnalisé.")
        st.stop()
    engine = get_cached_engine()
    try:
        ppr = engine.personalized_ranks(query, method)
        seeds, sims = engine.semantic_candidates(
            query, method, top_k=engine.cfg.get("graph.personalization_top_k", 20)
        )
        st.caption(
            f"Données `{engine.cfg.mode}` locales · vecteur de personnalisation orienté vers {len(seeds)} articles "
            f"du Top-{engine.cfg.get('graph.personalization_top_k', 20)} sémantique "
            f"(alpha = {engine.cfg.get('graph.personalization_alpha', 0.85)})"
        )
        df = pd.DataFrame({"seed_node_id": seeds, "semantic_similarity": sims, "ppr_score": ppr[seeds]})
        st.dataframe(df, use_container_width=True, hide_index=True)
    except (FileNotFoundError, RuntimeError) as exc:
        require_artifact(False, "Artefacts locaux du PageRank personnalisé", "python run.py --mode dev --stage pipeline")
        st.error(str(exc))
    except ValueError as exc:
        st.error(f"Paramètres invalides : {exc}")
