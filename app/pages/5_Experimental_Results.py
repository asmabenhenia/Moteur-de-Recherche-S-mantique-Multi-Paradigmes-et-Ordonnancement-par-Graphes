"""Résultats expérimentaux — les quatre expériences obligatoires."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import header, read_results_csv, require_artifact
from app.components.styles import apply_styles

st.set_page_config(page_title="Résultats expérimentaux", page_icon="📊", layout="wide")
apply_styles()
header("Résultats expérimentaux", "Quatre expériences obligatoires — toutes les valeurs proviennent d'exécutions réelles")

EXPERIMENTS = [
    {
        "title": "Expérience 1 — Comparaison des plongements",
        "tables": [
            ("results/tables/exp1_embedding_comparison.csv", "Entraînement / encodage / index / latence"),
            ("results/tables/exp1_top10_overlap.csv", "Chevauchement Top-10 entre familles de plongements"),
        ],
        "figures": [
            "results/figures/exp1_training_time.png",
            "results/figures/exp1_query_latency.png",
            "results/figures/exp1_index_size.png",
        ],
        "command": "python scripts/run_experiments.py --experiments 1",
    },
    {
        "title": "Expérience 2 — Impact de PageRank",
        "tables": [
            ("results/tables/exp2_summary.csv", "Statistiques d'autorité des résultats Top-10"),
            ("results/tables/exp2_pagerank_impact_top10.csv", "Articles du Top-10 par requête et par mode"),
        ],
        "figures": ["results/figures/exp2_authority_impact.png"],
        "command": "python scripts/run_experiments.py --experiments 2",
    },
    {
        "title": "Expérience 3 — TextRank contre TF-IDF",
        "tables": [("results/tables/exp3_textrank_vs_tfidf.csv", "Comparaison des mots-clés sur 20 documents")],
        "figures": ["results/figures/exp3_multiword_comparison.png"],
        "command": "python scripts/run_experiments.py --experiments 3",
    },
    {
        "title": "Expérience 4 — Convergence de PageRank",
        "tables": [
            ("results/tables/exp4_convergence_summary.csv", "Itérations et temps CPU par valeur de alpha"),
            ("results/tables/exp4_l1_history.csv", "Erreur L1 à chaque itération"),
        ],
        "figures": ["results/figures/exp4_convergence_curves.png"],
        "command": "python scripts/run_experiments.py --experiments 4",
    },
]

for exp in EXPERIMENTS:
    st.markdown(f'<div class="section-head">{exp["title"]}</div>', unsafe_allow_html=True)
    any_available = False
    for rel, caption in exp["tables"]:
        df = read_results_csv(rel)
        require_artifact(df is not None, caption, exp["command"])
        if df is not None:
            any_available = True
            st.markdown(f"**{caption}**")
            st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    for rel in exp["figures"]:
        available = (ROOT / rel).is_file()
        require_artifact(available, Path(rel).stem, exp["command"])
        if available:
            any_available = True
            st.image(str(ROOT / rel), use_container_width=True)
    if not any_available:
        st.caption("Aucun graphique ni aucune valeur fictive n'est affiché pour une expérience non exécutée.")
