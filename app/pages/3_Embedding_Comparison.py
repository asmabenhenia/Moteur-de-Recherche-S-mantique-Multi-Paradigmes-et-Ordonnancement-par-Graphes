"""Comparaison des plongements — résultats réels de l'expérience 1."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import header, read_results_csv, require_artifact
from app.components.styles import apply_styles

st.set_page_config(page_title="Comparaison des plongements", page_icon="🧬", layout="wide")
apply_styles()
header("Comparaison des plongements", "LSA contre FastText contre Sentence Transformers (expérience 1)")

table = read_results_csv("results/tables/exp1_embedding_comparison.csv")
require_artifact(table is not None, "Résultats du benchmark des plongements", "python scripts/run_experiments.py --experiments 1")
if table is None:
    st.stop()

st.dataframe(table, use_container_width=True, hide_index=True)
overlap = read_results_csv("results/tables/exp1_top10_overlap.csv")
if overlap is not None:
    st.markdown("#### Chevauchement des résultats Top-10 (Jaccard sur 10 requêtes de test)")
    st.dataframe(overlap, use_container_width=True, hide_index=True)

st.markdown("#### Graphiques produits par le benchmark")
for path, caption in [
    ("results/figures/exp1_training_time.png", "Temps de construction (entraînement + encodage)"),
    ("results/figures/exp1_query_latency.png", "Latence moyenne d'inférence par requête"),
    ("results/figures/exp1_index_size.png", "Taille de l'index FAISS enregistré"),
]:
    require_artifact((ROOT / path).is_file(), caption, "python scripts/run_experiments.py --experiments 1")
    if (ROOT / path).is_file():
        st.image(str(ROOT / path), caption=caption, use_container_width=True)
