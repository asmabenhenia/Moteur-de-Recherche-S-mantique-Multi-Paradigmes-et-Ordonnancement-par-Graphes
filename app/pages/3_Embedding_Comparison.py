"""Comparaison des plongements — résultats réels `full` de l'expérience 1 (lus depuis results/full)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import (
    FULL_FIGURES_DIR,
    FULL_TABLES_DIR,
    header,
    read_results_csv,
    require_artifact,
    show_full_banner,
)
from app.components.styles import apply_styles

st.set_page_config(page_title="Comparaison des plongements", page_icon="🧬", layout="wide")
apply_styles()
header("Comparaison des plongements", "LSA contre FastText contre Sentence Transformers — expérience 1 du run `full`")
show_full_banner()

st.caption(
    "Rappel : ces mesures proviennent des 169 343 documents du run `full` (index FAISS `HNSW32`). "
    "Elles ne correspondent pas aux artefacts locaux `dev` utilisés par la recherche interactive."
)

table = read_results_csv(f"{FULL_TABLES_DIR}/exp1_embedding_comparison.csv")
require_artifact(
    table is not None,
    "Résultats `full` du benchmark des plongements",
    "python scripts/run_experiments.py --mode full --experiments 1",
)
if table is None:
    st.stop()

st.dataframe(table, use_container_width=True, hide_index=True)
overlap = read_results_csv(f"{FULL_TABLES_DIR}/exp1_top10_overlap.csv")
if overlap is not None:
    st.markdown("#### Chevauchement des résultats Top-10 (Jaccard moyen sur 10 requêtes de test, run `full`)")
    st.dataframe(overlap, use_container_width=True, hide_index=True)

st.markdown("#### Graphiques produits par le benchmark (`results/full`)")
for name, caption in [
    ("exp1_training_time.png", "Temps de construction (entraînement + encodage) — run `full`"),
    ("exp1_query_latency.png", "Latence moyenne de requête FAISS `HNSW32` — run `full`"),
    ("exp1_index_size.png", "Taille de l'index FAISS enregistré — run `full`"),
]:
    rel = f"{FULL_FIGURES_DIR}/{name}"
    require_artifact((ROOT / rel).is_file(), caption, "python scripts/run_experiments.py --mode full --experiments 1")
    if (ROOT / rel).is_file():
        st.image(str(ROOT / rel), caption=caption, use_container_width=True)
