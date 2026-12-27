"""Détails d'un document — métadonnées, citations, mots-clés et scores de classement."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.components.common import format_keywords, get_cached_engine, header, metric_row, require_artifact
from app.components.styles import apply_styles
from src.config import load_config
from src.utils.file_utils import read_parquet

st.set_page_config(page_title="Détails du document", page_icon="📄", layout="wide")
apply_styles()
cfg = load_config()
header("Détails du document", "Consulter le résumé, le voisinage de citations et les signaux de classement d'un article")

engine = get_cached_engine(cfg.mode)
docs_path = cfg.path("parquet_dir") / "processed_documents.parquet"
require_artifact(docs_path.is_file(), "Corpus prétraité", "python scripts/run_pipeline.py --stage preprocess")
if not docs_path.is_file():
    st.stop()

docs = read_parquet(docs_path, columns=["node_id", "paper_id", "title", "year", "split"])
choices = docs.head(2000).sort_values("node_id")
selected = st.selectbox(
    "Sélectionner un article (node_id — titre)",
    options=choices["node_id"].tolist(),
    format_func=lambda n: f"{n} — {choices.loc[choices['node_id'] == n, 'title'].iloc[0][:90]}",
)
if st.button("Charger le document", type="primary"):
    try:
        detail = engine.get_document_details(int(selected))
    except (FileNotFoundError, KeyError) as exc:
        st.error(str(exc))
        st.stop()

    st.markdown(f"### {detail['title']}")
    st.markdown(
        f"paper_id : `{detail['paper_id']}` · node_id : `{detail['node_id']}` · "
        f"année : {detail['year']} · étiquette de catégorie arXiv : {detail['label']} · partition : {detail['split']}"
    )
    st.markdown("#### Résumé")
    st.write(detail["abstract"])

    st.markdown("#### Signaux de classement")
    metric_row(
        [
            ("PageRank global", f"{detail['pagerank_score']:.3e}"),
            ("Degré entrant (citations reçues)", detail["in_degree"]),
            ("Degré sortant (citations émises)", detail["out_degree"]),
            ("Nombre de tokens", detail["token_count"]),
        ]
    )
    st.markdown("#### Mots-clés TextRank")
    st.write(", ".join(format_keywords(detail.get("textrank_keywords")).split(", ")) if detail.get("textrank_keywords") is not None else "—")
    if detail.get("textrank_pmi_phrases") is not None and len(detail["textrank_pmi_phrases"]):
        st.markdown(f"**Expressions à fort PMI :** {format_keywords(detail['textrank_pmi_phrases'])}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"#### Articles citant ce travail ({detail['in_degree']:,} au total ; 20 affichés au maximum)")
        st.dataframe(pd.DataFrame(detail["cited_by"], columns=["node_id", "title"]), use_container_width=True, hide_index=True)
    with col2:
        st.markdown(f"#### Articles cités par ce travail ({detail['out_degree']:,} au total ; 20 affichés au maximum)")
        st.dataframe(pd.DataFrame(detail["cites"], columns=["node_id", "title"]), use_container_width=True, hide_index=True)
