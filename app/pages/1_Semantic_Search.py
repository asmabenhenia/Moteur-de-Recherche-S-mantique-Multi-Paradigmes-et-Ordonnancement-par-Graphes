"""Recherche sémantique — recherche hybride interactive sur les artefacts locaux."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import (
    format_keywords,
    get_cached_engine,
    header,
    require_artifact,
    show_local_dev_banner,
)
from app.components.styles import apply_styles

st.set_page_config(page_title="Recherche sémantique", page_icon="🔎", layout="wide")
apply_styles()
header("Recherche sémantique", "Combiner sémantique dense, appariement lexical BM25 et autorité du graphe")
show_local_dev_banner()

with st.sidebar:
    st.markdown("### Paramètres de recherche")
    query = st.text_input("Sujet scientifique / requête", value="neural network language representation")
    method = st.selectbox("Approche d'embedding", ["transformer", "lsa", "fasttext"], index=0)
    rank_mode = st.radio("Mode PageRank", ["global", "personalized"], horizontal=True)
    lambda1 = st.slider("λ₁  Similarité sémantique dense", 0.0, 1.0, 0.45, 0.05)
    lambda2 = st.slider("λ₂  Score lexical BM25", 0.0, 1.0, 0.35, 0.05)
    lambda3 = st.slider("λ₃  log(PageRank)", 0.0, 1.0, 0.20, 0.05)
    top_k = st.slider("Nombre de résultats (Top-K)", 1, 30, 10)
    run = st.button("Lancer la recherche hybride", type="primary")

if not run:
    st.info("Ajustez les paramètres puis cliquez sur **Lancer la recherche hybride**. Aucun calcul n'est effectué au démarrage.")
    st.stop()

if not query.strip():
    st.warning("Veuillez saisir une requête non vide (mots-clés scientifiques ou phrase).")
    st.stop()

if lambda1 + lambda2 + lambda3 <= 0:
    st.warning("Au moins un des poids λ₁, λ₂ ou λ₃ doit être strictement positif.")
    st.stop()

engine = get_cached_engine()
try:
    results = engine.hybrid_search(
        query=query,
        method=method,
        rank_mode=rank_mode,
        lambdas=(lambda1, lambda2, lambda3),
        top_k=top_k,
    )
except (FileNotFoundError, RuntimeError) as exc:
    require_artifact(False, f"Artefacts de recherche locaux ({method})", "python run.py --mode dev --stage pipeline")
    st.error(str(exc))
    st.stop()
except ValueError as exc:
    st.error(f"Paramètres de recherche invalides : {exc}")
    st.stop()

cfg = engine.cfg
st.caption(
    f"Données `{engine.cfg.mode}` locales · λ = ({lambda1:.2f}, {lambda2:.2f}, {lambda3:.2f}) · "
    f"normalisation = {cfg.get('ranking.normalization')} · "
    f"{len(results)} résultats · méthode = {method} · PageRank = {rank_mode}"
)

if results.empty:
    st.info(
        "Aucun résultat pertinent : la requête ne contient aucun terme reconnu par l'index lexical BM25 "
        "et ne produit aucun vecteur sémantique exploitable. Essayez des termes scientifiques plus précis."
    )
    st.stop()

st.download_button("Télécharger les résultats (CSV)", results.to_csv(index=False).encode("utf-8"), "semantic_search_results.csv", "text/csv")

for rank, row in results.iterrows():
    with st.container(border=True):
        st.markdown(f"**#{rank + 1} — {row.get('title', 'Sans titre')}**")
        st.markdown(
            f'<div class="result-meta">paper_id : {row.get("paper_id")} · node_id : {row.get("node_id")} '
            f'· année : {row.get("year")} · degré entrant : {row.get("in_degree")}</div>',
            unsafe_allow_html=True,
        )
        st.write(str(row.get("abstract", ""))[:700] + ("…" if len(str(row.get("abstract", ""))) > 700 else ""))
        st.markdown(
            f'<span class="pill">Score final : {row["final_score"]:.4f}</span>'
            f'<span class="pill">Similarité sémantique : {row["semantic_similarity"]:.4f}</span>'
            f'<span class="pill">BM25 : {row["bm25_score"]:.3f}</span>'
            f'<span class="pill">PageRank : {row["pagerank_score"]:.3e}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Mots-clés TextRank :** {format_keywords(row.get('textrank_keywords'))}")
