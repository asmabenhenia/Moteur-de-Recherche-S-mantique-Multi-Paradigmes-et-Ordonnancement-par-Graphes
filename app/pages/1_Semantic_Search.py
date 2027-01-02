"""Recherche d'articles : page principale, présentée simplement."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import format_keywords, get_cached_engine, show_local_dev_banner
from app.components.styles import apply_styles

st.set_page_config(page_title="Recherche d'articles", page_icon="🔎", layout="wide")
apply_styles()

PRESETS = {
    "Équilibré": (0.45, 0.35, 0.20),
    "Par le sens": (0.80, 0.10, 0.10),
    "Mots exacts": (0.15, 0.75, 0.10),
    "Articles influents": (0.35, 0.20, 0.45),
}
METHODS = {"Transformer (comprend le sens)": "transformer", "LSA (statistique)": "lsa", "FastText (vocabulaire du corpus)": "fasttext"}

st.title("🔎 Trouver des articles scientifiques")
st.write("**1.** Écrivez un sujet en anglais. **2.** Choisissez le type de classement. **3.** Cliquez sur Rechercher.")

query = st.text_input("Sujet recherché", value="neural network language representation")
preset = st.radio("Type de classement", list(PRESETS), horizontal=True)
defaults = PRESETS[preset]

with st.expander("Réglages avancés"):
    method_label = st.selectbox("Méthode de compréhension du texte", list(METHODS))
    compare = st.checkbox("Comparer les 3 méthodes côte à côte (plus lent)")
    personalized = st.checkbox("PageRank personnalisé (influence autour de votre sujet)")
    l1 = st.slider("λ₁ : proximité de sens", 0.0, 1.0, defaults[0], 0.05, key=f"l1_{preset}")
    l2 = st.slider("λ₂ : mots identiques (BM25)", 0.0, 1.0, defaults[1], 0.05, key=f"l2_{preset}")
    l3 = st.slider("λ₃ : influence par les citations (PageRank)", 0.0, 1.0, defaults[2], 0.05, key=f"l3_{preset}")
    top_k = st.slider("Nombre de résultats", 3, 30, 10)

show_local_dev_banner()

if not st.button("Rechercher", type="primary"):
    st.stop()
if not query.strip():
    st.warning("Écrivez d'abord un sujet.")
    st.stop()
if l1 + l2 + l3 <= 0:
    st.warning("Au moins un des trois poids doit être supérieur à zéro.")
    st.stop()


def search(method: str):
    return get_cached_engine().hybrid_search(
        query=query,
        method=method,
        rank_mode="personalized" if personalized else "global",
        lambdas=(l1, l2, l3),
        top_k=top_k,
    )


try:
    with st.spinner("Recherche en cours (la première fois est plus longue)..."):
        if compare:
            all_results = {label: search(name) for label, name in METHODS.items()}
        else:
            results = search(METHODS[method_label])
except (FileNotFoundError, RuntimeError, ValueError) as exc:
    st.error(f"La recherche a échoué : {exc}")
    st.stop()

if compare:
    for column, (label, table) in zip(st.columns(3), all_results.items()):
        column.subheader(label)
        for position, title in enumerate(table.get("title", []), start=1):
            column.write(f"**{position}.** {title}")
    st.stop()

if results.empty:
    st.info("Aucun article trouvé. Essayez d'autres mots, en anglais.")
    st.stop()

st.success(f"{len(results)} articles trouvés, du plus pertinent au moins pertinent.")
best = max(float(results["final_score"].abs().max()), 1e-12)

for position, (_, row) in enumerate(results.iterrows(), start=1):
    with st.container(border=True):
        st.subheader(f"{position}. {row.get('title', 'Sans titre')}")
        st.caption(f"Année {row.get('year')} · cité {row.get('in_degree')} fois dans ces données")
        abstract = str(row.get("abstract", ""))
        st.write(abstract[:350] + ("…" if len(abstract) > 350 else ""))
        st.markdown(f"**Mots-clés :** {format_keywords(row.get('textrank_keywords'))}")
        with st.expander("Pourquoi ce résultat ?"):
            a, b, c, d = st.columns(4)
            a.metric("Score final", f"{row['final_score']:.3f}")
            b.metric("Proximité de sens", f"{row['semantic_similarity']:.3f}")
            c.metric("Mots identiques (BM25)", f"{row['bm25_score']:.2f}")
            d.metric("PageRank", f"{row['pagerank_score']:.2e}")
            st.write(abstract)

st.download_button("Télécharger les résultats (CSV)", results.to_csv(index=False).encode("utf-8"), "resultats.csv", "text/csv")
