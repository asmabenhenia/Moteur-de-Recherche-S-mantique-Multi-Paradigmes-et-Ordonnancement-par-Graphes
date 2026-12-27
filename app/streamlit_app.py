"""Page d'accueil — Moteur de recherche sémantique « Semantic Scholar Search Engine »."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import header, metric_row, read_results_json
from app.components.styles import apply_styles
from src.config import load_config

st.set_page_config(page_title="Semantic Scholar Search Engine", page_icon="📚", layout="wide")
apply_styles()

cfg = load_config()
header(
    "Semantic Scholar Search Engine",
    "Moteur de recherche sémantique multi-paradigmes et ordonnancement par graphes · OGBN-Arxiv",
)

st.markdown(
    """
    ### Objectifs académiques
    Ce projet combine trois paradigmes de recherche d'information sur le **graphe de citations officiel OGBN-Arxiv**
    et son corpus de titres/résumés :

    1. **Text Mining** — prétraitement, collocations PMI, TF-IDF, BM25 et mots-clés TextRank.
    2. **Plongements multi-paradigmes** — LSA (SVD tronquée), FastText Gensim entraîné sur le corpus
       et Sentence Transformers (`all-MiniLM-L6-v2`), indexés avec FAISS.
    3. **Mining de graphes et classement hybride** — PageRank depuis zéro, PageRank NetworkX indépendant,
       PageRank personnalisé et formule calibrée du professeur :

    `Score(q,d) = λ₁ · Sim_Dense(q,d) + λ₂ · BM25(q,d) + λ₃ · log(PageRank(d))`
    """
)

st.markdown('<div class="section-head">Architecture générale</div>', unsafe_allow_html=True)
st.code(
    """
OGBN-Arxiv brut (arxiv.zip + titleabs.tsv.gz)
        │  correspondance explicite paper_id -> node_id (nodeidx2paperid.csv.gz)
        ▼
Corpus Parquet (documents, edges, processed_documents, collocations)
        ├── Text Mining : TF-IDF · BM25 · mots-clés TextRank
        ├── Plongements : LSA · FastText · Sentence Transformers ──> FAISS
        └── Graphe :      CSR de citations ──> PageRank / PageRank personnalisé
                                      │
                                      ▼
                     Classement hybride calibré ──> Interface Streamlit
                                      │
                                      ▼
                       Quatre expériences obligatoires (results/)
""",
    language="text",
)

report = read_results_json("data/processed/dataset_report.json")
if report is not None:
    st.markdown('<div class="section-head">Statistiques du jeu de données</div>', unsafe_allow_html=True)
    full = report.get("full_corpus", {})
    metric_row(
        [
            ("Nœuds du graphe", f"{report.get('num_graph_nodes', 0):,}"),
            ("Arêtes de citation", f"{report.get('num_citation_edges', 0):,}"),
            ("Identifiants appariés (corpus complet)", f"{full.get('num_matched_paper_ids', 0):,}"),
            ("Documents du mode actif", f"{report.get('num_documents', 0):,}"),
        ]
    )
    with st.expander("Rapport d'intégrité des données (dataset_report.json)"):
        st.json({k: v for k, v in report.items() if k != "dataset_file_sizes"})
else:
    st.warning("dataset_report.json introuvable. Commande : python scripts/run_pipeline.py --stage integrate")

st.markdown('<div class="section-head">Artefacts réellement exécutés</div>', unsafe_allow_html=True)
artifact_rows = []
root = cfg.project_root
for label, rel in [
    ("Documents intégrés", "data/parquet/documents.parquet"),
    ("Documents prétraités", "data/parquet/processed_documents.parquet"),
    ("Index BM25", "models/bm25/bm25_tf.npz"),
    ("Plongements LSA", "models/lsa/lsa_embeddings.npy"),
    ("Plongements FastText", "models/fasttext/fasttext_embeddings.npy"),
    ("Plongements Transformer", "models/transformer/transformer_embeddings.npy"),
    ("PageRank global", "data/processed/global_pagerank.npy"),
    ("Tableau de l'expérience 1", "results/tables/exp1_embedding_comparison.csv"),
    ("Figure de l'expérience 4", "results/figures/exp4_convergence_curves.png"),
]:
    artifact_rows.append(
        {"Artefact": label, "Chemin": rel, "Disponible": "✅" if (root / rel).is_file() else "⏳ non exécuté"}
    )
st.dataframe(artifact_rows, use_container_width=True, hide_index=True)

st.caption(
    f"Mode de configuration actif : **{cfg.mode}**. Modifier avec SEARCH_MODE=full ou --mode full."
)
