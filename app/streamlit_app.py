"""Page d'accueil — Moteur de recherche sémantique « Semantic Scholar Search Engine »."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.common import (
    FULL_FIGURES_DIR,
    FULL_PROCESSED_DIR,
    FULL_TABLES_DIR,
    fr_int,
    header,
    local_artifact_mode,
    metric_row,
    read_results_json,
)
from app.components.styles import apply_styles
from src.config import PROJECT_ROOT

st.set_page_config(page_title="Semantic Scholar Search Engine", page_icon="📚", layout="wide")
apply_styles()

header(
    "Semantic Scholar Search Engine",
    "Moteur de recherche sémantique multi-paradigmes et ordonnancement par graphes · OGBN-Arxiv",
)

st.info(
    "**Deux sources de données clairement distinguées dans cette application :**\n"
    "- **Pages de résultats expérimentaux et analytique du graphe `full`** (pages 3, 4 en partie, et 5) : "
    "résultats réels du run `full` sur Kaggle (**169 343 documents, 1 166 243 arêtes**, index `HNSW32`), "
    "lus en lecture seule dans `results/full/`.\n"
    "- **Calculs interactifs en direct** (recherche page 1, détails page 2, Top-20 local et PageRank "
    "personnalisé page 4) : exécutés localement sur les artefacts **`dev`** présents dans `data/`, `models/` "
    "et `indexes/` (**20 000 documents, index FAISS `Flat`** ; le graphe de citations local suit `dev.subsample_edges`), car le run `full` "
    "versionné ne contient ni modèles d'embedding, ni index FAISS, ni vecteur PageRank `.npy`."
)

st.markdown(
    """
    ### Objectifs académiques
    Ce projet combine trois paradigmes de recherche d'information sur le **graphe de citations officiel OGBN-Arxiv**
    et son corpus de titres/résumés :

    1. **Text Mining** — prétraitement (PySpark en `full`), collocations PMI, TF-IDF, BM25 et mots-clés TextRank.
    2. **Plongements multi-paradigmes** — LSA (SVD tronquée), FastText Gensim entraîné sur le corpus
       et Sentence Transformers (`all-MiniLM-L6-v2`), indexés avec FAISS.
    3. **Mining de graphes et classement hybride** — PageRank depuis zéro, PageRank GraphFrames natif (GraphX),
       PageRank NetworkX indépendant, PageRank personnalisé et formule calibrée du professeur :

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
        └── Graphe :      CSR de citations ──> PageRank (scratch, GraphFrames, NetworkX) / PPR
                                      │
                                      ▼
                     Classement hybride calibré ──> Interface Streamlit
                                      │
                                      ▼
        Quatre expériences obligatoires : results/full/out/results/ (run full) · results/ (dev local)
""",
    language="text",
)

full_report = read_results_json(f"{FULL_PROCESSED_DIR}/dataset_report.json")
if full_report is not None:
    st.markdown('<div class="section-head">Corpus complet OGBN-Arxiv (run `full` versionné)</div>', unsafe_allow_html=True)
    st.caption(f"Source : `{FULL_PROCESSED_DIR}/dataset_report.json` (mode `{full_report.get('mode')}`).")
    metric_row(
        [
            ("Documents appariés (`full`)", fr_int(full_report.get("num_documents", 0))),
            ("Arêtes de citation (`full`)", fr_int(full_report.get("selected_edge_count", 0))),
            ("`paper_id` non appariés exclus", fr_int(full_report.get("unmatched_text_paper_ids", 0))),
            ("Plage d'années (`full`)", " – ".join(str(y) for y in full_report.get("year_range", []))),
        ]
    )
    with st.expander("Rapport d'intégrité du run `full` (dataset_report.json)"):
        st.json({k: v for k, v in full_report.items() if k != "dataset_file_sizes"})

report = read_results_json("data/processed/dataset_report.json")
if report is not None:
    local_mode = report.get("mode", local_artifact_mode())
    st.markdown(
        f'<div class="section-head">Artefacts locaux interactifs — mode `{local_mode}`</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Ces fichiers locaux (`data/`, `models/`, `indexes/`) alimentent la recherche interactive, "
        "les fiches détaillées et le PageRank personnalisé."
    )
    metric_row(
        [
            (f"Documents du corpus local `{local_mode}`", fr_int(report.get("num_documents", 0))),
            ("Arêtes internes au corpus local", fr_int(report.get("selected_edge_count", 0))),
            ("Nœuds du graphe officiel complet", fr_int(report.get("num_graph_nodes", 0))),
            ("Arêtes du graphe officiel complet", fr_int(report.get("num_citation_edges", 0))),
        ]
    )
    with st.expander("Rapport d'intégrité local (data/processed/dataset_report.json)"):
        st.json({k: v for k, v in report.items() if k != "dataset_file_sizes"})
else:
    st.warning("dataset_report.json local introuvable. Commande : python scripts/run_pipeline.py --mode dev --stage integrate")

st.markdown('<div class="section-head">Artefacts utilisés et leur origine</div>', unsafe_allow_html=True)
artifact_rows = []
for label, rel, scope in [
    ("Documents intégrés locaux (interactif)", "data/parquet/documents.parquet", f"local `{local_artifact_mode()}`"),
    ("Documents prétraités locaux (interactif)", "data/parquet/processed_documents.parquet", f"local `{local_artifact_mode()}`"),
    ("Index BM25 local (interactif)", "models/bm25/bm25_tf.npz", f"local `{local_artifact_mode()}`"),
    ("Plongements LSA locaux (interactif)", "models/lsa/lsa_embeddings.npy", f"local `{local_artifact_mode()}`"),
    ("Plongements FastText locaux (interactif)", "models/fasttext/fasttext_embeddings.npy", f"local `{local_artifact_mode()}`"),
    ("Plongements Transformer locaux (interactif)", "models/transformer/transformer_embeddings.npy", f"local `{local_artifact_mode()}`"),
    ("PageRank global local (interactif)", "data/processed/global_pagerank.npy", f"local `{local_artifact_mode()}`"),
    ("Tableau de l'expérience 1", f"{FULL_TABLES_DIR}/exp1_embedding_comparison.csv", "`full` (Kaggle)"),
    ("Figure de l'expérience 4", f"{FULL_FIGURES_DIR}/exp4_convergence_curves.png", "`full` (Kaggle)"),
    ("Comparaison GraphFrames vs scratch", f"{FULL_PROCESSED_DIR}/graphframes_vs_scratch_pagerank.json", "`full` (Kaggle)"),
]:
    artifact_rows.append(
        {
            "Artefact": label,
            "Origine": scope,
            "Chemin": rel,
            "Disponible": "✅" if (PROJECT_ROOT / rel).is_file() else "⏳ absent",
        }
    )
st.dataframe(artifact_rows, use_container_width=True, hide_index=True)

st.caption(
    "Lecture seule pour `results/full/`. Le mode interactif lit toujours le mode réel déclaré dans "
    "`data/processed/dataset_report.json` (et non `SEARCH_MODE`), afin d'afficher l'étiquette exacte "
    "des fichiers réellement chargés."
)
