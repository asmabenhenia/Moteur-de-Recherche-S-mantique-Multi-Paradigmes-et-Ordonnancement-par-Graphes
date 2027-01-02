"""Accès mis en cache au moteur et utilitaires d'affichage partagés."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, load_config
from src.ranking.search_engine import SearchEngine

# Chemins des résultats réellement produits par le run `full` sur Kaggle (169 343 documents).
# Les dossiers `results/tables` et `results/figures` contiennent les anciens résultats `dev` (20 000 documents).
FULL_TABLES_DIR = "results/full/out/results/tables"
FULL_FIGURES_DIR = "results/full/out/results/figures"
FULL_PROCESSED_DIR = "results/full/out/processed"


def local_artifact_mode() -> str:
    """Mode réel des artefacts locaux présents dans ``data/`` (lu depuis dataset_report.json).

    configs/config.yaml utilise les mêmes ``paths`` pour ``dev`` et ``full`` : se fier à
    ``cfg.mode`` ou à ``SEARCH_MODE`` afficherait par exemple « full » sur des fichiers ``dev``.
    """
    path = PROJECT_ROOT / "data" / "processed" / "dataset_report.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        mode = report.get("mode")
        if mode in {"dev", "full"}:
            return str(mode)
    return "dev"


@st.cache_resource(show_spinner="Chargement des artefacts locaux du moteur de recherche...")
def get_cached_engine() -> SearchEngine:
    cfg = load_config(mode=local_artifact_mode())
    return SearchEngine(cfg)


def fr_int(value: Any) -> str:
    """Formater un entier avec des espaces comme séparateurs de milliers."""
    return f"{int(value):,}".replace(",", " ")


def local_corpus_label() -> str:
    """Libellé explicite décrivant le corpus local utilisé par les calculs interactifs."""
    report = read_results_json("data/processed/dataset_report.json") or {}
    mode = report.get("mode", local_artifact_mode())
    n_docs = report.get("num_documents")
    n_edges = report.get("selected_edge_count")
    if n_docs is not None and n_edges is not None:
        return (
            f"Données `{mode}` locales : **{fr_int(n_docs)} documents** et "
            f"**{fr_int(n_edges)} arêtes de citation locales** (artefacts de `data/`, `models/`, `indexes/`)"
        )
    return f"Données `{mode}` locales (artefacts locaux de `data/`, `models/`, `indexes/`)"


def show_full_banner() -> None:
    """Bandeau rappelant que les tableaux/figures affichés proviennent du run `full` versionné."""
    st.info(
        "**Résultats du run `full` (exécuté sur Kaggle)** : 169 343 documents appariés, "
        "1 166 243 arêtes de citation officielles, lus en lecture seule depuis `results/full/`."
    )


def show_local_dev_banner() -> None:
    """Bandeau rappelant que les calculs interactifs utilisent les artefacts locaux `dev`."""
    st.info(
        f"**{local_corpus_label()}**, index FAISS `Flat` (recherche exacte). "
        "Les modèles, index FAISS et vecteurs PageRank du run `full` ne sont pas versionnés localement : "
        "les calculs interactifs de cette page s'exécutent donc sur ce corpus local `dev`."
    )


@st.cache_data(show_spinner=False)
def read_results_json(relative_path: str) -> dict[str, Any] | None:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def read_results_csv(relative_path: str) -> pd.DataFrame | None:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        return None
    return pd.read_csv(path)


def require_artifact(condition: bool, label: str, command: str) -> None:
    if not condition:
        st.markdown(
            f'<div class="notice"><strong>{label} n\'est pas encore disponible.</strong> '
            f"Exécutez <code>{command}</code> afin de produire des résultats réels. "
            "Aucune valeur fictive n'est affichée.</div>",
            unsafe_allow_html=True,
        )


def header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="main-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-title">{subtitle}</div>', unsafe_allow_html=True)


def metric_row(items: list[tuple[str, Any]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def format_keywords(value: Any) -> str:
    """Formate proprement une liste de mots-clés (list, tuple ou ndarray issu de Parquet)."""
    if value is None or (isinstance(value, (float, np.floating)) and pd.isna(value)):
        return "—"
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value if str(v).strip()]
        return ", ".join(items) if items else "—"
    text = str(value).strip()
    return text if text else "—"
