"""Accès mis en cache au moteur et utilitaires d'affichage partagés."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, load_config
from src.ranking.search_engine import SearchEngine


@st.cache_resource(show_spinner="Chargement des artefacts du moteur de recherche...")
def get_cached_engine(mode: str | None = None) -> SearchEngine:
    cfg = load_config(mode=mode)
    return SearchEngine(cfg)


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
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) if len(value) else "—"
    return str(value)
