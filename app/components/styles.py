"""Styles académiques homogènes pour l'interface Streamlit."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
.main-title {font-size: 2.1rem; font-weight: 700; color: #1a365d; margin-bottom: .3rem;}
.sub-title {font-size: 1.05rem; color: #4a5568; margin-bottom: 1.2rem;}
.metric-card {background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: .8rem 1rem;}
.section-head {font-size: 1.25rem; font-weight: 650; color: #2b6cb0; margin-top: 1.3rem;}
.result-title {font-size: 1.05rem; font-weight: 650; color: #1a365d;}
.result-meta {font-size: .82rem; color: #718096;}
.pill {display: inline-block; background: #ebf8ff; color: #2b6cb0; border-radius: 999px;
       padding: .15rem .6rem; margin-right: .35rem; font-size: .78rem;}
.notice {background: #fffaf0; border-left: 4px solid #dd6b20; padding: .7rem 1rem; border-radius: 6px;}
</style>
"""


def apply_styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
