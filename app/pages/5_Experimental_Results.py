"""Résultats expérimentaux — les quatre expériences obligatoires du run `full` (results/full)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.components.common import (
    FULL_FIGURES_DIR,
    FULL_TABLES_DIR,
    header,
    read_results_csv,
    read_results_json,
    require_artifact,
    show_full_banner,
)
from app.components.styles import apply_styles

st.set_page_config(page_title="Résultats expérimentaux", page_icon="📊", layout="wide")
apply_styles()
header(
    "Résultats expérimentaux",
    "Les quatre expériences obligatoires sur le corpus complet — résultats `full` exécutés sur Kaggle",
)
show_full_banner()

st.caption(
    "Toutes les tables CSV, résumés JSON et figures ci-dessous sont lus dans `results/full/out/results/` "
    "(et non dans `results/tables` qui contient les anciens résultats `dev` locaux sur 20 000 documents)."
)


def _full_table(name: str) -> str:
    return f"{FULL_TABLES_DIR}/{name}"


def _full_fig(name: str) -> str:
    return f"{FULL_FIGURES_DIR}/{name}"


# Expérience 1
st.markdown('<div class="section-head">Expérience 1 — Comparaison des plongements</div>', unsafe_allow_html=True)
exp1_table = read_results_csv(_full_table("exp1_embedding_comparison.csv"))
require_artifact(exp1_table is not None, "Tableau de comparaison des plongements (`full`)", "python scripts/run_experiments.py --mode full --experiments 1")
if exp1_table is not None:
    st.markdown("**Entraînement / encodage / index `HNSW32` / latence (169 343 documents)**")
    st.dataframe(exp1_table, use_container_width=True, hide_index=True)
exp1_overlap = read_results_csv(_full_table("exp1_top10_overlap.csv"))
if exp1_overlap is not None:
    st.markdown("**Chevauchement Top-10 entre familles de plongements**")
    st.dataframe(exp1_overlap, use_container_width=True, hide_index=True)
for name in ["exp1_training_time.png", "exp1_query_latency.png", "exp1_index_size.png"]:
    p = ROOT / _full_fig(name)
    if p.is_file():
        st.image(str(p), use_container_width=True)

# Expérience 2
st.markdown('<div class="section-head">Expérience 2 — Impact de PageRank</div>', unsafe_allow_html=True)
exp2_summary = read_results_csv(_full_table("exp2_summary.csv"))
require_artifact(exp2_summary is not None, "Résumé de l'impact de PageRank (`full`)", "python scripts/run_experiments.py --mode full --experiments 2")
if exp2_summary is not None:
    st.markdown("**Statistiques d'autorité des résultats Top-10 (`A_semantic_only`, `B0_hybrid_no_pagerank`, `B_hybrid_global`, `C_hybrid_personalized`)**")
    st.dataframe(exp2_summary, use_container_width=True, hide_index=True)
exp2_json = read_results_json(_full_table("exp2_pagerank_impact.json"))
if exp2_json is not None:
    rank_in_a = exp2_json.get("mean_rank_in_A_of_BC_results")
    per_query = exp2_json.get("top10_per_query", {})
    first_q = next(iter(per_query.values()), {}) if isinstance(per_query, dict) else {}
    k_size = len(first_q.get("A_semantic_only", [])) or 10
    if rank_in_a is not None:
        st.markdown(
            f"Rang moyen, dans le classement purement sémantique A, des articles retenus dans le Top-{k_size} "
            f"de B et C (`mean_rank_in_A_of_BC_results`) : **B (PageRank global)** = {rank_in_a.get('B_hybrid_global', 0):.2f}, "
            f"**C (PageRank personnalisé)** = {rank_in_a.get('C_hybrid_personalized', 0):.2f}. "
            "Plus cette valeur est proche de 1, plus B/C conservent les meilleurs rangs sémantiques de A ; "
            "plus elle est grande, plus l'autorité de graphe réordonne profondément la liste."
        )
    if exp2_json.get("interpretation"):
        st.info(str(exp2_json["interpretation"]))
exp2_top10 = read_results_csv(_full_table("exp2_pagerank_impact_top10.csv"))
if exp2_top10 is not None:
    st.markdown("**Articles du Top-10 par requête et par mode (100 premières lignes affichées)**")
    st.dataframe(exp2_top10.head(100), use_container_width=True, hide_index=True)
if (ROOT / _full_fig("exp2_authority_impact.png")).is_file():
    st.image(str(ROOT / _full_fig("exp2_authority_impact.png")), use_container_width=True)

# Expérience 3
st.markdown('<div class="section-head">Expérience 3 — TextRank contre TF-IDF</div>', unsafe_allow_html=True)
exp3_df = read_results_csv(_full_table("exp3_textrank_vs_tfidf.csv"))
require_artifact(exp3_df is not None, "Tableau TextRank vs TF-IDF (`full`)", "python scripts/run_experiments.py --mode full --experiments 3")
if exp3_df is not None:
    st.markdown("**Comparaison qualitative des mots-clés sur les 20 documents tirés au sort (`full`)**")
    st.caption(
        "Dans le CSV, une chaîne `textrank_pmi_phrases` vide (`\"\"`) est relue comme `NaN` par `pandas.read_csv` "
        "et affichée ici comme « — » ; le résumé JSON ci-dessous est calculé avant sérialisation CSV."
    )
    display_df = exp3_df.copy()
    for col in display_df.columns:
        if display_df[col].dtype == object:
            display_df[col] = display_df[col].fillna("—")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
exp3_json = read_results_json(_full_table("exp3_textrank_evaluation.json"))
if exp3_json is not None and isinstance(exp3_json.get("summary"), dict):
    summary = exp3_json["summary"]
    st.markdown("**Résumé quantitatif sur les 20 documents**")
    st.dataframe(
        pd.DataFrame([{"Métrique": k, "Valeur": v} for k, v in summary.items()]),
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "**Pourquoi `documents_with_pmi_phrases = 0` n'est pas un bug de code :**\n"
        "- La colonne `textrank_pmi_phrases` ne liste que les expressions du document appartenant aux "
        "**300 bigrammes + 300 trigrammes globaux de plus fort PMI brut** (seuils `count >= 5` et `count >= 3`), "
        "sélectionnés par `nlargest(300, 'pmi')` sur l'ensemble des 169 343 documents. Ce test est une simple "
        "appartenance de chaîne dans deux ensembles fixes.\n"
        "- Un classement par PMI brut sans pondération de fréquence favorise mécaniquement des n-grammes au "
        "**comptage minimal autorisé** : en `dev`, les bigrammes du top-300 ont un comptage médian de **6** "
        "et les trigrammes une médiane de **3** ; le top-300 bigrammes ∪ top-300 trigrammes ne touche que "
        "**9,64 %** des documents (1 929 / 20 000). Un tirage de 20 documents a donc déjà **13,1 %** de chances "
        "de n'en toucher aucun dans `dev` !\n"
        "- En `full` (×8,47 documents), des milliers de n-grammes supplémentaires franchissent les seuils "
        "absolus `count >= 5` et `count >= 3` tandis que le budget reste fixé à 300 + 300 places : la liste "
        "est encore plus concentrée sur des micro-collocations ultra-spécifiques propres à quelques articles "
        "sur 169 343. Observer **0/20** est compatible (borne de Clopper–Pearson à 95 %) avec tout taux réel "
        "inférieur à **13,9 %**.\n"
        "- Le TextRank lui-même fonctionne bien : `mean_textrank_multiword = 2,4` expressions multi-mots par "
        "document grâce à la fusion de composés fréquents (`merge_compound_terms`, seuil `count >= 2`), "
        "qui est un mécanisme distinct du filtre PMI global. Seuls les tokens des 169 343 documents et les "
        "tables PMI de `full` (non versionnés sur ce PC) permettraient de mesurer le taux exact sans relancer le `full`."
    )
if (ROOT / _full_fig("exp3_multiword_comparison.png")).is_file():
    st.image(str(ROOT / _full_fig("exp3_multiword_comparison.png")), use_container_width=True)

# Expérience 4
st.markdown('<div class="section-head">Expérience 4 — Convergence de PageRank</div>', unsafe_allow_html=True)
exp4_summary = read_results_csv(_full_table("exp4_convergence_summary.csv"))
require_artifact(exp4_summary is not None, "Tableau de convergence PageRank (`full`)", "python scripts/run_experiments.py --mode full --experiments 4")
if exp4_summary is not None:
    st.markdown("**Itérations et temps CPU par valeur de α (`tol = 1e-6`, 1 166 243 arêtes)**")
    st.dataframe(exp4_summary, use_container_width=True, hide_index=True)
exp4_hist = read_results_csv(_full_table("exp4_l1_history.csv"))
if exp4_hist is not None:
    with st.expander(f"Historique complet de l'erreur L1 ({len(exp4_hist)} lignes)"):
        st.dataframe(exp4_hist, use_container_width=True, hide_index=True)
if (ROOT / _full_fig("exp4_convergence_curves.png")).is_file():
    st.image(str(ROOT / _full_fig("exp4_convergence_curves.png")), use_container_width=True)
