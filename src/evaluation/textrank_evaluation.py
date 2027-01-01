"""EXPÉRIENCE 3 — Extraction de mots-clés : TextRank vs. TF-IDF sur 20 documents.

Métriques : chevauchement (Jaccard), nombre d'expressions multicomposantes,
longueur moyenne des mots-clés, couverture du titre et tableaux qualitatifs
comparatifs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.preprocessing.spark_functions import tokenize_lemmatize_text
from src.preprocessing.text_cleaning import clean_text
from src.utils.file_utils import read_parquet, write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _normalized_words(text: str, min_len: int, max_len: int) -> set[str]:
    """Normaliser un texte comme le corpus (nettoyage, stopwords, lemmatisation)."""
    return set(tokenize_lemmatize_text(clean_text(text), min_len, max_len))


def title_coverage(keywords: list[str], title: str, min_len: int = 2, max_len: int = 40) -> float:
    """Part des mots-clés dont tous les mots figurent dans le titre.

    Les termes composés et les mots simples suivent la même règle, pour TF-IDF
    comme pour TextRank. L'ordre et l'adjacence des mots ne sont pas vérifiés.
    """
    unique = set(keywords)
    title_words = _normalized_words(title, min_len, max_len)
    covered = 0
    for keyword in unique:
        words = _normalized_words(keyword, min_len, max_len)
        covered += bool(words) and words <= title_words
    return round(covered / max(len(unique), 1), 4)


def run_textrank_evaluation(cfg: Config | None = None, n_docs: int | None = None) -> dict:
    cfg = cfg or load_config()
    n = n_docs or cfg.get("experiments.textrank_document_count", 20)
    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    tfidf = read_parquet(cfg.path("parquet_dir") / "tfidf_keywords.parquet")
    tr = read_parquet(cfg.path("parquet_dir") / "textrank_keywords.parquet")
    df = docs[["node_id", "title", "processed_text"]].merge(tfidf, on="node_id").merge(tr, on="node_id")
    rng = np.random.default_rng(cfg.get("project.random_seed", 42))
    sample = df.iloc[np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False))].reset_index(drop=True)

    records = []
    for row in sample.itertuples(index=False):
        tk = list(row.tfidf_keywords)
        rk = list(row.textrank_keywords)
        s_tk, s_rk = set(tk), set(rk)
        records.append(
            {
                "node_id": int(row.node_id),
                "title": row.title,
                "tfidf_keywords": ", ".join(tk),
                "textrank_keywords": ", ".join(rk),
                "textrank_pmi_phrases": ", ".join(list(row.textrank_pmi_phrases)),
                "jaccard": round(len(s_tk & s_rk) / max(len(s_tk | s_rk), 1), 4),
                "tfidf_multiword": sum(" " in k for k in tk),
                "textrank_multiword": sum(" " in k for k in rk),
                "tfidf_title_coverage": title_coverage(tk, str(row.title)),
                "textrank_title_coverage": title_coverage(rk, str(row.title)),
            }
        )
    table = pd.DataFrame(records)
    summary = {
        "num_documents": len(table),
        "mean_jaccard": round(float(table["jaccard"].mean()), 4),
        "mean_tfidf_multiword": round(float(table["tfidf_multiword"].mean()), 3),
        "mean_textrank_multiword": round(float(table["textrank_multiword"].mean()), 3),
        "mean_tfidf_title_coverage": round(float(table["tfidf_title_coverage"].mean()), 4),
        "mean_textrank_title_coverage": round(float(table["textrank_title_coverage"].mean()), 4),
        "documents_with_pmi_phrases": int((table["textrank_pmi_phrases"] != "").sum()),
    }
    tables_dir, figures_dir = cfg.path("tables_dir"), cfg.path("figures_dir")
    table.to_csv(tables_dir / "exp3_textrank_vs_tfidf.csv", index=False)
    write_json({"summary": summary, "documents": records}, tables_dir / "exp3_textrank_evaluation.json")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["tfidf_multiword"], width=0.4, label="Mots-clés multicomposants TF-IDF", color="#2b6cb0")
    ax.bar(x + 0.2, table["textrank_multiword"], width=0.4, label="Mots-clés multicomposants TextRank", color="#dd6b20")
    ax.set_xlabel("Indice du document (20 articles échantillonnés)")
    ax.set_ylabel("Nombre d'expressions multicomposants parmi les 5 premiers mots-clés")
    ax.set_title("Expérience 3 — Représentation des expressions multicomposants")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "exp3_multiword_comparison.png", dpi=140)
    plt.close(fig)
    return {"summary": summary, "table": records}


if __name__ == "__main__":
    print(json.dumps(run_textrank_evaluation()["summary"], indent=2))
