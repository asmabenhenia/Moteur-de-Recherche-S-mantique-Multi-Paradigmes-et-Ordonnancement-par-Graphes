"""TextRank implémenté de zéro : graphe de co-occurrence des mots + extraction de mots-clés par PageRank.

Algorithme (Mihalcea & Tarau, 2004) :
    1. Tokeniser et nettoyer le texte du document.
    2. Construire un graphe de co-occurrence non orienté et pondéré avec une fenêtre
       glissante de taille ``W`` ; le poids d'une arête accumule ``1 / distance``.
    3. Appliquer les itérations de puissance de PageRank au graphe de mots.
    4. Trier les mots selon leur rang stationnaire et renvoyer les ``k`` premiers comme mots-clés.

Une étape de promotion des expressions à fort PMI est proposée séparément pour
l'analyse des expressions multi-mots (expérience 3) ; elle ne remplace jamais le
classement central des mots.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import Config, load_config
from src.graph.pagerank_scratch import pagerank_power_iteration
from src.utils.file_utils import write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class TextRank:
    """Graphe pondéré de co-occurrence des mots + classement des mots-clés par PageRank."""

    def __init__(self, window_size: int = 4, alpha: float = 0.85, tol: float = 1e-6, max_iter: int = 50):
        if window_size < 2:
            raise ValueError("window_size doit être >= 2")
        self.window_size = window_size
        self.alpha = alpha
        self.tol = tol
        self.max_iter = max_iter

    def build_graph(self, tokens: Sequence[str]) -> tuple[list[str], sparse.csr_matrix]:
        """Renvoie le vocabulaire et la matrice d'adjacence symétrique pondérée des co-occurrences."""
        vocab: dict[str, int] = {}
        weights: dict[tuple[int, int], float] = defaultdict(float)
        for i, token in enumerate(tokens):
            u = vocab.setdefault(token, len(vocab))
            for j in range(i + 1, min(len(tokens), i + self.window_size)):
                v = vocab.setdefault(tokens[j], len(vocab))
                distance = j - i
                w = 1.0 / distance
                key = (min(u, v), max(u, v))
                weights[key] += w
        n = len(vocab)
        if n == 0:
            return [], sparse.csr_matrix((0, 0), dtype=np.float64)
        rows = [k[0] for k in weights]
        cols = [k[1] for k in weights]
        vals = list(weights.values())
        upper = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
        adj = (upper + upper.T).tocoo()
        adj = sparse.csr_matrix((adj.data, (adj.row, adj.col)), shape=(n, n), dtype=np.float64)
        return list(vocab.keys()), adj

    def rank(self, tokens: Sequence[str]) -> list[tuple[str, float]]:
        """Renvoie tous les mots triés par score TextRank (ordre décroissant)."""
        vocab, adj = self.build_graph(tokens)
        if not vocab:
            return []
        if len(vocab) == 1:
            return [(vocab[0], 1.0)]
        result = pagerank_power_iteration(
            adj, alpha=self.alpha, tol=self.tol, max_iter=self.max_iter, record_history=False
        )
        order = np.argsort(result.ranks)[::-1]
        return [(vocab[int(i)], float(result.ranks[i])) for i in order]

    def keywords(self, tokens: Sequence[str], top_k: int = 5) -> tuple[list[str], list[float]]:
        ranked = self.rank(tokens)
        top = ranked[:top_k]
        return [w for w, _ in top], [round(s, 6) for _, s in top]


def extract_pmi_phrases(
    tokens: Sequence[str],
    pmi_bigrams: set[str] | None = None,
    pmi_trigrams: set[str] | None = None,
    max_phrases: int = 5,
) -> list[str]:
    """Repère les bigrammes/trigrammes contigus à fort PMI dans un document (pour analyse)."""
    if not pmi_bigrams and not pmi_trigrams:
        return []
    found: list[tuple[str, float]] = []
    seen: set[str] = set()
    for n, table in ((3, pmi_trigrams), (2, pmi_bigrams)):
        if not table:
            continue
        for i in range(len(tokens) - n + 1):
            phrase = " ".join(tokens[i : i + n])
            if phrase in table and phrase not in seen:
                seen.add(phrase)
                found.append(phrase)
    return found[:max_phrases]


def extract_textrank_keywords(
    cfg: Config,
    processed_df: pd.DataFrame | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Calcule les 5 premiers mots-clés TextRank pour chaque document traité."""
    cfg = cfg or load_config()
    if processed_df is None:
        processed_df = pd.read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    ranker = TextRank(window_size=cfg.get("preprocessing.window_size", 4), alpha=cfg.get("graph.alpha", 0.85))

    pmi_bigrams: set[str] | None = None
    pmi_trigrams: set[str] | None = None
    bi_path = cfg.path("parquet_dir") / "bigrams_pmi.parquet"
    tri_path = cfg.path("parquet_dir") / "trigrams_pmi.parquet"
    if bi_path.exists():
        top_bi = pd.read_parquet(bi_path)
        pmi_bigrams = set(top_bi.nlargest(cfg.get("preprocessing.top_collocations", 300), "pmi")["ngram"])
    if tri_path.exists():
        top_tri = pd.read_parquet(tri_path)
        pmi_trigrams = set(top_tri.nlargest(cfg.get("preprocessing.top_collocations", 300), "pmi")["ngram"])

    records = []
    for node_id, tokens in zip(processed_df["node_id"], processed_df["tokens"]):
        toks = list(tokens) if tokens is not None else []
        words, scores = ranker.keywords(toks, top_k=5)
        phrases = extract_pmi_phrases(toks, pmi_bigrams, pmi_trigrams)
        records.append(
            {
                "node_id": int(node_id),
                "textrank_keywords": words,
                "textrank_scores": scores,
                "textrank_pmi_phrases": phrases,
            }
        )
    df = pd.DataFrame(records)
    if save:
        write_parquet(df, cfg.path("parquet_dir") / "textrank_keywords.parquet")
    logger.info("Mots-clés TextRank calculés pour %d documents", len(df))
    return df


if __name__ == "__main__":
    out = extract_textrank_keywords()
    print(out.head())
