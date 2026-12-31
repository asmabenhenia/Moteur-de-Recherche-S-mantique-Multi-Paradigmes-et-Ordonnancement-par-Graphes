"""Normalisation / étalonnage des scores pour composantes de classement hétérogènes.

La formule du professeur additionne une similarité cosinus sémantique dans ``[-1, 1]``,
des scores BM25 typiquement dans ``[0, ~30]`` et ``log(PageRank)`` typiquement dans
``[-20, -5]``. Additionner les valeurs brutes ferait dominer BM25 par simple effet
d'échelle. Nous conservons donc la formule originale dans ``raw_formula_score`` et
utilisons des composantes calibrées dans ``[0, 1]`` pour ``final_score`` :

    norm(x) = (x - min(x)) / (max(x) - min(x) + eps)      # min-max
    or  norm(x) = sigmoid((x - mean(x)) / (std(x) + eps)) # sigmoid

L'étalonnage est effectué sur le pool de candidats récupérés et documenté dans
README.md. ``log(0)`` est évité en bornant PageRank par ``log_eps``.
"""

from __future__ import annotations

import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def normalize_scores(values: np.ndarray | list[float], method: str = "minmax", eps: float = 1e-12) -> np.ndarray:
    """Mappe un tableau de scores dans ``[0, 1]`` par min-max ou sigmoïde du z-score."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr.copy()
    if method == "minmax":
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < eps:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)
    if method == "sigmoid":
        mean, std = float(arr.mean()), float(arr.std())
        z = (arr - mean) / (std + eps)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    raise ValueError(f"Méthode de normalisation non prise en charge : {method!r}")


def safe_log_pagerank(pagerank_scores: np.ndarray | list[float], log_eps: float = 1e-300) -> np.ndarray:
    """Calcule ``log(max(PageRank, log_eps))`` sans jamais prendre ``log(0)``."""
    arr = np.asarray(pagerank_scores, dtype=np.float64).ravel()
    if np.any(arr < 0):
        raise ValueError("Les scores PageRank doivent être non négatifs")
    return np.log(np.maximum(arr, float(log_eps)))


def calibrate_components(
    dense_similarities: np.ndarray,
    bm25_scores: np.ndarray,
    pagerank_scores: np.ndarray,
    normalization: str = "minmax",
    log_eps: float = 1e-300,
) -> dict[str, np.ndarray]:
    """Normalise les trois composantes dans des plages comparables ``[0, 1]``."""
    log_pr = safe_log_pagerank(pagerank_scores, log_eps=log_eps)
    return {
        "dense_norm": normalize_scores(dense_similarities, normalization),
        "bm25_norm": normalize_scores(bm25_scores, normalization),
        "log_pr": log_pr,
        "log_pr_norm": normalize_scores(log_pr, normalization),
    }
