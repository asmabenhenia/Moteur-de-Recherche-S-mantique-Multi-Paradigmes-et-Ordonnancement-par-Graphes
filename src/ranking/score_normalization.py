"""Score normalisation / calibration for heterogeneous ranking components.

The professor's formula sums semantic cosine similarity in ``[-1, 1]``, BM25
scores typically in ``[0, ~30]``, and ``log(PageRank)`` typically in
``[-20, -5]``. Adding raw values would let BM25 dominate purely by scale.
We therefore preserve the original formula as ``raw_formula_score`` and use
calibrated components in ``[0, 1]`` for ``final_score``:

    norm(x) = (x - min(x)) / (max(x) - min(x) + eps)      # min-max
    or  norm(x) = sigmoid((x - mean(x)) / (std(x) + eps)) # sigmoid

Calibration is performed over the retrieved candidate pool and documented in
README.md. ``log(0)`` is prevented by clipping PageRank at ``log_eps``.
"""

from __future__ import annotations

import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def normalize_scores(values: np.ndarray | list[float], method: str = "minmax", eps: float = 1e-12) -> np.ndarray:
    """Map an array of scores to ``[0, 1]`` using min-max or z-score sigmoid."""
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
    raise ValueError(f"Unsupported normalisation method: {method!r}")


def safe_log_pagerank(pagerank_scores: np.ndarray | list[float], log_eps: float = 1e-300) -> np.ndarray:
    """Compute ``log(max(PageRank, log_eps))`` without ever taking ``log(0)``."""
    arr = np.asarray(pagerank_scores, dtype=np.float64).ravel()
    if np.any(arr < 0):
        raise ValueError("PageRank scores must be non-negative")
    return np.log(np.maximum(arr, float(log_eps)))


def calibrate_components(
    dense_similarities: np.ndarray,
    bm25_scores: np.ndarray,
    pagerank_scores: np.ndarray,
    normalization: str = "minmax",
    log_eps: float = 1e-300,
) -> dict[str, np.ndarray]:
    """Normalise all three components to comparable ``[0, 1]`` ranges."""
    log_pr = safe_log_pagerank(pagerank_scores, log_eps=log_eps)
    return {
        "dense_norm": normalize_scores(dense_similarities, normalization),
        "bm25_norm": normalize_scores(bm25_scores, normalization),
        "log_pr": log_pr,
        "log_pr_norm": normalize_scores(log_pr, normalization),
    }
