"""Global and Personalized PageRank from scratch via sparse power iteration.

Mathematical formulation
------------------------
Let ``adj`` be the row adjacency matrix with ``adj[i, j] = 1`` if paper ``i``
cites paper ``j``. Define the row-stochastic transition matrix
``P[i, j] = adj[i, j] / out_degree(i)`` (dangling rows replaced by the
teleportation vector ``v``). The rank update is

    r(t+1) = alpha * P^T * r(t) + (1 - alpha) * v

which is exactly the specification's formula. Equivalently, with
``Q = D_out^{-1} adj`` (so ``P = Q`` and ``P^T = Q^T``):

    r(t+1) = alpha * (Q^T r(t) + s(t) * v) + (1 - alpha) * v

where ``s(t) = sum_{i dangling} r_i(t)`` is the dangling-node mass.
Teleportation guarantees convergence for any ``0 < alpha < 1``, including
spider traps (closed strongly connected components with no outgoing links).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import sparse

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class PageRankResult:
    ranks: np.ndarray
    iterations: int
    converged: bool
    l1_errors: list[float] = field(default_factory=list)
    elapsed_sec: float = 0.0
    dangling_nodes: int = 0
    alpha: float = 0.85
    final_l1_error: float = 0.0


def pagerank_power_iteration(
    adj: sparse.csr_matrix,
    alpha: float = 0.85,
    tol: float = 1e-6,
    max_iter: int = 100,
    personalization: np.ndarray | Sequence[int] | None = None,
    record_history: bool = True,
) -> PageRankResult:
    """Compute PageRank using sparse matrix-vector products only.

    Parameters
    ----------
    adj:
        Sparse square adjacency, ``adj[i, j] = 1`` if ``i`` links to ``j``.
    alpha:
        Damping factor in ``(0, 1)``.
    tol:
        Convergence threshold on ``||r(t+1) - r(t)||_1``.
    max_iter:
        Maximum power iterations.
    personalization:
        Either a probability vector of length ``n`` or a sequence of seed node
        IDs (uniform personalization over those seeds). ``None`` -> uniform.
    """
    import time

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol must be positive and max_iter >= 1")
    n = adj.shape[0]
    if adj.shape[0] != adj.shape[1]:
        raise ValueError("adj must be a square matrix")

    # Teleportation / personalisation vector v, strictly positive and sum=1.
    if personalization is None:
        v = np.full(n, 1.0 / n, dtype=np.float64)
    elif isinstance(personalization, np.ndarray) and personalization.ndim == 1 and len(personalization) == n:
        v = np.asarray(personalization, dtype=np.float64).copy()
        if v.min() < 0 or v.sum() <= 0:
            raise ValueError("personalization vector must be non-negative with positive sum")
        v /= v.sum()
    else:
        seeds = np.asarray(list(personalization), dtype=np.int64)
        if len(seeds) == 0:
            raise ValueError("personalization seeds must not be empty")
        if np.any((seeds < 0) | (seeds >= n)):
            raise ValueError("personalization seed node out of range")
        v = np.zeros(n, dtype=np.float64)
        v[seeds] = 1.0 / len(seeds)

    out_degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    dangling = out_degree == 0
    inv_out = np.zeros(n, dtype=np.float64)
    inv_out[~dangling] = 1.0 / out_degree[~dangling]
    # Q = D_out^{-1} @ adj (row-stochastic on non-dangling rows)
    q = (sparse.diags(inv_out, format="csr") @ adj).tocsr()
    q_t = q.T.tocsr()

    r = v.copy()  # uniform initialisation
    history: list[float] = []
    start = time.perf_counter()
    converged = False
    final_err = float("inf")
    for iteration in range(1, max_iter + 1):
        dangling_mass = float(r[dangling].sum()) if dangling.any() else 0.0
        next_r = alpha * (q_t @ r + dangling_mass * v) + (1.0 - alpha) * v
        err = float(np.abs(next_r - r).sum())  # L1 error
        r = next_r
        # Guard against floating-point drift
        total = r.sum()
        if total > 0:
            r /= total
        if record_history:
            history.append(err)
        final_err = err
        if err < tol:
            converged = True
            break
    elapsed = time.perf_counter() - start
    logger.info(
        "PageRank(alpha=%.2f, tol=%.1e): iterations=%d, converged=%s, L1=%.3e, time=%.2fs, dangling=%d",
        alpha, tol, iteration, converged, final_err, elapsed, int(dangling.sum()),
    )
    return PageRankResult(
        ranks=r,
        iterations=iteration,
        converged=converged,
        l1_errors=history,
        elapsed_sec=elapsed,
        dangling_nodes=int(dangling.sum()),
        alpha=alpha,
        final_l1_error=final_err,
    )


def global_pagerank(adj: sparse.csr_matrix, cfg=None, alpha: float | None = None,
                    tol: float | None = None, max_iter: int | None = None) -> PageRankResult:
    """Run global PageRank with defaults from ``configs/config.yaml``."""
    if cfg is not None:
        alpha = alpha if alpha is not None else cfg.get("graph.alpha", 0.85)
        tol = tol if tol is not None else cfg.get("graph.tol", 1e-6)
        max_iter = max_iter if max_iter is not None else cfg.get("graph.max_iter", 100)
    return pagerank_power_iteration(
        adj,
        alpha=alpha if alpha is not None else 0.85,
        tol=tol if tol is not None else 1e-6,
        max_iter=max_iter if max_iter is not None else 100,
    )
