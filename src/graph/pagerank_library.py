"""Independent PageRank via NetworkX (scipy-backed) for cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class LibraryPageRankResult:
    ranks: np.ndarray
    elapsed_sec: float
    method: str


def pagerank_networkx(
    src: np.ndarray,
    dst: np.ndarray,
    num_nodes: int,
    alpha: float = 0.85,
    tol: float = 1e-9,
    max_iter: int = 100,
    personalization: np.ndarray | None = None,
) -> LibraryPageRankResult:
    """Compute PageRank with NetworkX's independent SciPy implementation.

    ``pagerank_scipy`` builds its own transition system from the DiGraph and
    solves ``(I - alpha P^T) x = (1-alpha) v`` via sparse linear algebra /
    iteration, making it genuinely independent of our power-iteration code.
    """
    import time

    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(zip(src.tolist(), dst.tolist()))
    pers = None
    if personalization is not None:
        pers = {int(i): float(w) for i, w in enumerate(personalization) if w > 0}
    start = time.perf_counter()
    try:
        scores_dict = nx.pagerank_scipy(
            graph, alpha=alpha, tol=tol, max_iter=max_iter, personalization=pers, weight=None
        )
        method = "networkx.pagerank_scipy"
    except AttributeError:  # older/newer NetworkX legacy API naming
        scores_dict = nx.pagerank(
            graph, alpha=alpha, tol=tol, max_iter=max_iter, personalization=pers, weight=None
        )
        method = "networkx.pagerank"
    elapsed = time.perf_counter() - start
    ranks = np.zeros(num_nodes, dtype=np.float64)
    for node, score in scores_dict.items():
        ranks[node] = score
    logger.info("%s finished in %.2fs (sum=%.6f)", method, elapsed, ranks.sum())
    return LibraryPageRankResult(ranks=ranks, elapsed_sec=elapsed, method=method)


@dataclass
class PageRankComparison:
    library_method: str
    l1_difference: float
    l2_difference: float
    max_absolute_difference: float
    spearman_correlation: float
    top10_overlap: int
    scratch_time_sec: float
    library_time_sec: float
    explanation: str


def compare_pagerank(scratch_ranks: np.ndarray, library_result: LibraryPageRankResult,
                     scratch_time: float, top_k: int = 10) -> PageRankComparison:
    """Compare two independent PageRank implementations quantitatively."""
    diff = np.abs(scratch_ranks - library_result.ranks)
    corr = float(spearmanr(scratch_ranks, library_result.ranks).statistic)
    overlap = len(
        set(np.argsort(scratch_ranks)[-top_k:]) & set(np.argsort(library_result.ranks)[-top_k:])
    )
    return PageRankComparison(
        library_method=library_result.method,
        l1_difference=float(diff.sum()),
        l2_difference=float(np.linalg.norm(diff)),
        max_absolute_difference=float(diff.max()),
        spearman_correlation=corr,
        top10_overlap=int(overlap),
        scratch_time_sec=float(scratch_time),
        library_time_sec=float(library_result.elapsed_sec),
        explanation=(
            "Small differences arise from distinct numerical procedures (sparse power iteration "
            "with L1 stopping criterion vs. library linear/iterative solver with its own tolerance) "
            "and floating-point accumulation order; rank ordering should remain nearly identical."
        ),
    )
