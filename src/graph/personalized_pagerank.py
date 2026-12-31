"""PageRank personnalisé spécifique à la requête, orienté vers les germes sémantiques Top-K.

Contrairement au PageRank global, le vecteur de téléportation ``v`` concentre toute la
masse de probabilité sur les documents récupérés par la recherche sémantique
(éventuellement pondérés par leur similarité), produisant des scores d'autorité
conditionnés à la requête de l'utilisateur.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from src.config import Config, load_config
from src.graph.pagerank_scratch import PageRankResult, pagerank_power_iteration
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def build_personalization_vector(
    num_nodes: int,
    seed_node_ids: list[int] | np.ndarray,
    seed_weights: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Crée un vecteur de probabilité uniforme (ou pondéré) sur les nœuds germes."""
    seeds = np.asarray(list(seed_node_ids), dtype=np.int64)
    if len(seeds) == 0:
        raise ValueError("Au moins un nœud germe est requis")
    if np.any((seeds < 0) | (seeds >= num_nodes)):
        raise ValueError("Identifiant de nœud germe hors des limites du graphe")
    v = np.zeros(num_nodes, dtype=np.float64)
    if seed_weights is None:
        v[seeds] = 1.0 / len(seeds)
    else:
        weights = np.asarray(seed_weights, dtype=np.float64)
        if len(weights) != len(seeds) or weights.min() < 0 or weights.sum() <= 0:
            raise ValueError("Poids de germes invalides")
        v[seeds] = weights / weights.sum()
    return v


@dataclass
class PersonalizedPageRankResult:
    result: PageRankResult
    seed_node_ids: np.ndarray
    personalization: np.ndarray
    global_spearman: float | None = None
    top_k_global_overlap: int | None = None


def personalized_pagerank(
    adj: sparse.csr_matrix,
    seed_node_ids: list[int] | np.ndarray,
    seed_weights: list[float] | np.ndarray | None = None,
    alpha: float = 0.85,
    tol: float = 1e-6,
    max_iter: int = 100,
    global_ranks: np.ndarray | None = None,
    top_k: int = 100,
) -> PersonalizedPageRankResult:
    """Exécute un PageRank personnalisé orienté vers ``seed_node_ids``."""
    v = build_personalization_vector(adj.shape[0], seed_node_ids, seed_weights)
    result = pagerank_power_iteration(adj, alpha=alpha, tol=tol, max_iter=max_iter, personalization=v)
    corr, overlap = None, None
    if global_ranks is not None:
        corr = float(spearmanr(result.ranks, global_ranks).statistic)
        overlap = int(
            len(set(np.argsort(result.ranks)[-top_k:]) & set(np.argsort(global_ranks)[-top_k:]))
        )
    logger.info(
        "PageRank personnalisé : germes=%d, alpha=%.2f, itérations=%d, corrélation de Spearman globale=%s",
        len(seed_node_ids), alpha, result.iterations, corr,
    )
    return PersonalizedPageRankResult(
        result=result,
        seed_node_ids=np.asarray(seed_node_ids, dtype=np.int64),
        personalization=v,
        global_spearman=corr,
        top_k_global_overlap=overlap,
    )


def run_query_ppr(cfg: Config, adj: sparse.csr_matrix, semantic_top_node_ids: list[int],
                  similarities: list[float] | None = None, global_ranks: np.ndarray | None = None):
    cfg = cfg or load_config()
    return personalized_pagerank(
        adj,
        seed_node_ids=semantic_top_node_ids[: cfg.get("graph.personalization_top_k", 20)],
        seed_weights=similarities[: cfg.get("graph.personalization_top_k", 20)] if similarities else None,
        alpha=cfg.get("graph.personalization_alpha", 0.85),
        tol=cfg.get("graph.tol", 1e-6),
        max_iter=cfg.get("graph.max_iter", 100),
        global_ranks=global_ranks,
    )
