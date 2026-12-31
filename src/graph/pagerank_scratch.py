"""PageRank global et personnalisé implémenté de zéro par itérations de puissance creuses.

Formulation mathématique
------------------------
Soit ``adj`` la matrice d'adjacence par ligne avec ``adj[i, j] = 1`` si l'article ``i``
cite l'article ``j``. Définissons la matrice de transition stochastique par ligne
``P[i, j] = adj[i, j] / out_degree(i)`` (les lignes pendantes étant remplacées par le
vecteur de téléportation ``v``). La mise à jour du rang s'écrit :

    r(t+1) = alpha * P^T * r(t) + (1 - alpha) * v

ce qui correspond exactement à la formule du cahier des charges. De manière équivalente,
avec ``Q = D_out^{-1} adj`` (de sorte que ``P = Q`` et ``P^T = Q^T``) :

    r(t+1) = alpha * (Q^T r(t) + s(t) * v) + (1 - alpha) * v

où ``s(t) = sum_{i dangling} r_i(t)`` est la masse des nœuds pendants.
La téléportation garantit la convergence pour tout ``0 < alpha < 1``, y compris
en présence de pièges araignées (composantes fortement connexes fermées sans arête sortante).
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
    """Calcule PageRank uniquement à l'aide de produits matrice-vecteur creux.

    Paramètres
    ----------
    adj :
        Matrice d'adjacence creuse carrée, ``adj[i, j] = 1`` si ``i`` pointe vers ``j``.
    alpha :
        Facteur d'amortissement dans ``(0, 1)``.
    tol :
        Seuil de convergence sur ``||r(t+1) - r(t)||_1``.
    max_iter :
        Nombre maximal d'itérations de puissance.
    personalization :
        Soit un vecteur de probabilité de longueur ``n``, soit une séquence
        d'identifiants de nœuds germes (personnalisation uniforme sur ces germes).
        ``None`` -> uniforme.
    """
    import time

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit appartenir à (0, 1)")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol doit être positif et max_iter >= 1")
    n = adj.shape[0]
    if adj.shape[0] != adj.shape[1]:
        raise ValueError("adj doit être une matrice carrée")

    # Vecteur de téléportation / personnalisation v, strictement positif et de somme 1.
    if personalization is None:
        v = np.full(n, 1.0 / n, dtype=np.float64)
    elif isinstance(personalization, np.ndarray) and personalization.ndim == 1 and len(personalization) == n:
        v = np.asarray(personalization, dtype=np.float64).copy()
        if v.min() < 0 or v.sum() <= 0:
            raise ValueError("Le vecteur de personnalisation doit être non négatif avec une somme positive")
        v /= v.sum()
    else:
        seeds = np.asarray(list(personalization), dtype=np.int64)
        if len(seeds) == 0:
            raise ValueError("Les germes de personnalisation ne doivent pas être vides")
        if np.any((seeds < 0) | (seeds >= n)):
            raise ValueError("Identifiant de nœud germe de personnalisation hors limites")
        v = np.zeros(n, dtype=np.float64)
        v[seeds] = 1.0 / len(seeds)

    out_degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    dangling = out_degree == 0
    inv_out = np.zeros(n, dtype=np.float64)
    inv_out[~dangling] = 1.0 / out_degree[~dangling]
    # Q = D_out^{-1} @ adj (stochastique par ligne sur les lignes non pendantes)
    q = (sparse.diags(inv_out, format="csr") @ adj).tocsr()
    q_t = q.T.tocsr()

    r = v.copy()  # initialisation uniforme
    history: list[float] = []
    start = time.perf_counter()
    converged = False
    final_err = float("inf")
    for iteration in range(1, max_iter + 1):
        dangling_mass = float(r[dangling].sum()) if dangling.any() else 0.0
        next_r = alpha * (q_t @ r + dangling_mass * v) + (1.0 - alpha) * v
        err = float(np.abs(next_r - r).sum())  # erreur L1
        r = next_r
        # Protection contre la dérive en virgule flottante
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
        "PageRank(alpha=%.2f, tol=%.1e) : itérations=%d, convergence=%s, L1=%.3e, temps=%.2fs, pendants=%d",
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
    """Exécute le PageRank global avec les valeurs par défaut de ``configs/config.yaml``."""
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
