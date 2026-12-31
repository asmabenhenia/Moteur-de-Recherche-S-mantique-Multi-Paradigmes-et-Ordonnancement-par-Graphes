"""Scoring hybride implémentant la formule du professeur avec étalonnage documenté.

Formule originale :
    Score(q,d) = lambda1 * Sim_Dense(q,d) + lambda2 * Score_BM25(q,d)
                 + lambda3 * log(PageRank(d))

Scores calculés :
    raw_formula_score = lambda1*Sim + lambda2*BM25 + lambda3*log(PR)   (à l'identique)
    final_score       = lambda1*norm(Sim) + lambda2*norm(BM25)
                        + lambda3*norm(log(PR))                         (calibré)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.ranking.score_normalization import calibrate_components


@dataclass
class HybridWeights:
    lambda1: float = 0.45
    lambda2: float = 0.35
    lambda3: float = 0.20

    def as_dict(self) -> dict[str, float]:
        return {"lambda1": self.lambda1, "lambda2": self.lambda2, "lambda3": self.lambda3}


def compute_hybrid_ranking(
    candidate_df: pd.DataFrame,
    weights: HybridWeights | None = None,
    normalization: str = "minmax",
    log_eps: float = 1.0e-300,
) -> pd.DataFrame:
    """Ajoute les scores hybrides calibré et brut, puis trie par ``final_score`` décroissant.

    ``candidate_df`` doit contenir les colonnes ``semantic_similarity``, ``bm25_score``
    et ``pagerank_score``.
    """
    weights = weights or HybridWeights()
    if any(w < 0 for w in (weights.lambda1, weights.lambda2, weights.lambda3)):
        raise ValueError("Les poids lambda doivent être non négatifs")
    if weights.lambda1 + weights.lambda2 + weights.lambda3 <= 0:
        raise ValueError("Au moins un poids lambda doit être positif")

    dense = candidate_df["semantic_similarity"].to_numpy(dtype=np.float64)
    bm25 = candidate_df["bm25_score"].to_numpy(dtype=np.float64)
    pr = candidate_df["pagerank_score"].to_numpy(dtype=np.float64)
    cal = calibrate_components(dense, bm25, pr, normalization=normalization, log_eps=log_eps)

    out = candidate_df.copy()
    out["log_pagerank"] = cal["log_pr"]
    out["dense_norm"] = cal["dense_norm"]
    out["bm25_norm"] = cal["bm25_norm"]
    out["log_pr_norm"] = cal["log_pr_norm"]
    out["raw_formula_score"] = (
        weights.lambda1 * dense + weights.lambda2 * bm25 + weights.lambda3 * cal["log_pr"]
    )
    out["final_score"] = (
        weights.lambda1 * cal["dense_norm"]
        + weights.lambda2 * cal["bm25_norm"]
        + weights.lambda3 * cal["log_pr_norm"]
    )
    out = out.sort_values("final_score", ascending=False).reset_index(drop=True)
    return out


def rank_by_component(candidate_df: pd.DataFrame, component: str, top_k: int = 10) -> pd.DataFrame:
    """Utilitaire d'expérimentation : trie les candidats selon une composante de score."""
    return candidate_df.sort_values(component, ascending=False).head(top_k).reset_index(drop=True)
