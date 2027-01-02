"""Tests unitaires pour la normalisation des scores, les logarithmes sûrs et le classement hybride."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.hybrid_ranking import HybridWeights, compute_hybrid_ranking
from src.ranking.score_normalization import calibrate_components, normalize_scores, safe_log_pagerank


def test_normalize_scores_ranges():
    assert normalize_scores([1.0, 2.0, 3.0]).tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert normalize_scores([5.0, 5.0]).tolist() == [0.0, 0.0]
    sig = normalize_scores([-2.0, 0.0, 2.0], method="sigmoid")
    assert (sig >= 0).all() and (sig <= 1).all()


def test_safe_log_prevents_log_zero():
    out = safe_log_pagerank([0.0, 1e-12, 0.01], log_eps=1e-300)
    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(np.log(1e-13))
    assert safe_log_pagerank([0.0, 0.0])[0] == pytest.approx(np.log(1e-300))
    with pytest.raises(ValueError):
        safe_log_pagerank([-0.1])


def test_calibration_and_hybrid_sorted():
    candidates = pd.DataFrame(
        {
            "node_id": [1, 2, 3],
            "semantic_similarity": [0.2, 0.9, 0.5],
            "bm25_score": [12.0, 1.0, 5.0],
            "pagerank_score": [1e-5, 1e-6, 0.0],
        }
    )
    cal = calibrate_components(candidates["semantic_similarity"], candidates["bm25_score"], candidates["pagerank_score"])
    assert cal["dense_norm"].min() == 0.0 and cal["dense_norm"].max() == 1.0
    assert np.isfinite(cal["log_pr"]).all()

    ranked = compute_hybrid_ranking(candidates, weights=HybridWeights(0.5, 0.3, 0.2))
    assert ranked["final_score"].is_monotonic_decreasing
    assert "raw_formula_score" in ranked.columns
    expected = 0.5 * ranked["dense_norm"] + 0.3 * ranked["bm25_norm"] + 0.2 * ranked["log_pr_norm"]
    np.testing.assert_allclose(ranked["final_score"], expected)
    # Fixer lambda3=0 doit supprimer la contribution du graphe
    sem_only = compute_hybrid_ranking(candidates, weights=HybridWeights(1.0, 0.0, 0.0))
    assert sem_only["node_id"].iloc[0] == 2


def test_negative_lambdas_rejected():
    df = pd.DataFrame({"semantic_similarity": [0.1], "bm25_score": [1.0], "pagerank_score": [1e-5]})
    with pytest.raises(ValueError):
        compute_hybrid_ranking(df, weights=HybridWeights(-0.1, 0.5, 0.5))


def test_unreached_documents_do_not_flatten_pagerank():
    """Un PageRank nul (PPR) ne doit pas écraser les écarts entre les autres articles."""
    cal = calibrate_components(np.zeros(3), np.zeros(3), np.array([0.046, 5e-9, 0.0]))
    assert cal["log_pr_norm"][0] == 1.0 and cal["log_pr_norm"][2] == 0.0
    assert cal["log_pr_norm"][1] < 0.5
