"""Tests unitaires pour la normalisation de PageRank, les nœuds pendants, les pièges d'araignée et PPR."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from src.graph.pagerank_library import compare_pagerank, pagerank_networkx
from src.graph.pagerank_scratch import global_pagerank, pagerank_power_iteration
from src.graph.personalized_pagerank import build_personalization_vector, personalized_pagerank


def test_pagerank_probability_normalisation(tiny_adj):
    res = pagerank_power_iteration(tiny_adj, alpha=0.85, tol=1e-10, max_iter=500)
    assert res.converged
    assert res.ranks.sum() == pytest.approx(1.0, abs=1e-8)
    assert (res.ranks >= 0).all()
    assert res.dangling_nodes == 1  # le nœud 5 n'a pas d'arête sortante
    assert res.l1_errors[-1] < 1e-10


def test_dangling_node_conserves_mass():
    # Nœud pendant isolé unique : toute la masse de téléportation doit lui être attribuée
    adj = sparse.csr_matrix((1, 1), dtype=np.float64)
    res = pagerank_power_iteration(adj, alpha=0.85, tol=1e-12, max_iter=20)
    assert res.ranks[0] == pytest.approx(1.0)
    assert res.dangling_nodes == 1


def test_spider_trap_does_not_collapse():
    # Les nœuds 0 <-> 1 forment un piège fermé ; la téléportation maintient une probabilité sur les nœuds 2,3
    src = np.array([0, 1], dtype=np.int64)
    dst = np.array([1, 0], dtype=np.int64)
    adj = sparse.csr_matrix((np.ones(2), (src, dst)), shape=(4, 4))
    res = pagerank_power_iteration(adj, alpha=0.95, tol=1e-9, max_iter=500)
    assert res.converged
    assert res.ranks.sum() == pytest.approx(1.0, abs=1e-8)
    assert res.ranks[2] > 0 and res.ranks[3] > 0


def test_two_node_analytical_solution():
    # 0 -> 1 uniquement ; 1 pendant. Avec alpha=0.5, v uniforme :
    # r0 = 0.5*(r1/2) + 0.25 ; r1 = 0.5*(r0 + r1/2) + 0.25
    adj = sparse.csr_matrix(([1.0], ([0], [1])), shape=(2, 2))
    res = pagerank_power_iteration(adj, alpha=0.5, tol=1e-12, max_iter=200)
    r0, r1 = res.ranks
    assert r0 == pytest.approx(0.5 * (r1 / 2) + 0.25, abs=1e-6)
    assert r1 == pytest.approx(0.5 * (r0 + r1 / 2) + 0.25, abs=1e-6)


def test_library_comparison_matches_scratch(tiny_adj):
    scratch = global_pagerank(tiny_adj, alpha=0.85, tol=1e-8, max_iter=300)
    src, dst = tiny_adj.nonzero()
    lib = pagerank_networkx(src, dst, tiny_adj.shape[0], alpha=0.85, tol=1e-8)
    comp = compare_pagerank(scratch.ranks, lib, scratch.elapsed_sec, top_k=3)
    assert comp.l1_difference < 1e-5
    assert comp.spearman_correlation > 0.999
    assert comp.top10_overlap == 3


def test_personalized_pagerank_is_query_specific(tiny_adj):
    global_ranks = global_pagerank(tiny_adj, tol=1e-9).ranks
    ppr = personalized_pagerank(tiny_adj, seed_node_ids=[4], alpha=0.85, tol=1e-9, global_ranks=global_ranks)
    assert ppr.result.ranks.sum() == pytest.approx(1.0, abs=1e-8)
    assert ppr.result.ranks[4] > global_ranks[4]
    assert ppr.global_spearman < 0.9999
    v = build_personalization_vector(6, [2, 3], [3.0, 1.0])
    assert v.sum() == pytest.approx(1.0) and v[2] == pytest.approx(0.75)


def test_invalid_alpha_rejected(tiny_adj):
    with pytest.raises(ValueError, match="alpha"):
        pagerank_power_iteration(tiny_adj, alpha=1.0)
