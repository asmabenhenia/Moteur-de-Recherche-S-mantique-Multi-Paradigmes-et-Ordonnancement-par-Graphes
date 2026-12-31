"""Validation d'intégration FAISS sur les vrais plongements de développement (20 000 documents).

Lecture seule des artefacts ``models/<methode>/<methode>_embeddings.npy`` et
``indexes/<methode>/node_ids.npy`` ; les index de test sont écrits uniquement dans
``tmp_path`` afin de ne pas modifier les index Flat existants ni les résultats expérimentaux.

Exécution :
    python -m pytest tests/integration/test_faiss_integration.py -v -s -m integration
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.config import load_config
from src.embeddings.vector_index import FaissIndex

pytestmark = pytest.mark.integration

METHODS = [
    ("lsa", 300, 20),
    ("fasttext", 300, 20),
    ("transformer", 384, 24),
]
N_QUERIES = 50
TOP_K = 10


@pytest.mark.parametrize("method,dim,expected_m", METHODS)
@pytest.mark.parametrize("ann_type", ["HNSW32", "IVFPQ"])
def test_faiss_integration_dev_embeddings(method, dim, expected_m, ann_type, tmp_path):
    cfg = load_config()
    emb_path = cfg.path("models_dir") / method / f"{method}_embeddings.npy"
    ids_path = cfg.path("indexes_dir") / method / "node_ids.npy"
    if not emb_path.exists() or not ids_path.exists():
        pytest.skip(f"Plongements de développement absents pour {method}")

    vectors = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
    node_ids = np.load(ids_path)
    assert vectors.shape[1] == dim and len(node_ids) == len(vectors)
    assert len(vectors) >= 20_000
    norms = np.linalg.norm(vectors, axis=1)
    assert norms.min() == pytest.approx(1.0, abs=1e-3)
    assert norms.max() == pytest.approx(1.0, abs=1e-3)

    # Référence exacte Flat, reconstruite en mémoire à partir des vrais plongements.
    flat = FaissIndex(cfg, index_type="Flat").build(vectors, node_ids)
    rng = np.random.default_rng(cfg.get("project.random_seed", 42))
    query_positions = rng.choice(len(vectors), size=N_QUERIES, replace=False)
    ref = np.vstack([flat.search(vectors[i], top_k=TOP_K)[0] for i in query_positions])

    t0 = time.perf_counter()
    index = FaissIndex(cfg, index_type=ann_type).build(vectors, node_ids)
    build_sec = time.perf_counter() - t0
    assert index.index_type == ann_type and index.fallback_reason is None
    if ann_type == "IVFPQ":
        assert index.index_params["m"] == expected_m
        assert dim % index.index_params["m"] == 0
        assert index.index_params["nprobe"] <= index.index_params["nlist"]
        assert 39 * index.index_params["nlist"] <= index.index_params["train_size_used"] <= len(vectors)
    else:
        assert index.index_params["M"] == 32

    t0 = time.perf_counter()
    approx = np.vstack([index.search(vectors[i], top_k=TOP_K)[0] for i in query_positions])
    search_sec = time.perf_counter() - t0
    recall = float(np.mean([len(set(a) & set(b)) / TOP_K for a, b in zip(ref, approx)]))

    out_dir = tmp_path / f"{method}_{ann_type}"
    index.save(out_dir)
    reloaded = FaissIndex(cfg).load(out_dir)
    assert reloaded.index_type == ann_type and np.array_equal(reloaded.node_ids, node_ids)
    assert reloaded.index_params == index.index_params
    assert reloaded.search(vectors[query_positions[0]], top_k=TOP_K)[0].tolist() == approx[0].tolist()
    size_mb = index.size_bytes(out_dir) / 1e6

    print(
        f"[{method} d={dim} {ann_type}] recall@10={recall:.4f} "
        f"build={build_sec:.2f}s search{N_QUERIES}={search_sec:.4f}s "
        f"params={index.index_params} size={size_mb:.2f} Mo",
        flush=True,
    )
    assert recall >= (0.95 if ann_type == "HNSW32" else 0.35)
