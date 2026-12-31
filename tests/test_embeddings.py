"""Tests unitaires pour LSA, FastText, l'encodage Transformer, la similarité cosinus et FAISS."""

from __future__ import annotations

import copy
import sys
import types

import numpy as np
import pytest

from src.config import load_config
from src.embeddings.fasttext_embeddings import FastTextDocumentEncoder
from src.embeddings.lsa import LSAModel
from src.embeddings.transformer_embeddings import TransformerEncoder
from src.embeddings.vector_index import FaissIndex, _import_faiss


def _normalised_vectors(n: int = 12, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_lsa_dimension_and_normalisation(tiny_cfg, tiny_texts):
    model = LSAModel(tiny_cfg)
    emb = model.fit(tiny_texts)
    assert emb.shape == (len(tiny_texts), tiny_cfg.get("lsa.n_components"))
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    assert model.encode_query("graph neural").shape == (tiny_cfg.get("lsa.n_components"),)


def test_fasttext_trains_domain_vectors(tiny_cfg, tiny_tokens):
    # Répéter les jetons afin que FastText apprenne un vocabulaire réellement non trivial
    corpus = tiny_tokens * 12
    encoder = FastTextDocumentEncoder(tiny_cfg)
    emb = encoder.fit(corpus)
    assert emb.shape == (len(corpus), tiny_cfg.get("fasttext.vector_size"))
    assert len(encoder.model.wv) > 0
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    q = encoder.encode_query("graph neural")
    assert q.shape == (tiny_cfg.get("fasttext.vector_size"),)


def test_transformer_encoding_batching(monkeypatch, tiny_cfg):
    """Teste la logique de découpage par lots et de normalisation avec un modèle factice déterministe."""
    dim = 8

    class _StubModel:
        def encode(self, texts, **kwargs):
            arr = np.zeros((len(texts), dim), dtype=np.float32)
            for i, text in enumerate(texts):
                arr[i, len(text) % dim] = 1.0
            return arr

    encoder = TransformerEncoder(tiny_cfg)
    monkeypatch.setattr(encoder, "_load_model", lambda: setattr(encoder, "model", _StubModel()))
    monkeypatch.setattr(encoder, "dim", dim)
    texts = [f"document number {i}" for i in range(9)]
    emb = encoder.encode_corpus(texts, chunk_size=4)
    assert emb.shape == (9, dim)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-6)
    assert encoder.encode_query("graph").shape == (dim,)


def test_cosine_similarity_reference():
    emb = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx, scores = FaissIndex.cosine_search(emb, np.array([1, 0], dtype=np.float32), top_k=2)
    assert idx.tolist() in ([0, 2], [2, 0])
    assert scores.max() == pytest.approx(1.0, abs=1e-5)


def _clustered_vectors(n: int = 10_000, dim: int = 300, n_clusters: int = 32, seed: int = 0) -> np.ndarray:
    """Vecteurs L2-normalisés en grappes, pour comparer ANN et Flat sur des données structurées."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    labels = rng.integers(0, n_clusters, size=n)
    x = centers[labels] + rng.normal(scale=0.15, size=(n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x)


def _flat_top_k(vectors: np.ndarray, queries: np.ndarray, top_k: int = 10) -> np.ndarray:
    faiss = _import_faiss()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    _, ids = index.search(np.ascontiguousarray(queries), top_k)
    return ids


def _recall_at_k(reference: np.ndarray, approx: np.ndarray, top_k: int = 10) -> float:
    return float(np.mean([len(set(a) & set(b)) / top_k for a, b in zip(reference, approx)]))


@pytest.mark.parametrize("index_type", ["Flat", "HNSW32", "IVFPQ"])
def test_faiss_index_valid_doc_ids(tiny_cfg, index_type, tmp_path):
    emb = _normalised_vectors(60, 8)
    node_ids = np.arange(100, 160)
    index = FaissIndex(tiny_cfg, index_type=index_type)
    index.build(emb, node_ids)
    # Sur 60 vecteurs, IVFPQ doit replier explicitement vers HNSW32 (entraînement insuffisant).
    expected = "HNSW32" if index_type == "IVFPQ" else index_type
    assert index.index_type == expected
    assert index.requested_index_type == index_type
    if index_type == "IVFPQ":
        assert index.fallback_reason and str(FaissIndex.resolve_ivfpq_params(8, 60, tiny_cfg)["min_vectors"]) in index.fallback_reason
    found, scores = index.search(emb[0], top_k=5)
    assert len(found) > 0 and len(scores) == len(found)
    assert set(found.tolist()).issubset(set(node_ids.tolist()))
    index.save(tmp_path / "idx")
    reloaded = FaissIndex(tiny_cfg).load(tmp_path / "idx")
    assert reloaded.index_type == expected
    assert np.array_equal(reloaded.node_ids, node_ids)
    found2, _ = reloaded.search(emb[0], top_k=5)
    assert found2.tolist() == found.tolist()


def test_faiss_resolve_ivfpq_params_dimensions(tiny_cfg):
    """m valide pour 300 et 384, nlist borné par la taille d'entraînement, nprobe cohérent."""
    cfg = load_config()
    assert cfg.get("faiss.ivf_m") == 20
    for dim, expected_m in ((300, 20), (384, 24)):
        p = FaissIndex.resolve_ivfpq_params(dim, 20_000, cfg)
        assert p["m"] == expected_m and dim % p["m"] == 0
        assert p["nlist"] == 256 and p["nprobe"] == 16 and p["nbits"] == 8
        assert p["min_vectors"] == 9984
        assert 39 * p["nlist"] <= p["train_size"] <= 20_000
    # Avec une configuration dont m=16 ne divise pas 300, le choix automatique corrige m.
    bad_cfg = copy.deepcopy(tiny_cfg)
    bad_cfg.data["faiss"].update({"ivf_m": 16, "ivf_nlist": 256, "ivf_nbits": 8, "ivf_nprobe": 16})
    p300 = FaissIndex.resolve_ivfpq_params(300, 20_000, bad_cfg)
    assert p300["m"] == 15 and 300 % p300["m"] == 0
    assert 1 <= p300["nprobe"] <= p300["nlist"]


def test_faiss_hnsw32_dim300_lsa_interface(tmp_path):
    """HNSW32 réel (M=32, IP sur vecteurs L2-normalisés) : Top-K, identifiants, sauvegarde, qualité."""
    cfg = load_config()
    vectors = _clustered_vectors(10_000, 300, seed=1)
    node_ids = np.arange(100_000, 110_000, dtype=np.int64)
    queries = vectors[:30]

    index = FaissIndex(cfg, index_type="HNSW32").build(vectors, node_ids)
    assert index.index_type == "HNSW32" and index.fallback_reason is None
    assert index.index_params["M"] == 32
    assert index.index_params["efConstruction"] == 200
    assert index.index_params["efSearch"] == 128
    assert index.trained and not index.non_normalized
    # FAISS alloue 2*M voisins au niveau 0 : vérifie M=32 sur l'objet natif.
    assert index.index.hnsw.nb_neighbors(0) == 64
    assert index.index.hnsw.efConstruction == 200

    ref = _flat_top_k(vectors, queries, top_k=10)
    approx = np.vstack([index.search(q, top_k=10)[0] for q in queries])
    # node_ids = 100_000 + rang dans l'index Flat
    assert _recall_at_k(ref + 100_000, approx) >= 0.95
    found, scores = index.search(queries[0], top_k=10)
    assert len(found) == 10 and np.all((scores >= -1.0) & (scores <= 1.0 + 1e-5))
    assert set(found.tolist()).issubset(set(node_ids.tolist()))

    index.save(tmp_path / "hnsw300")
    reloaded = FaissIndex(cfg).load(tmp_path / "hnsw300")
    assert reloaded.index_type == "HNSW32" and reloaded.index_params == index.index_params
    assert np.array_equal(reloaded.node_ids, node_ids)
    assert reloaded.index.hnsw.efSearch == 128
    assert reloaded.search(queries[0], top_k=10)[0].tolist() == found.tolist()


@pytest.mark.parametrize(
    "method_name,dim,expected_m",
    [("lsa", 300, 20), ("fasttext", 300, 20), ("transformer", 384, 24)],
)
def test_faiss_ivfpq_dimensions_and_quality(method_name, dim, expected_m, tmp_path):
    """IVFPQ construit réellement pour LSA/FastText (300) et Transformer (384), comparé à Flat."""
    cfg = load_config()
    vectors = _clustered_vectors(10_000, dim, seed=7)
    node_ids = np.arange(200_000, 210_000, dtype=np.int64)
    queries = vectors[:30]

    index = FaissIndex(cfg, index_type="IVFPQ").build(vectors, node_ids)
    p = index.index_params
    assert index.index_type == "IVFPQ" and index.requested_index_type == "IVFPQ"
    assert index.fallback_reason is None and index.trained and index.index.is_trained
    assert p["m"] == expected_m and dim % p["m"] == 0
    assert p["nlist"] == 256 and p["nprobe"] == 16 and p["nbits"] == 8
    assert 39 * p["nlist"] <= p["train_size_used"] <= len(vectors)
    assert index.index.nprobe == p["nprobe"]

    ref = _flat_top_k(vectors, queries, top_k=10)
    approx = np.vstack([index.search(q, top_k=10)[0] for q in queries])
    recall = _recall_at_k(ref + 200_000, approx)
    assert recall >= 0.25  # nettement au-dessus du hasard (~0,001) sans prétendre à l'exactitude de Flat

    index.save(tmp_path / f"ivfpq_{method_name}")
    reloaded = FaissIndex(cfg).load(tmp_path / f"ivfpq_{method_name}")
    assert reloaded.index_type == "IVFPQ" and reloaded.index_params == p
    assert np.array_equal(reloaded.node_ids, node_ids)
    assert reloaded.index.nprobe == p["nprobe"]
    assert reloaded.search(queries[0], top_k=10)[0].tolist() == approx[0].tolist()


def test_faiss_ivfpq_small_dataset_fallback(tiny_cfg, tmp_path):
    """Un jeu trop petit pour IVFPQ déclenche un repli HNSW32 tracé, sans erreur ni résultat fictif."""
    cfg = load_config()
    vectors = _clustered_vectors(512, 300, seed=3)
    node_ids = np.arange(300_000, 300_512, dtype=np.int64)
    index = FaissIndex(cfg, index_type="IVFPQ").build(vectors, node_ids)
    assert index.requested_index_type == "IVFPQ"
    assert index.index_type == "HNSW32"
    assert index.fallback_reason and "9984" in index.fallback_reason
    index.save(tmp_path / "small")
    reloaded = FaissIndex(cfg).load(tmp_path / "small")
    assert reloaded.index_type == "HNSW32"
    assert reloaded.fallback_reason == index.fallback_reason
    found, _ = reloaded.search(vectors[0], top_k=5)
    assert found.tolist() == index.search(vectors[0], top_k=5)[0].tolist()
    assert set(found.tolist()).issubset(set(node_ids.tolist()))


def test_faiss_normalisation_and_non_normalised_warning(tiny_cfg):
    """Contrôle de la normalisation L2 et de la cohérence Top-1 avec la référence cosinus."""
    cfg = load_config()
    vectors = _clustered_vectors(10_000, 300, seed=11)
    node_ids = np.arange(400_000, 410_000, dtype=np.int64)
    index = FaissIndex(cfg, index_type="HNSW32").build(vectors, node_ids)
    assert not index.non_normalized
    ref = _flat_top_k(vectors, vectors[:10], top_k=10)
    for i in range(10):
        found, _ = index.search(vectors[i], top_k=10)
        assert int(found[0]) == int(ref[i, 0] + 400_000)

    unnormalized = vectors * np.linspace(0.5, 2.0, len(vectors), dtype=np.float32)[:, None]
    warned = FaissIndex(cfg, index_type="Flat").build(unnormalized, node_ids)
    assert warned.non_normalized
