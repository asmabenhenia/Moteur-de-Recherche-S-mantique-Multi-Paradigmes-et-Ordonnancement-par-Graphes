"""Tests unitaires pour LSA, FastText, l'encodage Transformer, la similarité cosinus et FAISS."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.embeddings.fasttext_embeddings import FastTextDocumentEncoder
from src.embeddings.lsa import LSAModel
from src.embeddings.transformer_embeddings import TransformerEncoder
from src.embeddings.vector_index import FaissIndex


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


@pytest.mark.parametrize("index_type", ["Flat", "HNSW32", "IVFPQ"])
def test_faiss_index_valid_doc_ids(tiny_cfg, index_type, tmp_path):
    emb = _normalised_vectors(60, 8)
    node_ids = np.arange(100, 160)
    index = FaissIndex(tiny_cfg, index_type=index_type)
    # IVFPQ retombe sur un autre type par conception pour les petits corpus ; vérifier le type enregistré.
    index.build(emb, node_ids)
    assert index.index_type in {"Flat", "HNSW32", "IVFPQ"}
    found, scores = index.search(emb[0], top_k=5)
    assert len(found) > 0 and len(scores) == len(found)
    assert set(found.tolist()).issubset(set(node_ids.tolist()))
    index.save(tmp_path / "idx")
    reloaded = FaissIndex(tiny_cfg).load(tmp_path / "idx")
    found2, _ = reloaded.search(emb[0], top_k=5)
    assert set(found2.tolist()).issubset(set(node_ids.tolist()))
