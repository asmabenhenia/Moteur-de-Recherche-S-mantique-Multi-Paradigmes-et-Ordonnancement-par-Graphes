"""Tests unitaires pour TF-IDF, BM25, TextRank et la persistance Parquet."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.text_mining.bm25 import BM25
from src.text_mining.textrank import TextRank
from src.text_mining.tfidf import TfidfModel
from src.utils.file_utils import read_parquet, write_parquet


def test_tfidf_vectorization_and_keywords(tiny_cfg, tiny_texts):
    model = TfidfModel(tiny_cfg)
    matrix = model.fit_transform(tiny_texts)
    assert matrix.shape[0] == len(tiny_texts)
    assert matrix.shape[1] > 0
    q = model.vectorize_query("graph neural network")
    assert q.shape == (1, matrix.shape[1])
    assert q.nnz > 0
    pairs = model.top_keywords(tiny_texts[0], top_k=3)
    assert len(pairs) == 3 and all(s > 0 for _, s in pairs)


def test_bm25_ranks_matching_document_first(tiny_tokens):
    bm25 = BM25(k1=1.5, b=0.75).fit(tiny_tokens, node_ids=list(range(len(tiny_tokens))))
    assert bm25.idf is not None and bm25.avgdl > 0
    scores = bm25.score_all("quantum optics")
    assert int(np.argmax(scores)) == 3
    top = bm25.search("graph neural", top_k=3)
    assert len(top) == 3
    assert top["bm25_score"].is_monotonic_decreasing
    assert bm25.scores_for_nodes("quantum optics", [3, 0])[3] > bm25.scores_for_nodes("quantum optics", [3, 0])[0]


def test_bm25_length_normalisation_and_idf():
    docs = [["graph"] * 10 + ["network"], ["graph"]]
    bm25 = BM25(k1=1.5, b=0.75).fit(docs)
    assert bm25.doc_lengths.tolist() == [11, 1]
    # idf('network') < idf('graph') car 'graph' apparaît dans les deux documents
    assert bm25.idf[bm25.vocab["network"]] > bm25.idf[bm25.vocab["graph"]]
    assert bm25.avgdl == pytest.approx(6.0)


def test_textrank_top_keywords():
    tokens = ("graph neural network " * 5 + "spectral clustering " * 3).split()
    ranker = TextRank(window_size=4)
    words, scores = ranker.keywords(tokens, top_k=5)
    assert len(words) == 5
    assert "graph" in words and "network" in words
    assert scores == sorted(scores, reverse=True)
    assert sum(s for _, s in ranker.rank(tokens)) == pytest.approx(1.0, abs=1e-5)


def test_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"node_id": [1, 2], "keywords": [["a", "b"], ["c"]]})
    path = tmp_path / "sample.parquet"
    write_parquet(df, path)
    loaded = read_parquet(path)
    assert loaded["node_id"].tolist() == [1, 2]
    assert list(loaded["keywords"][0]) == ["a", "b"]
