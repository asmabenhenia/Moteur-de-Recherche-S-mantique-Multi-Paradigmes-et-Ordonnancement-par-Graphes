"""Tests unitaires pour TF-IDF, BM25, TextRank et la persistance Parquet."""

from __future__ import annotations

import math
from collections import Counter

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


def test_textrank_compound_terms_merge_adjacent_keywords():
    tokens = (
        "neural network graph " * 6
        + "machine learning model " * 5
        + "attention transformer " * 4
    ).split()
    ranker = TextRank(window_size=4, min_compound_count=2)
    words, scores = ranker.keywords(tokens, top_k=5)

    assert len(words) == 5
    assert len(set(words)) == 5
    assert scores == sorted(scores, reverse=True)
    compounds = [w for w in words if " " in w]
    assert len(compounds) >= 2
    # Chaque composé est une suite contiguë réellement présente dans le texte.
    text_joined = " ".join(tokens)
    for comp in compounds:
        assert comp in text_joined
    # Deux composés retenus ne partagent aucun mot constituant.
    comp_sets = [set(c.split()) for c in compounds]
    for i in range(len(comp_sets)):
        for j in range(i + 1, len(comp_sets)):
            assert not (comp_sets[i] & comp_sets[j])


def test_textrank_compound_requires_strict_adjacency():
    # "alpha" et "gamma" co-occurrent dans la fenêtre W=4 mais "alpha gamma" n'est jamais adjacent.
    tokens = ["alpha", "beta", "gamma"] * 10
    ranker = TextRank(window_size=4, min_compound_count=2)
    candidates = ranker.compound_candidates(tokens, ranker.rank(tokens), top_k=5)
    phrases = {c[0] for c in candidates}
    assert "alpha beta" in phrases and "beta gamma" in phrases
    assert "alpha gamma" not in phrases
    for phrase, _score, count in candidates:
        gram = phrase.split(" ")
        n = len(gram)
        actual = sum(1 for i in range(len(tokens) - n + 1) if tokens[i : i + n] == gram)
        assert count == actual and count >= 2


def test_textrank_compound_min_count_and_opt_out():
    tokens = ("deep learning " * 3 + "quantum optics photon laser " * 2).split()
    strict_ranker = TextRank(min_compound_count=10)
    words_strict, _ = strict_ranker.keywords(tokens, top_k=5)
    assert all(" " not in w for w in words_strict)  # aucun bigramme n'atteint 10 occurrences

    default_ranker = TextRank(min_compound_count=2)
    uni_words, uni_scores = default_ranker.keywords(tokens, top_k=5, merge_compounds=False)
    expected_unigrams = default_ranker.rank(tokens)[:5]
    assert uni_words == [w for w, _ in expected_unigrams]
    assert uni_scores == [round(s, 6) for _, s in expected_unigrams]


def test_textrank_compound_short_and_empty_documents():
    ranker = TextRank(min_compound_count=2)
    assert ranker.keywords([], top_k=5) == ([], [])
    w1, s1 = ranker.keywords(["graph"], top_k=5)
    assert w1 == ["graph"] and len(s1) == 1
    w2, s2 = ranker.keywords(["graph", "neural", "graph", "neural"], top_k=5)
    assert 2 <= len(w2) <= 3  # 2 mots distincts -> 1 composé + complétion unigrammes
    assert s2 == sorted(s2, reverse=True)


def test_extract_textrank_keywords_writes_top5_compounds(tiny_cfg):
    from src.text_mining.textrank import extract_textrank_keywords

    df_in = pd.DataFrame(
        {
            "node_id": [10, 11, 12],
            "tokens": [
                ("graph neural network " * 5 + "node classification " * 4).split(),
                ("deep learning machine learning " * 5).split(),
                ["seul"],
            ],
            "processed_text": ["texte a", "texte b", "seul"],
        }
    )
    df_in.to_parquet(tiny_cfg.path("parquet_dir") / "processed_documents.parquet", index=False)
    out = extract_textrank_keywords(tiny_cfg)
    assert list(out.columns) == [
        "node_id", "textrank_keywords", "textrank_scores", "textrank_pmi_phrases",
    ]
    assert len(out) == 3
    assert len(list(out["textrank_keywords"][0])) == 5
    assert any(" " in w for w in out["textrank_keywords"][0])
    assert list(out["textrank_scores"][0]) == sorted(out["textrank_scores"][0], reverse=True)
    reloaded = read_parquet(tiny_cfg.path("parquet_dir") / "textrank_keywords.parquet")
    assert len(reloaded) == 3
    assert list(reloaded["textrank_keywords"][2]) == ["seul"]


def test_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"node_id": [1, 2], "keywords": [["a", "b"], ["c"]]})
    path = tmp_path / "sample.parquet"
    write_parquet(df, path)
    loaded = read_parquet(path)
    assert loaded["node_id"].tolist() == [1, 2]
    assert list(loaded["keywords"][0]) == ["a", "b"]


def _reference_bm25_scores(token_lists, query_tokens, k1: float = 1.5, b: float = 0.75):
    """Calcul indépendant de la formule BM25 exacte en Python pur (sans utiliser BM25)."""
    n_docs = len(token_lists)
    lengths = [len(tokens) for tokens in token_lists]
    avgdl = sum(lengths) / n_docs if n_docs and sum(lengths) > 0 else 1.0
    doc_freq: Counter = Counter()
    for tokens in token_lists:
        doc_freq.update(set(tokens))
    query_counts = Counter(query_tokens)

    scores = []
    for tokens in token_lists:
        tf = Counter(tokens)
        k_doc = k1 * (1.0 - b + b * len(tokens) / avgdl)
        total = 0.0
        for term, qtf in query_counts.items():
            count = tf.get(term, 0)
            if count == 0 or term not in doc_freq:
                continue
            idf = math.log(1.0 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            total += qtf * idf * (count * (k1 + 1.0)) / (count + k_doc)
        scores.append(total)
    return scores


def test_bm25_single_term_exact_value():
    """Un terme unique : vérification numérique contre la formule analytique."""
    docs = [["graph", "graph", "network"], ["graph", "learning"], ["learning", "network"]]
    bm25 = BM25(k1=1.5, b=0.75).fit(docs, node_ids=[10, 20, 30])
    scores = bm25.score_all(["graph"])

    n_docs, df_graph, k1, b = 3, 2, 1.5, 0.75
    avgdl = sum(len(d) for d in docs) / n_docs
    idf_graph = math.log(1.0 + (n_docs - df_graph + 0.5) / (df_graph + 0.5))
    k_d0 = k1 * (1.0 - b + b * len(docs[0]) / avgdl)
    expected_d0 = idf_graph * (2 * (k1 + 1.0)) / (2 + k_d0)

    assert scores[0] == pytest.approx(expected_d0, rel=1e-5)
    np.testing.assert_allclose(scores, _reference_bm25_scores(docs, ["graph"]), rtol=1e-5, atol=1e-6)


def test_bm25_multi_term_exact_value():
    """Requête multi-termes avec répétition : somme des contributions par terme, pas dénominateur commun."""
    docs = [["graph", "graph", "network"], ["graph", "learning"], []]
    query = ["graph", "graph", "network"]  # qtf(graph)=2, qtf(network)=1
    bm25 = BM25(k1=1.5, b=0.75).fit(docs, node_ids=[1, 2, 3])
    scores = bm25.score_all(query)

    # Valeurs calculées à la main depuis la formule : avgdl=5/3, K(d0)=2,4, K(d1)=1,725
    idf_graph = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
    idf_network = math.log(1.0 + (3 - 1 + 0.5) / (1 + 0.5))
    expected_d0 = 2 * idf_graph * (2 * 2.5) / (2 + 2.4) + idf_network * (1 * 2.5) / (1 + 2.4)
    expected_d1 = 2 * idf_graph * (1 * 2.5) / (1 + 1.725)

    assert scores[0] == pytest.approx(1.7893880466, rel=1e-5, abs=1e-5)
    assert expected_d0 == pytest.approx(1.7893880466, rel=1e-5, abs=1e-5)
    assert scores[1] == pytest.approx(expected_d1, rel=1e-5)
    np.testing.assert_allclose(scores, _reference_bm25_scores(docs, query), rtol=1e-5, atol=1e-6)

    # L'ancienne approximation (dénominateur unique sur la somme des tf) donnait ~0,889 pour d0
    old_approx_d0 = 2.5 * (2 * idf_graph + idf_network) / ((2 + 1) + 2.4)
    assert abs(scores[0] - old_approx_d0) > 0.5


def test_bm25_unknown_query_term():
    """Un terme hors vocabulaire ne modifie pas le score."""
    docs = [["graph", "network"], ["graph", "learning"], ["learning", "network"]]
    bm25 = BM25().fit(docs)
    known = bm25.score_all(["graph"])
    unknown = bm25.score_all(["inexistant"])
    mixed = bm25.score_all(["graph", "inexistant", "autre_inconnu"])

    assert np.all(unknown == 0.0)
    np.testing.assert_allclose(mixed, known, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mixed, _reference_bm25_scores(docs, ["graph", "inexistant"]), rtol=1e-5, atol=1e-6)


def test_bm25_empty_document():
    """Un document vide a un score nul et entre dans le calcul de avgdl/IDF."""
    docs = [["graph", "network"], ["graph", "learning"], []]
    bm25 = BM25().fit(docs, node_ids=[7, 8, 9])
    scores = bm25.score_all(["graph", "network"])

    assert scores[2] == 0.0
    np.testing.assert_allclose(scores, _reference_bm25_scores(docs, ["graph", "network"]), rtol=1e-5, atol=1e-6)
    assert bm25.scores_for_nodes(["graph", "network"], [7, 8, 9])[9] == 0.0


def test_bm25_repeated_term_in_document():
    """Occurrences multiples dans un document : saturation exacte, non linéaire."""
    docs = [["graph"], ["graph"] * 4, ["graph"] * 12, ["network"]]
    bm25 = BM25(k1=1.5, b=0.75).fit(docs)
    scores = bm25.score_all(["graph"])

    n_docs, df_graph, k1, b = 4, 3, 1.5, 0.75
    avgdl = sum(len(d) for d in docs) / n_docs  # 4,5
    idf_graph = math.log(1.0 + (n_docs - df_graph + 0.5) / (df_graph + 0.5))
    k_d1 = k1 * (1.0 - b + b * 4 / avgdl)
    expected_tf4 = idf_graph * (4 * (k1 + 1.0)) / (4 + k_d1)

    assert scores[0] < scores[1] < scores[2]
    assert scores[3] == 0.0
    assert scores[1] == pytest.approx(expected_tf4, rel=1e-5)
    np.testing.assert_allclose(scores, _reference_bm25_scores(docs, ["graph"]), rtol=1e-5, atol=1e-6)


def test_bm25_score_all_matches_per_document_calculation():
    """Cohérence entre score_all, le calcul individuel document par document et search/scores_for_nodes."""
    docs = [
        ["graph", "neural", "graph", "network"],
        ["graph", "learning", "representation"],
        ["neural", "network", "network", "network", "attention"],
        [],
    ]
    query = ["graph", "graph", "neural", "inconnu"]
    k1, b = 1.5, 0.75
    bm25 = BM25(k1=k1, b=b).fit(docs, node_ids=[100, 101, 102, 103])
    scores = bm25.score_all(query)

    for row, tokens in enumerate(docs):
        k_doc = k1 * (1.0 - b + b * len(tokens) / bm25.avgdl)
        tf = Counter(tokens)
        expected = sum(
            qtf * bm25.idf[bm25.vocab[term]] * (tf[term] * (k1 + 1.0)) / (tf[term] + k_doc)
            for term, qtf in Counter(query).items()
            if term in bm25.vocab and tf[term] > 0
        )
        assert scores[row] == pytest.approx(expected, rel=1e-5, abs=1e-6)

    by_node = bm25.scores_for_nodes(query, [100, 101, 102, 103])
    for row, node_id in enumerate([100, 101, 102, 103]):
        assert by_node[node_id] == pytest.approx(float(scores[row]), rel=1e-6)

    top = bm25.search(query, top_k=4)
    expected_order = np.array([100, 101, 102, 103])[np.argsort(scores)[::-1]].tolist()
    assert top["node_id"].tolist() == expected_order
