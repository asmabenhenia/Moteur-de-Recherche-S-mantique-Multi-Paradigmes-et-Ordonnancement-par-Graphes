"""Tests unitaires pour le nettoyage textuel, la tokenisation, la lemmatisation et la PMI."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.preprocessing.collocations import compute_collocations, compute_pmi
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.stopwords import get_stopwords, remove_stopwords
from src.preprocessing.text_cleaning import clean_text
from src.preprocessing.tokenization import extract_ngrams, tokenize
from src.config import load_config


def test_clean_text_handles_missing_and_latex():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    out = clean_text(r"The \alpha-model achieves 95% accuracy! https://example.org")
    assert "http" not in out and "alpha" in out and "accuracy" in out and "95" not in out
    assert "\\" not in out
    assert out == out.lower()


def test_tokenization_and_stopwords():
    stop = get_stopwords()
    tokens = tokenize("Graph neural networks are used for node classification!", stopwords=stop)
    assert "graph" in tokens and "networks" in tokens
    assert "network" in lemmatize_tokens(tokens)
    assert "are" not in tokens and "used" not in tokens
    assert "not" in remove_stopwords(["not", "the", "graph"], stop)


def test_lemmatization():
    assert lemmatize_tokens(["networks", "running", "boxes"]) == ["network", "run", "box"]


def test_ngram_extraction():
    assert extract_ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert extract_ngrams(["a"], 3) == []


def test_pmi_exact_formula():
    # 4 bigrammes au total : ('neural','network') deux fois, ('deep','learning') une fois, ('network','deep') une fois
    unigrams = {"neural": 2, "network": 3, "deep": 2, "learning": 1}
    bigrams = {("neural", "network"): 2, ("deep", "learning"): 1, ("network", "deep"): 1}
    df = compute_pmi(bigrams, unigrams, n=2, min_count=1).set_index("ngram")
    expected = math.log((2 / 4) / ((2 / 8) * (3 / 8)))
    assert df.loc["neural network", "pmi"] == pytest.approx(expected, rel=1e-6)
    assert df.loc["neural network", "ppmi"] == pytest.approx(max(0.0, expected))


def test_compute_collocations_tables(tiny_tokens, tiny_cfg):
    tables = compute_collocations(tiny_tokens, tiny_cfg)
    assert isinstance(tables["unigrams"], pd.DataFrame)
    assert "graph" in set(tables["unigrams"]["token"])
    assert "pmi" in tables["bigrams_pmi"].columns


def test_latex_commands_removed_and_hyphenated_terms_kept():
    from src.preprocessing.text_cleaning import clean_text
    from src.preprocessing.tokenization import tokenize

    text = clean_text(r"a state-of-the-art \textit{BiLSTM} with \cal{O} bounds")
    tokens = tokenize(text, remove_stops=False)
    assert "state-of-the-art" in tokens and "bilstm" in tokens
    assert "textit" not in tokens and "cal" not in tokens
