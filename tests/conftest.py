"""Fixtures pytest partagées avec de petits corpus synthétiques et des graphes de citation."""

from __future__ import annotations

import torch  # noqa: F401 - préchargement de torch avant sklearn/nltk/scipy sous Windows
import numpy as np
import pytest
from scipy import sparse

from src.config import Config


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    """Configuration redirigeant tous les répertoires de sortie vers un dossier temporaire isolé."""
    data = {
        "project": {"name": "test", "random_seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "parquet_dir": str(tmp_path / "parquet"),
            "models_dir": str(tmp_path / "models"),
            "indexes_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
            "tables_dir": str(tmp_path / "results" / "tables"),
            "logs_dir": str(tmp_path / "results" / "logs"),
            "queries_file": "configs/queries.json",
            "dataset_report": str(tmp_path / "processed" / "dataset_report.json"),
        },
        "mode": "dev",
        "dataset": {"min_matched_documents": 4},
        "preprocessing": {
            "window_size": 4,
            "min_pmi_count": 1,
            "min_trigram_count": 1,
            "min_token_len": 2,
            "max_token_len": 40,
            "ngram_range": [1, 2],
            "spark": {"enabled": False},
        },
        "bm25": {"k1": 1.5, "b": 0.75},
        "lsa": {"n_components": 3, "max_features": 500, "min_df": 1, "max_df": 1.0},
        "fasttext": {"vector_size": 8, "window": 3, "min_count": 1, "epochs": 3, "workers": 1, "seed": 42},
        "transformer": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "batch_size": 4},
        "faiss": {"dev_index_type": "Flat", "full_index_type": "HNSW32", "ivf_nlist": 4, "ivf_m": 4, "ivf_nbits": 8, "ivf_nprobe": 2},
        "graph": {"alpha": 0.85, "tol": 1e-8, "max_iter": 200, "personalization_top_k": 2, "personalization_alpha": 0.85},
        "ranking": {"lambda1": 0.45, "lambda2": 0.35, "lambda3": 0.20, "normalization": "minmax", "candidate_pool": 10},
    }
    cfg = Config.__new__(Config)
    cfg.config_path = None
    cfg.data = data
    cfg.mode = "dev"
    cfg._resolve_paths()
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def tiny_texts() -> list[str]:
    return [
        "graph neural network message passing for citation networks",
        "graph neural networks with attention for node classification",
        "semantic search using latent semantic analysis and tfidf",
        "quantum optics photonic crystal waveguide simulation",
        "graph theory spectral clustering and community detection",
        "deep learning language representation with transformers",
    ]


@pytest.fixture
def tiny_tokens() -> list[list[str]]:
    return [t.lower().split() for t in [
        "graph graph neural network", "neural network graph", "semantic search",
        "quantum optics", "graph spectral clustering", "language representation",
    ]]


@pytest.fixture
def tiny_adj() -> sparse.csr_matrix:
    """Graphe orienté à 6 nœuds avec un nœud pendant (5) et un piège d'araignée (0 <-> 1)."""
    src = np.array([0, 0, 1, 1, 2, 3, 4, 4], dtype=np.int64)
    dst = np.array([1, 2, 0, 2, 3, 4, 0, 1], dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(6, 6), dtype=np.float64)
