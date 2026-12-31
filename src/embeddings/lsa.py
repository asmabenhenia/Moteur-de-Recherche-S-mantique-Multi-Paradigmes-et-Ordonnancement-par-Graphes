"""Analyse sémantique latente (LSA) : TF-IDF -> SVD tronquée -> vecteurs denses.

La SVD est ajustée sur la matrice TF-IDF creuse (jamais densifiée) et les
plongements des documents sont produits par lots afin de garder la mémoire
maximale bornée.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import Config, load_config
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class EmbeddingStats:
    method: str
    embedding_dim: int
    num_documents: int
    training_sec: float
    encoding_sec: float
    embedding_bytes: int
    index_bytes: int = 0
    model_name: str = ""


class LSAModel:
    """Encodeur LSA de dimension 300 (configurable) appliqué aux vecteurs TF-IDF."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.dim = int(self.cfg.get("lsa.n_components", 300))
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z][a-z0-9\-]{1,}\b",
            max_features=self.cfg.get("lsa.max_features", 120000),
            min_df=self.cfg.get("lsa.min_df", 2),
            max_df=self.cfg.get("lsa.max_df", 0.95),
            ngram_range=tuple(self.cfg.get("preprocessing.ngram_range", [1, 2])),
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.svd = TruncatedSVD(
            n_components=self.dim,
            random_state=self.cfg.get("project.random_seed", 42),
            n_iter=7,
        )
        self.embeddings: np.ndarray | None = None
        self.training_sec = 0.0
        self.encoding_sec = 0.0

    def fit(self, texts: Sequence[str]) -> np.ndarray:
        """Ajuste TF-IDF + SVD et encode tout le corpus par lots."""
        if len(texts) < self.dim:
            raise ValueError(f"La dimension LSA {self.dim} dépasse la taille du corpus {len(texts)}")
        start = time.perf_counter()
        tfidf = self.vectorizer.fit_transform(texts)
        self.svd.fit(tfidf)
        self.training_sec = time.perf_counter() - start
        self.embeddings = self.transform(texts, tfidf_matrix=tfidf)
        return self.embeddings

    def transform(self, texts: Sequence[str], tfidf_matrix: sparse.csr_matrix | None = None,
                  batch_size: int = 4096) -> np.ndarray:
        start = time.perf_counter()
        matrix = tfidf_matrix if tfidf_matrix is not None else self.vectorizer.transform(texts)
        out = np.empty((matrix.shape[0], self.dim), dtype=np.float32)
        for start_idx in range(0, matrix.shape[0], batch_size):
            end = min(start_idx + batch_size, matrix.shape[0])
            out[start_idx:end] = self.svd.transform(matrix[start_idx:end]).astype(np.float32)
        normalize(out, copy=False)
        self.encoding_sec = time.perf_counter() - start
        return out

    def encode_query(self, query: str) -> np.ndarray:
        from src.preprocessing.lemmatization import lemmatize_tokens
        from src.preprocessing.stopwords import get_stopwords
        from src.preprocessing.tokenization import tokenize

        processed = " ".join(lemmatize_tokens(tokenize(query, stopwords=get_stopwords())))
        return self.transform([processed])[0]

    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "lsa_vectorizer.pkl").open("wb") as fh:
            pickle.dump(self.vectorizer, fh)
        with (directory / "lsa_svd.pkl").open("wb") as fh:
            pickle.dump(self.svd, fh)
        if self.embeddings is not None:
            np.save(directory / "lsa_embeddings.npy", self.embeddings)
        write_json(
            {
                "dim": self.dim,
                "training_sec": self.training_sec,
                "encoding_sec": self.encoding_sec,
                "num_documents": int(self.embeddings.shape[0]) if self.embeddings is not None else 0,
            },
            directory / "lsa_meta.json",
        )

    def load(self, directory: Path | str) -> "LSAModel":
        directory = Path(directory)
        with (directory / "lsa_vectorizer.pkl").open("rb") as fh:
            self.vectorizer = pickle.load(fh)
        with (directory / "lsa_svd.pkl").open("rb") as fh:
            self.svd = pickle.load(fh)
        emb_path = directory / "lsa_embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path, mmap_mode="r")
        return self


def build_lsa(cfg: Config, texts: Sequence[str], save: bool = True) -> tuple[LSAModel, np.ndarray]:
    model = LSAModel(cfg)
    embeddings = model.fit(texts)
    if save:
        model.save(cfg.path("models_dir") / "lsa")
    logger.info(
        "LSA prêt : forme=%s, entraînement=%.2fs, encodage=%.2fs",
        embeddings.shape, model.training_sec, model.encoding_sec,
    )
    return model, embeddings
