"""Vectorisation TF-IDF des documents et des requêtes (matrices creuses scikit-learn)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import Config, load_config
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class TfidfModel:
    """Modèle TF-IDF creux avec vectorisation documents/requêtes et extraction de mots-clés."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z][a-z0-9\-]{1,}\b",
            max_features=self.cfg.get("lsa.max_features", 120000),
            min_df=self.cfg.get("lsa.min_df", 2),
            max_df=self.cfg.get("lsa.max_df", 0.95),
            ngram_range=tuple(self.cfg.get("preprocessing.ngram_range", [1, 2])),
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.matrix: sparse.csr_matrix | None = None

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        self.matrix = self.vectorizer.fit_transform(texts).tocsr()
        logger.info("Matrice TF-IDF : %s, vocabulaire=%d", self.matrix.shape, len(self.vocabulary))
        return self.matrix

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(texts).tocsr()

    def vectorize_query(self, query: str) -> sparse.csr_matrix:
        return self.transform([query])

    @property
    def vocabulary(self) -> dict[str, int]:
        return self.vectorizer.vocabulary_

    def top_keywords(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Renvoie les termes TF-IDF aux poids les plus élevés d'un document unique."""
        vec = self.transform([text])
        return self._top_terms_from_row(vec, top_k)

    def _top_terms_from_row(self, row: sparse.csr_matrix, top_k: int) -> list[tuple[str, float]]:
        if row.nnz == 0:
            return []
        indices = row.indices
        values = row.data
        k = min(top_k, len(values))
        top_idx = np.argpartition(values, -k)[-k:]
        top_idx = top_idx[np.argsort(values[top_idx])[::-1]]
        inverse = {idx: term for term, idx in self.vocabulary.items()}
        return [(inverse[int(indices[i])], round(float(values[i]), 5)) for i in top_idx]

    def keywords_for_corpus(
        self, texts: Sequence[str], node_ids: Sequence[int], top_k: int = 5
    ) -> pd.DataFrame:
        """Calcule les top-k mots-clés TF-IDF pour chaque document, par lots."""
        matrix = self.matrix if len(texts) == (self.matrix.shape[0] if self.matrix is not None else -1) else self.transform(texts)
        inverse = {idx: term for term, idx in self.vocabulary.items()}
        records = []
        batch = 4096
        for start in range(0, matrix.shape[0], batch):
            chunk = matrix[start : start + batch]
            for offset in range(chunk.shape[0]):
                row = chunk[offset]
                if row.nnz == 0:
                    records.append((int(node_ids[start + offset]), [], []))
                    continue
                k = min(top_k, row.nnz)
                top = np.argpartition(row.data, -k)[-k:]
                top = top[np.argsort(row.data[top])[::-1]]
                records.append(
                    (
                        int(node_ids[start + offset]),
                        [inverse[int(row.indices[i])] for i in top],
                        [round(float(row.data[i]), 5) for i in top],
                    )
                )
        return pd.DataFrame(records, columns=["node_id", "tfidf_keywords", "tfidf_scores"])

    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "tfidf_vectorizer.pkl").open("wb") as fh:
            pickle.dump(self.vectorizer, fh)
        if self.matrix is not None:
            sparse.save_npz(directory / "tfidf_matrix.npz", self.matrix)

    def load(self, directory: Path | str) -> "TfidfModel":
        directory = Path(directory)
        with (directory / "tfidf_vectorizer.pkl").open("rb") as fh:
            self.vectorizer = pickle.load(fh)
        matrix_path = directory / "tfidf_matrix.npz"
        self.matrix = sparse.load_npz(matrix_path).tocsr() if matrix_path.exists() else None
        return self


def build_tfidf(cfg: Config, texts: Sequence[str], save: bool = True) -> TfidfModel:
    model = TfidfModel(cfg)
    model.fit_transform(texts)
    if save:
        model.save(cfg.path("models_dir") / "tfidf")
    return model
