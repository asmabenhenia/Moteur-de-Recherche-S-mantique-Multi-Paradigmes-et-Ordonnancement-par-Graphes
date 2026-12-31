"""Recherche BM25 (Okapi) implémentée de zéro à l'aide d'un index inversé creux.

Score pour la requête q et le document d :

    score(q, d) = sum_{t in q} qtf(t,q) * IDF(t) * [ tf(t,d) * (k1 + 1) ]
                  / [ tf(t,d) + k1 * (1 - b + b * |d| / avgdl) ]

    IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

Pour un document fixe d, la constante de normalisation
K(d) = k1 * (1 - b + b * |d| / avgdl) est partagée par tous les termes de la requête,
mais le dénominateur ``tf(t,d) + K(d)`` dépend du terme : la contribution de chaque
terme est donc calculée individuellement avant la somme, en parcourant uniquement
les entrées non nulles de la matrice TF creuse.
"""

from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import Config, load_config
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class BM25:
    """BM25 d'Okapi avec calcul de score creux exact et récupération du top-K."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0.0 <= b <= 1.0:
            raise ValueError("BM25 requiert k1 > 0 et 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.doc_lengths: np.ndarray | None = None
        self.avgdl: float = 0.0
        self.doc_freq: np.ndarray | None = None
        self.tf_matrix: sparse.csr_matrix | None = None  # forme (N_docs, V)
        self.node_ids: np.ndarray | None = None
        self.num_docs: int = 0

    def fit(
        self,
        token_lists: Sequence[Sequence[str]],
        node_ids: Sequence[int] | None = None,
    ) -> "BM25":
        """Construit le vocabulaire, la matrice TF terme-document, les longueurs des documents et l'IDF."""
        token_lists = list(token_lists)
        self.num_docs = len(token_lists)
        if self.num_docs == 0:
            raise ValueError("Impossible d'ajuster BM25 sur un corpus vide")
        self.node_ids = np.asarray(node_ids if node_ids is not None else range(self.num_docs), dtype=np.int64)

        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        doc_lengths = np.zeros(self.num_docs, dtype=np.float32)
        doc_freq = np.zeros(1, dtype=np.int32)

        for doc_idx, tokens in enumerate(token_lists):
            doc_lengths[doc_idx] = len(tokens)
            tf = Counter(tokens)
            for term, count in tf.items():
                col = vocab.setdefault(term, len(vocab))
                rows.append(doc_idx)
                cols.append(col)
                vals.append(float(count))

        self.vocab = vocab
        self.tf_matrix = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(self.num_docs, max(len(vocab), 1)),
            dtype=np.float32,
        )
        self.doc_freq = np.bincount(self.tf_matrix.indices, minlength=len(vocab)).astype(np.float32)
        self.doc_lengths = doc_lengths
        self.avgdl = float(doc_lengths.mean()) if doc_lengths.mean() > 0 else 1.0
        n = float(self.num_docs)
        self.idf = np.log(1.0 + (n - self.doc_freq + 0.5) / (self.doc_freq + 0.5)).astype(np.float32)
        logger.info(
            "BM25 ajusté : docs=%d, vocab=%d, nnz=%d, avgdl=%.2f, k1=%.2f, b=%.2f",
            self.num_docs, len(vocab), self.tf_matrix.nnz, self.avgdl, self.k1, self.b,
        )
        return self

    @staticmethod
    def preprocess_query(query: str | Iterable[str]) -> list[str]:
        """Applique la même tokenisation/lemmatisation scientifique que lors de l'indexation."""
        if isinstance(query, str):
            from src.preprocessing.lemmatization import lemmatize_tokens
            from src.preprocessing.stopwords import get_stopwords
            from src.preprocessing.tokenization import tokenize

            return lemmatize_tokens(tokenize(query, stopwords=get_stopwords()))
        return [str(t) for t in query]

    def _query_vector(self, query: str | Iterable[str]) -> tuple[list[int], np.ndarray]:
        tokens = self.preprocess_query(query)
        counts = Counter(tokens)
        idx, weights = [], []
        for term, tf in counts.items():
            if term in self.vocab:
                idx.append(self.vocab[term])
                weights.append(float(tf))
        return idx, np.asarray(weights, dtype=np.float32)

    def score_all(self, query: str | Iterable[str]) -> np.ndarray:
        """Renvoie les scores BM25 exacts de *tous* les documents sous forme de tableau float32.

        Chaque terme de la requête est évalué séparément :
        ``qtf * IDF(t) * (k1 + 1) * tf(t,d) / (tf(t,d) + K(d))``, puis les
        contributions sont additionnées sur les documents où ``tf(t,d) > 0``.
        """
        if self.tf_matrix is None or self.idf is None or self.doc_lengths is None:
            raise RuntimeError("BM25 doit être ajusté avant le calcul des scores")
        q_idx, q_tf = self._query_vector(query)
        if not q_idx:
            return np.zeros(self.num_docs, dtype=np.float32)

        # Sous-matrice creuse limitée aux colonnes de la requête : seules les
        # occurrences non nulles sont parcourues (coût O(nnz des termes requêtés)).
        sub = self.tf_matrix[:, q_idx].tocsc()
        k_doc = self.k1 * (
            1.0 - self.b + self.b * self.doc_lengths.astype(np.float64) / float(self.avgdl)
        )
        scores = np.zeros(self.num_docs, dtype=np.float64)
        for pos, col in enumerate(q_idx):
            start, end = sub.indptr[pos], sub.indptr[pos + 1]
            rows = sub.indices[start:end]
            tf = sub.data[start:end].astype(np.float64, copy=False)
            denom = tf + k_doc[rows] + 1e-12
            scores[rows] += (
                (self.k1 + 1.0)
                * float(q_tf[pos])
                * float(self.idf[col])
                * tf
                / denom
            )
        return scores.astype(np.float32)

    def scores_for_nodes(self, query: str | Iterable[str], node_ids: Iterable[int]) -> dict[int, float]:
        """Calcule les scores d'un ensemble précis d'identifiants de nœuds candidats (pour le reclassement hybride)."""
        if self.node_ids is None:
            raise RuntimeError("BM25 doit être ajusté avant le calcul des scores")
        all_scores = self.score_all(query)
        wanted = list(node_ids)
        id_to_row = {int(n): i for i, n in enumerate(self.node_ids)}
        return {int(n): float(all_scores[id_to_row[int(n)]]) for n in wanted if int(n) in id_to_row}

    def search(self, query: str | Iterable[str], top_k: int = 10) -> pd.DataFrame:
        scores = self.score_all(query)
        k = min(top_k, self.num_docs)
        if k == 0:
            return pd.DataFrame(columns=["node_id", "bm25_score"])
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]
        return pd.DataFrame(
            {"node_id": self.node_ids[top], "bm25_score": scores[top].astype(float)}
        ).reset_index(drop=True)

    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_tf.npz", self.tf_matrix)
        with (directory / "bm25_meta.pkl").open("wb") as fh:
            pickle.dump(
                {
                    "vocab": self.vocab,
                    "idf": self.idf,
                    "doc_lengths": self.doc_lengths,
                    "avgdl": self.avgdl,
                    "doc_freq": self.doc_freq,
                    "node_ids": self.node_ids,
                    "num_docs": self.num_docs,
                    "k1": self.k1,
                    "b": self.b,
                },
                fh,
            )

    def load(self, directory: Path | str) -> "BM25":
        directory = Path(directory)
        self.tf_matrix = sparse.load_npz(directory / "bm25_tf.npz").tocsr()
        with (directory / "bm25_meta.pkl").open("rb") as fh:
            meta = pickle.load(fh)
        for key in ("vocab", "idf", "doc_lengths", "avgdl", "doc_freq", "node_ids", "num_docs", "k1", "b"):
            setattr(self, key, meta[key])
        return self


def build_bm25(cfg: Config, token_lists: Sequence[Sequence[str]], node_ids: Sequence[int], save: bool = True) -> BM25:
    model = BM25(k1=cfg.get("bm25.k1", 1.5), b=cfg.get("bm25.b", 0.75))
    model.fit(token_lists, node_ids)
    if save:
        model.save(cfg.path("models_dir") / "bm25")
    return model
