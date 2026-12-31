"""FastText Gensim spécifique au domaine, entraîné sur le corpus scientifique prétraité.

Les vecteurs de documents sont des moyennes pondérées par l'IDF des vecteurs de
tokens (y compris les vecteurs hors vocabulaire (OOV) dérivés des sous-mots fournis
par FastText) et normalisés selon la norme L2.
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.preprocessing import normalize

from src.config import Config, load_config
from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.tokenization import tokenize
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class FastTextDocumentEncoder:
    """Entraîne Gensim FastText et agrège les vecteurs de tokens en vecteurs de documents."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.dim = int(self.cfg.get("fasttext.vector_size", 300))
        self.model = None
        self.idf: dict[str, float] = {}
        self.embeddings: np.ndarray | None = None
        self.training_sec = 0.0
        self.encoding_sec = 0.0

    @staticmethod
    def _compute_idf(token_lists: Sequence[Sequence[str]]) -> dict[str, float]:
        import math

        n = len(token_lists)
        df: Counter[str] = Counter()
        for toks in token_lists:
            df.update(set(toks))
        return {term: math.log((n + 1.0) / (count + 1.0)) + 1.0 for term, count in df.items()}

    def fit(self, token_lists: Sequence[Sequence[str]]) -> np.ndarray:
        from gensim.models import FastText

        sentences = [list(toks) for toks in token_lists if len(toks) > 0]
        if len(sentences) < 50:
            raise ValueError("L'entraînement de FastText requiert au moins 50 documents non vides")
        self.idf = self._compute_idf(sentences)
        start = time.perf_counter()
        self.model = FastText(
            sentences=sentences,
            vector_size=self.dim,
            window=int(self.cfg.get("fasttext.window", 5)),
            min_count=int(self.cfg.get("fasttext.min_count", 2)),
            epochs=int(self.cfg.get("fasttext.epochs", 5)),
            workers=int(self.cfg.get("fasttext.workers", 4)),
            min_n=int(self.cfg.get("fasttext.min_n", 3)),
            max_n=int(self.cfg.get("fasttext.max_n", 6)),
            seed=int(self.cfg.get("fasttext.seed", 42)),
        )
        self.training_sec = time.perf_counter() - start
        self.embeddings = self.encode_corpus(token_lists)
        logger.info(
            "FastText entraîné : vocab=%d, dim=%d, entraînement=%.2fs, encodage=%.2fs",
            len(self.model.wv), self.dim, self.training_sec, self.encoding_sec,
        )
        return self.embeddings

    def encode_tokens(self, tokens: Sequence[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Le modèle FastText doit être ajusté ou chargé avant utilisation")
        vec = np.zeros(self.dim, dtype=np.float32)
        wv = self.model.wv
        total_weight = 0.0
        for tok in tokens:
            try:
                token_vec = wv[tok]
            except KeyError:
                continue
            weight = float(self.idf.get(tok, 1.0))
            vec += weight * token_vec.astype(np.float32)
            total_weight += weight
        if total_weight > 0:
            vec /= total_weight
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def encode_query(self, query: str) -> np.ndarray:
        from src.preprocessing.stopwords import get_stopwords

        tokens = lemmatize_tokens(tokenize(query, stopwords=get_stopwords()))
        return self.encode_tokens(tokens)

    def encode_corpus(self, token_lists: Sequence[Sequence[str]], batch_size: int = 8192) -> np.ndarray:
        start = time.perf_counter()
        out = np.empty((len(token_lists), self.dim), dtype=np.float32)
        for idx in range(0, len(token_lists), batch_size):
            end = min(idx + batch_size, len(token_lists))
            for j in range(idx, end):
                out[j] = self.encode_tokens(token_lists[j])
        normalize(out, copy=False)
        self.encoding_sec = time.perf_counter() - start
        return out

    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(str(directory / "fasttext_gensim.model"))
        with (directory / "fasttext_idf.pkl").open("wb") as fh:
            pickle.dump(self.idf, fh)
        if self.embeddings is not None:
            np.save(directory / "fasttext_embeddings.npy", self.embeddings)
        write_json(
            {
                "dim": self.dim,
                "vocab_size": len(self.model.wv),
                "training_sec": self.training_sec,
                "encoding_sec": self.encoding_sec,
                "num_documents": int(self.embeddings.shape[0]) if self.embeddings is not None else 0,
                "idf_weighted_aggregation": True,
            },
            directory / "fasttext_meta.json",
        )

    def load(self, directory: Path | str) -> "FastTextDocumentEncoder":
        from gensim.models import FastText

        directory = Path(directory)
        self.model = FastText.load(str(directory / "fasttext_gensim.model"))
        with (directory / "fasttext_idf.pkl").open("rb") as fh:
            self.idf = pickle.load(fh)
        emb_path = directory / "fasttext_embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path, mmap_mode="r")
        return self


def build_fasttext(cfg: Config, token_lists: Sequence[Sequence[str]], save: bool = True):
    encoder = FastTextDocumentEncoder(cfg)
    embeddings = encoder.fit(token_lists)
    if save:
        encoder.save(cfg.path("models_dir") / "fasttext")
    return encoder, embeddings
