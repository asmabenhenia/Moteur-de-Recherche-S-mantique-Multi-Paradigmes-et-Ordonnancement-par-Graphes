"""Encodage par lots du corpus et des requêtes avec Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import Config, load_config
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger
from src.utils.torch_compat import ensure_torch_loaded

logger = get_logger(__name__)

# Préchargement de torch avant tout import éventuel de sklearn/nltk/OGB (Windows WinError 1114).
ensure_torch_loaded()


class TransformerEncoder:
    """Encodeur dense de phrases utilisant un modèle SentenceTransformer configurable."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.model_name = self.cfg.get("transformer.model_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.batch_size = int(self.cfg.get("transformer.batch_size", 64))
        self.device = self.cfg.get("transformer.device", "auto")
        self.model = None
        self.embeddings: np.ndarray | None = None
        self.dim: int = 0
        self.training_sec = 0.0   # aucun entraînement : modèle préentraîné
        self.encoding_sec = 0.0

    def _load_model(self) -> None:
        if self.model is None:
            torch = ensure_torch_loaded()
            from sentence_transformers import SentenceTransformer

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = SentenceTransformer(self.model_name, device=device)
            max_seq_length = int(self.cfg.get("transformer.max_seq_length", 256))
            if hasattr(self.model, "max_seq_length"):
                self.model.max_seq_length = max_seq_length
            self.dim = int(self.model.get_sentence_embedding_dimension())
            logger.info("Modèle SentenceTransformer %s chargé (dim=%d, périphérique=%s)", self.model_name, self.dim, device)

    def encode_corpus(self, texts: Sequence[str], chunk_size: int = 8192) -> np.ndarray:
        """Encode les textes par tranches et lots de taille bornée ; les vecteurs sont normalisés selon la norme L2."""
        self._load_model()
        start = time.perf_counter()
        all_vecs: list[np.ndarray] = []
        for chunk_start in range(0, len(texts), chunk_size):
            chunk = list(texts[chunk_start : chunk_start + chunk_size])
            vecs = self.model.encode(
                chunk,
                batch_size=self.batch_size,
                normalize_embeddings=self.cfg.get("transformer.normalize_embeddings", True),
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            all_vecs.append(np.asarray(vecs, dtype=np.float32))
        self.embeddings = np.vstack(all_vecs).astype(np.float32)
        self.encoding_sec = time.perf_counter() - start
        logger.info("%d textes encodés en %.2fs", len(texts), self.encoding_sec)
        return self.embeddings

    def encode_query(self, query: str) -> np.ndarray:
        self._load_model()
        vec = self.model.encode(
            [query],
            normalize_embeddings=self.cfg.get("transformer.normalize_embeddings", True),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)[0]

    def save(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.embeddings is not None:
            np.save(directory / "transformer_embeddings.npy", self.embeddings)
        write_json(
            {
                "model_name": self.model_name,
                "dim": self.dim,
                "encoding_sec": self.encoding_sec,
                "training_sec": 0.0,
                "num_documents": int(self.embeddings.shape[0]) if self.embeddings is not None else 0,
                "batch_size": self.batch_size,
            },
            directory / "transformer_meta.json",
        )


def build_transformer(cfg: Config, texts: Sequence[str], save: bool = True):
    encoder = TransformerEncoder(cfg)
    embeddings = encoder.encode_corpus(texts)
    if save:
        encoder.save(cfg.path("models_dir") / "transformer")
    return encoder, embeddings
