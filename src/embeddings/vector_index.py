"""FAISS vector index supporting exact (Flat), HNSW and IVF-PQ indexes.

Because all embeddings are L2-normalised, inner-product search is equivalent
to cosine similarity. ``node_ids`` maps FAISS internal positions back to
official OGBN-Arxiv graph node IDs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import Config, load_config
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class FaissIndex:
    """Wrapper around FAISS with persisted node-ID alignment."""

    def __init__(self, cfg: Config | None = None, index_type: str | None = None):
        self.cfg = cfg or load_config()
        self.index_type = index_type or self._default_index_type()
        self.index = None
        self.node_ids: np.ndarray | None = None
        self.dim: int = 0
        self.trained: bool = False

    def _default_index_type(self) -> str:
        return self.cfg.get("faiss.full_index_type", "HNSW32") if self.cfg.is_full else self.cfg.get(
            "faiss.dev_index_type", "Flat"
        )

    @staticmethod
    def cosine_search(embeddings: np.ndarray, query_vec: np.ndarray, top_k: int):
        """Exact cosine search without FAISS (unit test reference implementation)."""
        sims = embeddings @ query_vec.astype(np.float32)
        k = min(top_k, len(sims))
        top = np.argpartition(sims, -k)[-k:]
        top = top[np.argsort(sims[top])[::-1]]
        return top, sims[top]

    def _make_index(self, dim: int):
        import faiss

        if self.index_type == "Flat":
            return faiss.IndexFlatIP(dim)
        if self.index_type == "HNSW32":
            index = faiss.IndexHNSWFlat(dim, int(self.cfg.get("faiss.hnsw_m", 32)))
            index.hnsw.efConstruction = int(self.cfg.get("faiss.hnsw_ef_construction", 200))
            index.hnsw.efSearch = int(self.cfg.get("faiss.hnsw_ef_search", 128))
            return index
        if self.index_type == "IVFPQ":
            nlist = int(self.cfg.get("faiss.ivf_nlist", 256))
            m = int(self.cfg.get("faiss.ivf_m", 16))
            nbits = int(self.cfg.get("faiss.ivf_nbits", 8))
            if dim % m != 0:
                raise ValueError(f"IVFPQ requires dim ({dim}) divisible by m ({m})")
            quantizer = faiss.IndexFlatIP(dim)
            return faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
        raise ValueError(f"Unsupported FAISS index_type: {self.index_type!r}")

    def build(self, embeddings: np.ndarray, node_ids: Sequence[int]) -> "FaissIndex":
        import faiss

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D array")
        self.dim = embeddings.shape[1]
        self.node_ids = np.asarray(list(node_ids), dtype=np.int64)
        if len(self.node_ids) != embeddings.shape[0]:
            raise ValueError("node_ids length must match embeddings rows")

        # IVF-PQ requires enough training points; fall back to HNSW/Flat on tiny corpora.
        requested = self.index_type
        if requested == "IVFPQ" and embeddings.shape[0] < max(1024, int(self.cfg.get("faiss.ivf_nlist", 256)) * 4):
            logger.warning(
                "IVFPQ requires >= %d training vectors; only %d available. Using HNSW32 instead.",
                max(1024, int(self.cfg.get("faiss.ivf_nlist", 256)) * 4), embeddings.shape[0],
            )
            self.index_type = "HNSW32"

        self.index = self._make_index(self.dim)
        if self.index_type == "IVFPQ":
            nlist = int(self.cfg.get("faiss.ivf_nlist", 256))
            train_n = min(embeddings.shape[0], max(nlist * 40, 50_000))
            rng = np.random.default_rng(self.cfg.get("project.random_seed", 42))
            train_idx = rng.choice(embeddings.shape[0], size=train_n, replace=False)
            self.index.train(np.ascontiguousarray(embeddings[train_idx]))
            self.trained = True
            self.index.add(embeddings)
        elif self.index_type == "HNSW32":
            self.index.add(embeddings)
            self.trained = True
        else:
            self.index.add(embeddings)
            self.trained = True
        logger.info("FAISS %s index built: %d vectors x %d dims", self.index_type, embeddings.shape[0], self.dim)
        return self

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None or self.node_ids is None:
            raise RuntimeError("Index must be built or loaded before search")
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self.dim}")
        k = min(top_k, len(self.node_ids))
        scores, positions = self.index.search(q, k)
        valid = positions[0] >= 0
        return self.node_ids[positions[0][valid]], scores[0][valid]

    def save(self, directory: Path | str) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        np.save(directory / "node_ids.npy", self.node_ids)
        write_json(
            {"index_type": self.index_type, "dim": self.dim, "num_vectors": int(len(self.node_ids)), "metric": "IP (cosine on L2-normalised vectors)"},
            directory / "index_meta.json",
        )

    def load(self, directory: Path | str) -> "FaissIndex":
        import faiss

        directory = Path(directory)
        self.index = faiss.read_index(str(directory / "faiss.index"))
        self.node_ids = np.load(directory / "node_ids.npy")
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        self.index_type = meta["index_type"]
        self.dim = int(meta["dim"])
        self.trained = True
        return self

    def size_bytes(self, directory: Path | str | None = None) -> int:
        import faiss

        directory = Path(directory) if directory else None
        if directory is not None and (directory / "faiss.index").exists():
            return sum(f.stat().st_size for f in (directory / "faiss.index", directory / "node_ids.npy"))
        if self.index is None:
            return 0
        # Exact byte size via temporary serialization-free estimate for in-memory index
        return int(self.index.ntotal * self.dim * 4) + int(len(self.node_ids) * 8)
