"""Index vectoriel FAISS prenant en charge les index exacts (Flat), HNSW et IVF-PQ.

Tous les plongements étant normalisés selon la norme L2, la recherche par produit
interne équivaut à une similarité cosinus. ``node_ids`` associe les positions
internes de FAISS aux identifiants officiels des nœuds du graphe OGBN-Arxiv.

Les paramètres IVF-PQ sont adaptés automatiquement à la dimension des plongements
(``dim % m == 0``) et au nombre de vecteurs disponibles (entraînement kmeans avec
au moins 39 points par centroïde) ; aucun repli silencieux n'est effectué sans
journalisation et sans trace dans les métadonnées sauvegardées.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import Config, load_config
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Avertissements SWIG émis à l'import de faiss-cpu, sans incidence fonctionnelle.
_SWIG_DEPRECATIONS = (
    "builtin type SwigPyPacked has no __module__ attribute",
    "builtin type SwigPyObject has no __module__ attribute",
    "builtin type swigvarlink has no __module__ attribute",
)
_IVF_POINTS_PER_CENTROID = 39  # recommandation FAISS pour l'entraînement kmeans des listes inversées


def _import_faiss():
    """Importe FAISS en masquant uniquement les avertissements SWIG connus à l'import."""
    with warnings.catch_warnings():
        for message in _SWIG_DEPRECATIONS:
            warnings.filterwarnings("ignore", message=re.escape(message), category=DeprecationWarning)
        import faiss

    return faiss


class FaissIndex:
    """Enveloppe autour de FAISS avec alignement persistant des identifiants de nœuds."""

    def __init__(self, cfg: Config | None = None, index_type: str | None = None):
        self.cfg = cfg or load_config()
        self.index_type = index_type or self._default_index_type()
        self.requested_index_type: str = self.index_type
        self.fallback_reason: str | None = None
        self.index_params: dict = {}
        self.index = None
        self.node_ids: np.ndarray | None = None
        self.dim: int = 0
        self.trained: bool = False
        self.non_normalized: bool = False

    def _default_index_type(self) -> str:
        return self.cfg.get("faiss.full_index_type", "HNSW32") if self.cfg.is_full else self.cfg.get(
            "faiss.dev_index_type", "Flat"
        )

    @staticmethod
    def cosine_search(embeddings: np.ndarray, query_vec: np.ndarray, top_k: int):
        """Recherche cosinus exacte sans FAISS (implémentation de référence pour les tests unitaires)."""
        sims = embeddings @ query_vec.astype(np.float32)
        k = min(top_k, len(sims))
        top = np.argpartition(sims, -k)[-k:]
        top = top[np.argsort(sims[top])[::-1]]
        return top, sims[top]

    @staticmethod
    def resolve_ivfpq_params(dim: int, n_vectors: int, cfg: Config | None = None) -> dict[str, int]:
        """Détermine des paramètres IVF-PQ valides pour ``dim`` et ``n_vectors``.

        ``m`` est le diviseur de ``dim`` (≤ 64) le plus proche de ``faiss.ivf_m``,
        ``nlist`` est plafonné pour garantir ≥ 39 vecteurs d'entraînement par
        centroïde, et ``nprobe`` est borné par ``nlist``.
        """
        cfg = cfg or load_config()
        nbits = int(cfg.get("faiss.ivf_nbits", 8))
        if not 1 <= nbits <= 16:
            raise ValueError(f"faiss.ivf_nbits doit être compris entre 1 et 16 (reçu {nbits})")
        requested_m = int(cfg.get("faiss.ivf_m", 16))
        if requested_m <= 0:
            raise ValueError(f"faiss.ivf_m doit être positif (reçu {requested_m})")
        target_nlist = int(cfg.get("faiss.ivf_nlist", 256))
        if target_nlist <= 0:
            raise ValueError(f"faiss.ivf_nlist doit être positif (reçu {target_nlist})")

        divisors = [candidate for candidate in range(1, min(dim, 64) + 1) if dim % candidate == 0]
        if not divisors:
            raise ValueError(f"Aucun m valide (1..64) ne divise la dimension {dim}")
        m = min(divisors, key=lambda candidate: (abs(candidate - requested_m), -candidate))

        # FAISS recommande ~39 points par centroïde, à la fois pour les listes IVF
        # et pour chaque codebook PQ (2^nbits centroïdes : 9984 points pour nbits=8).
        min_train_vectors = max(2 ** nbits * _IVF_POINTS_PER_CENTROID, _IVF_POINTS_PER_CENTROID)
        nlist = max(1, min(target_nlist, n_vectors // _IVF_POINTS_PER_CENTROID))
        nprobe = max(1, min(int(cfg.get("faiss.ivf_nprobe", 16)), nlist))
        train_size = min(n_vectors, max(nlist * 40, min_train_vectors))
        return {
            "m": m,
            "nlist": nlist,
            "nprobe": nprobe,
            "nbits": nbits,
            "train_size": train_size,
            "min_vectors": min_train_vectors,
        }

    def _make_index(self, dim: int, ivfpq_params: dict[str, int] | None = None):
        faiss = _import_faiss()

        if self.index_type == "Flat":
            self.index_params = {"metric": "IP"}
            return faiss.IndexFlatIP(dim)
        if self.index_type == "HNSW32":
            m_hnsw = int(self.cfg.get("faiss.hnsw_m", 32))
            ef_construction = int(self.cfg.get("faiss.hnsw_ef_construction", 200))
            ef_search = int(self.cfg.get("faiss.hnsw_ef_search", 128))
            if m_hnsw <= 0 or ef_construction <= 0 or ef_search <= 0:
                raise ValueError("Les paramètres HNSW doivent être strictement positifs")
            index = faiss.IndexHNSWFlat(dim, m_hnsw, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = ef_construction
            index.hnsw.efSearch = ef_search
            self.index_params = {
                "M": m_hnsw,
                "efConstruction": ef_construction,
                "efSearch": ef_search,
            }
            return index
        if self.index_type == "IVFPQ":
            params = ivfpq_params or self.resolve_ivfpq_params(dim, 0)
            if dim % params["m"] != 0:
                raise ValueError(f"IVFPQ exige que dim ({dim}) soit divisible par m ({params['m']})")
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFPQ(
                quantizer, dim, params["nlist"], params["m"], params["nbits"], faiss.METRIC_INNER_PRODUCT
            )
            index.nprobe = params["nprobe"]
            self.index_params = {k: v for k, v in params.items() if k != "min_vectors"}
            return index
        raise ValueError(f"Type d'index FAISS non pris en charge : {self.index_type!r}")

    def build(self, embeddings: np.ndarray, node_ids: Sequence[int]) -> "FaissIndex":
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("embeddings doit être un tableau à deux dimensions")
        self.dim = embeddings.shape[1]
        n_vectors = embeddings.shape[0]
        self.node_ids = np.asarray(list(node_ids), dtype=np.int64)
        if len(self.node_ids) != n_vectors:
            raise ValueError("La longueur de node_ids doit correspondre au nombre de lignes de embeddings")

        self.requested_index_type = self.index_type
        self.fallback_reason = None
        self.index_params = {}
        self.trained = False

        norms = np.linalg.norm(embeddings, axis=1)
        self.non_normalized = bool(n_vectors and (norms.min() < 1.0 - 1e-3 or norms.max() > 1.0 + 1e-3))
        if self.non_normalized:
            logger.warning(
                "Vecteurs non normalisés L2 (normes [%.4f, %.4f]) : le produit scalaire n'est pas une similarité cosinus exacte",
                float(norms.min()), float(norms.max()),
            )

        ivfpq_params = (
            self.resolve_ivfpq_params(self.dim, n_vectors, self.cfg) if self.index_type == "IVFPQ" else None
        )
        # IVF-PQ nécessite un volume minimal de vecteurs pour l'entraînement ; repli
        # explicite vers HNSW32 sur les petits corpus, tracé dans les métadonnées.
        if self.index_type == "IVFPQ" and n_vectors < ivfpq_params["min_vectors"]:
            self.fallback_reason = (
                f"IVFPQ requiert >= {ivfpq_params['min_vectors']} vecteurs d'entraînement ; "
                f"{n_vectors} disponibles"
            )
            logger.warning("%s. Utilisation de HNSW32 à la place.", self.fallback_reason)
            self.index_type = "HNSW32"
            ivfpq_params = None

        self.index = self._make_index(self.dim, ivfpq_params)
        if self.index_type == "IVFPQ":
            rng = np.random.default_rng(self.cfg.get("project.random_seed", 42))
            train_n = ivfpq_params["train_size"]
            train_idx = rng.choice(n_vectors, size=train_n, replace=False)
            self.index.train(np.ascontiguousarray(embeddings[train_idx]))
            self.index_params["train_size_used"] = train_n
        self.index.add(embeddings)
        self.trained = True
        logger.info(
            "Index FAISS %s construit : %d vecteurs x %d dimensions, paramètres=%s",
            self.index_type, n_vectors, self.dim, self.index_params,
        )
        return self

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None or self.node_ids is None:
            raise RuntimeError("L'index doit être construit ou chargé avant la recherche")
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        if q.shape[1] != self.dim:
            raise ValueError(f"Dimension de la requête {q.shape[1]} != dimension de l'index {self.dim}")
        k = min(top_k, len(self.node_ids))
        scores, positions = self.index.search(q, k)
        valid = positions[0] >= 0
        return self.node_ids[positions[0][valid]], scores[0][valid]

    def save(self, directory: Path | str) -> None:
        faiss = _import_faiss()

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        np.save(directory / "node_ids.npy", self.node_ids)
        write_json(
            {
                "index_type": self.index_type,
                "requested_index_type": self.requested_index_type,
                "fallback_reason": self.fallback_reason,
                "index_params": self.index_params,
                "non_normalized": self.non_normalized,
                "dim": self.dim,
                "num_vectors": int(len(self.node_ids)),
                "metric": "IP (cosine on L2-normalised vectors)",
            },
            directory / "index_meta.json",
        )

    def load(self, directory: Path | str) -> "FaissIndex":
        faiss = _import_faiss()

        directory = Path(directory)
        self.index = faiss.read_index(str(directory / "faiss.index"))
        self.node_ids = np.load(directory / "node_ids.npy")
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        self.index_type = meta["index_type"]
        self.requested_index_type = meta.get("requested_index_type", self.index_type)
        self.fallback_reason = meta.get("fallback_reason")
        self.index_params = meta.get("index_params", {})
        self.non_normalized = bool(meta.get("non_normalized", False))
        self.dim = int(meta["dim"])
        self.trained = True
        # Les paramètres de recherche (efSearch / nprobe) ne sont pas tous restaurés
        # par faiss.read_index : on réapplique explicitement ceux de l'entraînement.
        if self.index_type == "HNSW32" and "efSearch" in self.index_params:
            self.index.hnsw.efSearch = int(self.index_params["efSearch"])
        elif self.index_type == "IVFPQ" and "nprobe" in self.index_params:
            self.index.nprobe = int(self.index_params["nprobe"])
        return self

    def size_bytes(self, directory: Path | str | None = None) -> int:
        """Taille réelle sur disque si ``directory`` est fourni, sinon estimation en mémoire."""
        directory = Path(directory) if directory else None
        if directory is not None and (directory / "faiss.index").exists():
            return sum(f.stat().st_size for f in (directory / "faiss.index", directory / "node_ids.npy"))
        if self.index is None:
            return 0
        ntotal = int(self.index.ntotal)
        ids_bytes = int(len(self.node_ids) * 8)
        if self.index_type == "HNSW32":
            m_hnsw = int(self.index_params.get("M", 32))
            return ntotal * (self.dim * 4 + m_hnsw * 2 * 4) + ids_bytes
        if self.index_type == "IVFPQ":
            m = int(self.index_params.get("m", 0))
            nbits = int(self.index_params.get("nbits", 8))
            nlist = int(self.index_params.get("nlist", 0))
            return ntotal * (int(np.ceil(m * nbits / 8)) + 8) + nlist * self.dim * 4 + ids_bytes
        return ntotal * self.dim * 4 + ids_bytes
