"""Moteur de recherche unifié reliant plongements, FAISS, BM25, PageRank et TextRank."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.embeddings.fasttext_embeddings import FastTextDocumentEncoder
from src.embeddings.lsa import LSAModel
from src.embeddings.transformer_embeddings import TransformerEncoder
from src.embeddings.vector_index import FaissIndex
from src.graph.graph_builder import CitationGraph, build_citation_graph
from src.graph.pagerank_scratch import global_pagerank
from src.graph.personalized_pagerank import personalized_pagerank
from src.ranking.hybrid_ranking import HybridWeights, compute_hybrid_ranking
from src.text_mining.bm25 import BM25
from src.utils.file_utils import read_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

METHOD_ALIASES = {"lsa": "lsa", "fasttext": "fasttext", "transformer": "transformer", "transformers": "transformer"}
_ENGINE_CACHE: dict[tuple[str, str], "SearchEngine"] = {}


class SearchEngine:
    """Moteur de recherche avec chargement paresseux et mise en cache pour un mode (dev/full)."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.documents: pd.DataFrame | None = None
        self.keywords: pd.DataFrame | None = None
        self.bm25: BM25 | None = None
        self.graph: CitationGraph | None = None
        self.global_ranks: np.ndarray | None = None
        self._embeddings: dict[str, np.ndarray] = {}
        self._indexes: dict[str, FaissIndex] = {}
        self._encoders: dict[str, Any] = {}
        self._ppr_cache: dict[str, np.ndarray] = {}

    @property
    def parquet_dir(self) -> Path:
        return self.cfg.path("parquet_dir")

    def load_documents(self) -> pd.DataFrame:
        if self.documents is None:
            self.documents = read_parquet(self.parquet_dir / "processed_documents.parquet")
            kw_path = self.parquet_dir / "textrank_keywords.parquet"
            if kw_path.exists():
                self.keywords = read_parquet(kw_path)
            logger.info("%d documents traités chargés", len(self.documents))
        return self.documents

    def load_bm25(self) -> BM25:
        if self.bm25 is None:
            self.bm25 = BM25().load(self.cfg.path("models_dir") / "bm25")
        return self.bm25

    def load_graph(self) -> CitationGraph:
        if self.graph is None:
            self.graph = build_citation_graph(self.cfg)
        return self.graph

    def load_global_pagerank(self) -> np.ndarray:
        if self.global_ranks is None:
            path = self.cfg.path("processed_dir") / "global_pagerank.npy"
            if path.exists():
                self.global_ranks = np.load(path)
            else:
                graph = self.load_graph()
                self.global_ranks = global_pagerank(graph.adj, self.cfg).ranks
                np.save(path, self.global_ranks)
        return self.global_ranks

    def load_embeddings(self, method: str) -> np.ndarray:
        method = METHOD_ALIASES.get(method.lower(), method.lower())
        if method not in {"lsa", "fasttext", "transformer"}:
            raise ValueError(f"Méthode de plongement inconnue : {method!r}")
        if method not in self._embeddings:
            path = self.cfg.path("models_dir") / method / f"{method}_embeddings.npy"
            if not path.exists():
                raise FileNotFoundError(f"Plongements manquants pour {method} : {path}. Exécutez d'abord le pipeline de plongements.")
            self._embeddings[method] = np.load(path, mmap_mode="r")
        return self._embeddings[method]

    def load_index(self, method: str) -> FaissIndex:
        method = METHOD_ALIASES.get(method.lower(), method.lower())
        if method not in self._indexes:
            index_dir = self.cfg.path("indexes_dir") / method
            if not (index_dir / "faiss.index").exists():
                raise FileNotFoundError(f"Index FAISS manquant pour {method} : {index_dir}")
            self._indexes[method] = FaissIndex(self.cfg).load(index_dir)
        return self._indexes[method]

    def load_encoder(self, method: str):
        method = METHOD_ALIASES.get(method.lower(), method.lower())
        if method not in self._encoders:
            model_dir = self.cfg.path("models_dir") / method
            if method == "lsa":
                self._encoders[method] = LSAModel(self.cfg).load(model_dir)
            elif method == "fasttext":
                self._encoders[method] = FastTextDocumentEncoder(self.cfg).load(model_dir)
            elif method == "transformer":
                encoder = TransformerEncoder(self.cfg)
                encoder._load_model()
                self._encoders[method] = encoder
        return self._encoders[method]

    def encode_query(self, query: str, method: str) -> np.ndarray:
        encoder = self.load_encoder(method)
        return encoder.encode_query(query).astype(np.float32)

    def semantic_candidates(self, query: str, method: str, top_k: int = 2000) -> tuple[np.ndarray, np.ndarray]:
        """Récupère (node_ids, similarités cosinus) à l'aide de FAISS."""
        q_vec = self.encode_query(query, method)
        return self.load_index(method).search(q_vec, top_k=top_k)

    def exact_cosine_for_nodes(self, method: str, node_ids: Sequence[int], query_vec: np.ndarray) -> np.ndarray:
        """Calcule la similarité cosinus exacte d'un ensemble de candidats à partir des plongements mis en cache.

        Le tableau retourné a toujours exactement la longueur de ``node_ids`` et est aligné
        sur son ordre ; un ``node_id`` absent de l'index FAISS reçoit une similarité de ``0.0``
        (et non la valeur d'un autre candidat par décalage d'indice).
        """
        embeddings = self.load_embeddings(method)
        index = self.load_index(method)
        pos = {int(n): i for i, n in enumerate(index.node_ids)}
        targets = [int(n) for n in node_ids]
        out = np.zeros(len(targets), dtype=np.float32)
        pairs = [(j, pos[n]) for j, n in enumerate(targets) if n in pos]
        if pairs:
            out_idx = np.array([j for j, _ in pairs], dtype=np.int64)
            emb_idx = np.array([i for _, i in pairs], dtype=np.int64)
            qv = np.asarray(query_vec, dtype=np.float32).ravel()
            out[out_idx] = np.asarray(embeddings[emb_idx], dtype=np.float32) @ qv
        return out

    def personalized_ranks(self, query: str, method: str, top_k_seeds: int | None = None) -> np.ndarray:
        """Calcule le PageRank personnalisé spécifique à la requête à partir des germes sémantiques Top-K."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("La requête ne peut pas être vide pour calculer un PageRank personnalisé.")
        k = top_k_seeds or self.cfg.get("graph.personalization_top_k", 20)
        cache_key = f"{method}::{query.strip().lower()}::{k}"
        if cache_key not in self._ppr_cache:
            seed_ids, sims = self.semantic_candidates(query, method, top_k=k)
            weights = np.clip(sims - sims.min() + 1e-6, 1e-6, None)
            graph = self.load_graph()
            ppr = personalized_pagerank(
                graph.adj,
                seed_node_ids=seed_ids.tolist(),
                seed_weights=weights.tolist(),
                alpha=self.cfg.get("graph.personalization_alpha", 0.85),
                tol=self.cfg.get("graph.tol", 1e-6),
                max_iter=self.cfg.get("graph.max_iter", 100),
                global_ranks=self.load_global_pagerank(),
            )
            self._ppr_cache[cache_key] = ppr.result.ranks
        return self._ppr_cache[cache_key]

    def _decorate(self, df: pd.DataFrame) -> pd.DataFrame:
        docs = self.load_documents()[["node_id", "paper_id", "title", "abstract", "year", "label", "split"]]
        out = df.merge(docs, on="node_id", how="left")
        if self.keywords is not None:
            out = out.merge(
                self.keywords[["node_id", "textrank_keywords", "textrank_scores", "textrank_pmi_phrases"]],
                on="node_id", how="left",
            )
        graph = self.load_graph()
        out["in_degree"] = graph.in_degrees[out["node_id"].to_numpy(dtype=np.int64)]
        out["out_degree"] = graph.out_degrees[out["node_id"].to_numpy(dtype=np.int64)]
        return out

    def hybrid_search(
        self,
        query: str,
        method: str = "transformer",
        rank_mode: str = "global",
        lambdas: tuple[float, float, float] | HybridWeights | None = None,
        top_k: int = 10,
        candidate_pool: int | None = None,
    ) -> pd.DataFrame:
        """Exécute une recherche hybride sémantique + BM25 + PageRank (Global|Personnalisé).

        Pool de candidats = union du Top-C FAISS et du Top-C BM25 (documenté),
        reclassé avec la formule calibrée du professeur.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("La requête ne peut pas être vide.")
        method = METHOD_ALIASES.get(method.lower(), method.lower())
        pool = candidate_pool or self.cfg.get("ranking.candidate_pool", 2000)
        bm25 = self.load_bm25()
        # Un seul encodage de la requête, réutilisé pour la recherche FAISS et le cosinus exact.
        q_vec = self.encode_query(query, method)
        sem_ids, _ = self.load_index(method).search(q_vec, top_k=pool)
        bm25_top = bm25.search(query, top_k=pool)
        candidate_ids = np.unique(np.concatenate([sem_ids, bm25_top["node_id"].to_numpy(dtype=np.int64)]))
        sims = self.exact_cosine_for_nodes(method, candidate_ids, q_vec)
        bm25_map = bm25.scores_for_nodes(query, candidate_ids)
        bm25_values = np.array([float(bm25_map.get(int(n), 0.0)) for n in candidate_ids], dtype=np.float64)

        if isinstance(lambdas, HybridWeights):
            weights = lambdas
        elif lambdas is not None:
            weights = HybridWeights(*[float(x) for x in lambdas])
        else:
            weights = HybridWeights(
                self.cfg.get("ranking.lambda1", 0.45),
                self.cfg.get("ranking.lambda2", 0.35),
                self.cfg.get("ranking.lambda3", 0.20),
            )
        # Sans vecteur sémantique (norme nulle) et sans aucun terme lexical reconnu (BM25 nul partout),
        # BM25.search et FAISS ne renvoient que des positions arbitraires : retourner un ensemble vide
        # plutôt que de présenter les articles les plus cités par PageRank comme des correspondances.
        no_signal = float(np.linalg.norm(q_vec)) == 0.0 and not (bm25_values > 0.0).any()
        candidates = pd.DataFrame(
            {
                "node_id": candidate_ids if not no_signal else candidate_ids[:0],
                "semantic_similarity": sims.astype(float) if not no_signal else sims[:0].astype(float),
                "bm25_score": bm25_values if not no_signal else bm25_values[:0],
            }
        )
        if no_signal or len(candidates) == 0:
            candidates["pagerank_score"] = np.array([], dtype=np.float64)
            return self._decorate(
                compute_hybrid_ranking(
                    candidates,
                    weights=weights,
                    normalization=self.cfg.get("ranking.normalization", "minmax"),
                    log_eps=self.cfg.get("ranking.log_eps", 1e-300),
                )
            )

        ranks = self.personalized_ranks(query, method) if rank_mode == "personalized" else self.load_global_pagerank()
        candidates["pagerank_score"] = np.array([ranks[int(n)] for n in candidate_ids], dtype=np.float64)

        ranked = compute_hybrid_ranking(
            candidates,
            weights=weights,
            normalization=self.cfg.get("ranking.normalization", "minmax"),
            log_eps=self.cfg.get("ranking.log_eps", 1e-300),
        )
        return self._decorate(ranked.head(top_k))

    def get_document_details(self, node_id: int) -> dict[str, Any]:
        """Renvoie les métadonnées, les scores et les citations voisines d'un article."""
        docs = self.load_documents()
        row = docs[docs["node_id"] == int(node_id)]
        if row.empty:
            raise KeyError(f"Le document node_id={node_id} n'appartient pas au corpus actif")
        doc = row.iloc[0].to_dict()
        graph = self.load_graph()
        global_pr = self.load_global_pagerank()
        doc["pagerank_score"] = float(global_pr[int(node_id)])
        doc["in_degree"] = int(graph.in_degrees[int(node_id)])
        doc["out_degree"] = int(graph.out_degrees[int(node_id)])
        if self.keywords is not None:
            kw = self.keywords[self.keywords["node_id"] == int(node_id)]
            if not kw.empty:
                for col in ("textrank_keywords", "textrank_scores", "textrank_pmi_phrases"):
                    doc[col] = kw.iloc[0][col]
        cited_by = graph.src[graph.dst == int(node_id)][:20].tolist()
        cites = graph.dst[graph.src == int(node_id)][:20].tolist()
        titles = docs.set_index("node_id")["title"].to_dict()
        doc["cited_by"] = [(int(n), titles.get(n, "")) for n in cited_by]
        doc["cites"] = [(int(n), titles.get(n, "")) for n in cites]
        return doc


def get_engine(cfg: Config | None = None) -> SearchEngine:
    cfg = cfg or load_config()
    key = (cfg.mode, str(cfg.config_path))
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = SearchEngine(cfg)
    return _ENGINE_CACHE[key]
