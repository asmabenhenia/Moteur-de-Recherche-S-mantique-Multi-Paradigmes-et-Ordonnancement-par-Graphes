"""Construction du graphe de citations orienté et creux à partir des arêtes d'OGBN-Arxiv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from src.config import Config, load_config
from src.utils.file_utils import read_parquet, write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class CitationGraph:
    """Graphe de citations orienté stocké sous forme de matrices creuses CSR.

    ``adj`` vérifie ``adj[i, j] = 1`` si et seulement si l'article ``i`` cite l'article ``j``.
    Le rang circulant des articles citants vers les articles cités, la transition
    PageRank utilise ``Q = D_out^{-1} adj`` et ``Q.T @ r``.
    """

    num_nodes: int
    src: np.ndarray
    dst: np.ndarray
    adj: sparse.csr_matrix        # src -> dst (i cite j)
    in_degrees: np.ndarray
    out_degrees: np.ndarray
    invalid_references: int

    @property
    def num_edges(self) -> int:
        return int(len(self.src))


def build_citation_graph(cfg: Config | None = None) -> CitationGraph:
    """Charge ``edges.parquet``, valide les bornes des nœuds et construit l'adjacence CSR."""
    cfg = cfg or load_config()
    edges = read_parquet(cfg.path("parquet_dir") / "edges.parquet")
    features_path = cfg.path("processed_dir") / "node_features.npy"
    num_nodes = int(np.load(features_path, mmap_mode="r").shape[0]) if features_path.exists() else int(
        cfg.get("dataset.expected_nodes", 169343)
    )
    src = edges["src"].to_numpy(dtype=np.int64)
    dst = edges["dst"].to_numpy(dtype=np.int64)
    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    invalid = int((~valid).sum())
    if invalid:
        logger.warning("Suppression de %d références d'arêtes invalides", invalid)
    src, dst = src[valid], dst[valid]

    adj = sparse.csr_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)),
        shape=(num_nodes, num_nodes),
        dtype=np.float64,
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0  # graphe de citations non pondéré (choix documenté)
    out_degrees = np.asarray(adj.sum(axis=1)).ravel().astype(np.int64)
    in_degrees = np.asarray(adj.sum(axis=0)).ravel().astype(np.int64)
    graph = CitationGraph(
        num_nodes=num_nodes, src=src, dst=dst, adj=adj,
        in_degrees=in_degrees, out_degrees=out_degrees, invalid_references=invalid,
    )
    stats = {
        "num_nodes": num_nodes,
        "num_edges": graph.num_edges,
        "invalid_references_removed": invalid,
        "self_loops": int((src == dst).sum()),
        "directed": True,
        "edge_convention": "arête (src, dst) : src cite dst ; le rang circule de src vers dst",
        "dangling_nodes": int((out_degrees == 0).sum()),
        "mean_in_degree": float(in_degrees.mean()),
        "mean_out_degree": float(out_degrees.mean()),
        "max_in_degree": int(in_degrees.max()),
        "max_out_degree": int(out_degrees.max()),
        "csr_nnz": int(adj.nnz),
        "csr_memory_mb": round((adj.data.nbytes + adj.indices.nbytes + adj.indptr.nbytes) / 1e6, 2),
    }
    write_json(stats, cfg.path("processed_dir") / "graph_stats.json")
    logger.info("Graphe de citations construit : %s", stats)
    return graph


if __name__ == "__main__":
    g = build_citation_graph()
    print(f"nœuds={g.num_nodes} arêtes={g.num_edges} nœuds_pendants={(g.out_degrees == 0).sum()}")
