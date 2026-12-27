"""Sparse directed citation graph construction from OGBN-Arxiv edges."""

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
    """Directed citation graph stored as sparse CSR matrices.

    ``adj`` has ``adj[i, j] = 1`` iff paper ``i`` cites paper ``j``.
    Because rank flows from citing papers to cited papers, the PageRank
    transition uses ``Q = D_out^{-1} adj`` and ``Q.T @ r``.
    """

    num_nodes: int
    src: np.ndarray
    dst: np.ndarray
    adj: sparse.csr_matrix        # src -> dst (i cites j)
    in_degrees: np.ndarray
    out_degrees: np.ndarray
    invalid_references: int

    @property
    def num_edges(self) -> int:
        return int(len(self.src))


def build_citation_graph(cfg: Config | None = None) -> CitationGraph:
    """Load ``edges.parquet``, validate node bounds and build CSR adjacency."""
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
        logger.warning("Dropping %d invalid edge references", invalid)
    src, dst = src[valid], dst[valid]

    adj = sparse.csr_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)),
        shape=(num_nodes, num_nodes),
        dtype=np.float64,
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0  # unweighted citation graph (documented choice)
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
        "edge_convention": "edge (src, dst) means src cites dst; rank flows from src to dst",
        "dangling_nodes": int((out_degrees == 0).sum()),
        "mean_in_degree": float(in_degrees.mean()),
        "mean_out_degree": float(out_degrees.mean()),
        "max_in_degree": int(in_degrees.max()),
        "max_out_degree": int(out_degrees.max()),
        "csr_nnz": int(adj.nnz),
        "csr_memory_mb": round((adj.data.nbytes + adj.indices.nbytes + adj.indptr.nbytes) / 1e6, 2),
    }
    write_json(stats, cfg.path("processed_dir") / "graph_stats.json")
    logger.info("Citation graph built: %s", stats)
    return graph


if __name__ == "__main__":
    g = build_citation_graph()
    print(f"nodes={g.num_nodes} edges={g.num_edges} dangling={(g.out_degrees == 0).sum()}")
