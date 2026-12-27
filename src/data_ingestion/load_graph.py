"""Load the official OGBN-Arxiv graph and its node-index -> paper-ID mapping.

Edge-direction convention (OGBN-Arxiv): an edge ``(src, dst)`` in ``edge_index``
means that paper ``src`` cites paper ``dst``. PageRank is therefore computed on
the reversed/citing direction (see ``src/graph/graph_builder.py`` for the exact
column-stochastic transition matrix and rationale).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401 - Windows DLL-order workaround: must precede ogb.nodeproppred

from ogb.nodeproppred import NodePropPredDataset

from src.config import Config, load_config
from src.utils.logging_config import get_logger
from src.utils.torch_compat import ogb_torch_load_compat

logger = get_logger(__name__)


@dataclass
class GraphData:
    """In-memory representation of the OGBN-Arxiv graph."""

    num_nodes: int
    edge_index: np.ndarray          # shape (2, E), int64, [src, dst]; src cites dst
    node_feat: np.ndarray           # shape (N, 128), float32
    node_year: np.ndarray           # shape (N, 1) or (N,), int
    labels: np.ndarray              # shape (N, 1) or (N,), int
    split: dict[str, np.ndarray]
    mapping: pd.DataFrame           # columns: node_id (int), paper_id (str)


def find_mapping_file(raw_dir: Path) -> Path | None:
    """Locate the official node-index-to-paper-ID mapping shipped in arxiv.zip."""
    candidates = sorted(raw_dir.rglob("*nodeidx2paperid*"))
    return candidates[0] if candidates else None


def load_node_mapping(raw_dir: Path) -> pd.DataFrame:
    """Parse ``nodeidx2paperid.csv.gz`` into canonical ``node_id, paper_id`` columns.

    The file is inspected rather than assumed: headers vary between releases
    (e.g. ``node idx,paper id`` or ``,node idx,paper id``).
    """
    path = find_mapping_file(raw_dir)
    if path is None:
        raise FileNotFoundError(f"No nodeidx2paperid mapping found under {raw_dir}")
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    node_col = next((c for c in df.columns if "node" in c), None)
    paper_col = next((c for c in df.columns if "paper" in c), None)
    if node_col is None or paper_col is None:
        raise ValueError(f"Unrecognised mapping schema in {path}: {df.columns.tolist()}")
    mapping = pd.DataFrame(
        {
            "node_id": pd.to_numeric(df[node_col], errors="raise").astype("int64"),
            "paper_id": df[paper_col].astype(str).str.strip(),
        }
    )
    if mapping["node_id"].duplicated().any():
        raise ValueError("Duplicate node_id in official mapping")
    if mapping["paper_id"].duplicated().any():
        raise ValueError("Duplicate paper_id in official mapping")
    logger.info("Loaded node mapping from %s: %d rows, columns=%s", path.name, len(mapping), df.columns.tolist())
    return mapping.sort_values("node_id").reset_index(drop=True)


def load_graph(cfg: Config | None = None, graph_dir: Path | None = None) -> GraphData:
    """Load OGBN-Arxiv through ``NodePropPredDataset`` plus the official ID map."""
    cfg = cfg or load_config()
    raw_root = cfg.path("raw_dir")
    dataset_dir = graph_dir or (raw_root / "ogbn_arxiv")
    if not (dataset_dir / "processed" / "data_processed").exists():
        raise FileNotFoundError(
            f"OGB processed graph missing at {dataset_dir}; run src.data_ingestion.download_dataset first"
        )
    with ogb_torch_load_compat():
        dataset = NodePropPredDataset(name=cfg.get("dataset.ogb_name", "ogbn-arxiv"), root=str(raw_root))
    graph, labels = dataset[0]
    edge_index = np.asarray(graph["edge_index"], dtype=np.int64)
    node_feat = np.asarray(graph["node_feat"], dtype=np.float32)
    node_year = np.asarray(graph["node_year"]).reshape(-1)
    labels_arr = np.asarray(labels).reshape(-1)
    split = {k: np.asarray(v, dtype=np.int64) for k, v in dataset.get_idx_split().items()}
    mapping = load_node_mapping(raw_root)
    num_nodes = int(graph["num_nodes"])

    if edge_index.shape[0] != 2:
        raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")
    if node_feat.shape[0] != num_nodes or mapping["node_id"].max() >= num_nodes:
        raise ValueError("Graph node count inconsistent with node features / mapping")

    logger.info(
        "Loaded OGBN-Arxiv: nodes=%d, edges=%d, features=%s, mapping=%d",
        num_nodes, edge_index.shape[1], node_feat.shape, len(mapping),
    )
    return GraphData(
        num_nodes=num_nodes,
        edge_index=edge_index,
        node_feat=node_feat,
        node_year=node_year,
        labels=labels_arr,
        split=split,
        mapping=mapping,
    )


if __name__ == "__main__":
    data = load_graph()
    print(f"nodes={data.num_nodes} edges={data.edge_index.shape[1]} mapping={len(data.mapping)}")
    print(data.mapping.head())
