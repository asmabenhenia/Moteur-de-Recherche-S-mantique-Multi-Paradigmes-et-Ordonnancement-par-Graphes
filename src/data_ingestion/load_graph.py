"""Chargement du graphe officiel OGBN-Arxiv et de sa correspondance index de nœud -> paper_id.

Convention d'orientation des arêtes (OGBN-Arxiv) : une arête ``(src, dst)`` dans
``edge_index`` signifie que l'article ``src`` cite l'article ``dst``. Le PageRank est
donc calculé sur la direction inversée (citations entrantes) ; voir
``src/graph/graph_builder.py`` pour la matrice de transition stochastique par colonne
exacte et sa justification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401 - contournement de l'ordre de chargement des DLL sous Windows : doit précéder ogb.nodeproppred

from ogb.nodeproppred import NodePropPredDataset

from src.config import Config, load_config
from src.utils.logging_config import get_logger
from src.utils.torch_compat import ogb_torch_load_compat

logger = get_logger(__name__)


@dataclass
class GraphData:
    """Représentation en mémoire du graphe OGBN-Arxiv."""

    num_nodes: int
    edge_index: np.ndarray          # forme (2, E), int64, [src, dst] ; src cite dst
    node_feat: np.ndarray           # forme (N, 128), float32
    node_year: np.ndarray           # forme (N, 1) ou (N,), int
    labels: np.ndarray              # forme (N, 1) ou (N,), int
    split: dict[str, np.ndarray]
    mapping: pd.DataFrame           # colonnes : node_id (int), paper_id (str)


def find_mapping_file(raw_dir: Path) -> Path | None:
    """Localiser la correspondance officielle index de nœud -> paper_id fournie dans arxiv.zip."""
    candidates = sorted(raw_dir.rglob("*nodeidx2paperid*"))
    return candidates[0] if candidates else None


def load_node_mapping(raw_dir: Path) -> pd.DataFrame:
    """Analyser ``nodeidx2paperid.csv.gz`` pour obtenir les colonnes canoniques ``node_id, paper_id``.

    Le fichier est inspecté plutôt que supposé : les en-têtes varient selon les
    versions (par exemple ``node idx,paper id`` ou ``,node idx,paper id``).
    """
    path = find_mapping_file(raw_dir)
    if path is None:
        raise FileNotFoundError(f"Aucune correspondance nodeidx2paperid trouvée sous {raw_dir}")
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    node_col = next((c for c in df.columns if "node" in c), None)
    paper_col = next((c for c in df.columns if "paper" in c), None)
    if node_col is None or paper_col is None:
        raise ValueError(f"Schéma de correspondance non reconnu dans {path} : {df.columns.tolist()}")
    mapping = pd.DataFrame(
        {
            "node_id": pd.to_numeric(df[node_col], errors="raise").astype("int64"),
            "paper_id": df[paper_col].astype(str).str.strip(),
        }
    )
    if mapping["node_id"].duplicated().any():
        raise ValueError("node_id dupliqué dans la correspondance officielle")
    if mapping["paper_id"].duplicated().any():
        raise ValueError("paper_id dupliqué dans la correspondance officielle")
    logger.info(
        "Correspondance de nœuds chargée depuis %s : %d lignes, colonnes=%s",
        path.name, len(mapping), df.columns.tolist(),
    )
    return mapping.sort_values("node_id").reset_index(drop=True)


def load_graph(cfg: Config | None = None, graph_dir: Path | None = None) -> GraphData:
    """Charger OGBN-Arxiv via ``NodePropPredDataset`` ainsi que la table officielle des identifiants."""
    cfg = cfg or load_config()
    raw_root = cfg.path("raw_dir")
    dataset_dir = graph_dir or (raw_root / "ogbn_arxiv")
    if not (dataset_dir / "processed" / "data_processed").exists():
        raise FileNotFoundError(
            f"Graphe traité OGB absent à {dataset_dir} ; exécuter d'abord src.data_ingestion.download_dataset"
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
        raise ValueError(f"Forme inattendue pour edge_index : {edge_index.shape}")
    if node_feat.shape[0] != num_nodes or mapping["node_id"].max() >= num_nodes:
        raise ValueError("Nombre de noeuds du graphe incohérent avec les caractéristiques des noeuds / la correspondance")

    logger.info(
        "Chargement d'OGBN-Arxiv : noeuds=%d, arêtes=%d, caractéristiques=%s, correspondance=%d",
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
    print(f"noeuds={data.num_nodes} arêtes={data.edge_index.shape[1]} correspondance={len(data.mapping)}")
    print(data.mapping.head())
