"""Intégration des nœuds du graphe, de la correspondance officielle des identifiants
et des textes des articles dans des jeux de données Parquet.

Processus :
    1. Charger le graphe (OGBN-Arxiv) et la correspondance officielle ``nodeidx2paperid.csv.gz``.
    2. Charger ``titleabs.tsv.gz``.
    3. Effectuer une jointure sur ``paper_id`` (explicite, validée ; jamais positionnelle).
    4. Signaler les identifiants non appariés et les références invalides.
    5. Écrire les jeux de données Parquet/NumPy initiaux et ``dataset_report.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data_ingestion.download_dataset import download_all
from src.data_ingestion.load_graph import GraphData, load_graph
from src.data_ingestion.load_text import load_text
from src.data_ingestion.validate_dataset import validate_integration
from src.utils.file_utils import write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def build_integrated_tables(cfg: Config, graph: GraphData, text_df: pd.DataFrame) -> dict[str, Any]:
    """Joindre les nœuds du graphe aux textes via la correspondance officielle des paper_id."""
    mapping = graph.mapping.copy()
    merged = mapping.merge(text_df, on="paper_id", how="left", validate="one_to_one", indicator=True)
    matched = merged[merged["_merge"] == "both"].copy()
    logger.info(
        "Jointure par identifiant : correspondance=%d, texte=%d, appariés=%d, présents uniquement dans le graphe (texte manquant)=%d",
        len(mapping), len(text_df), len(matched), int((merged["_merge"] == "left_only").sum()),
    )
    if len(matched) < cfg.get("dataset.min_matched_documents", 100000):
        raise RuntimeError(
            f"Seuls {len(matched)} documents appariés ; le minimum requis est "
            f"{cfg.get('dataset.min_matched_documents', 100000)}. Interruption afin d'éviter une perte silencieuse de données."
        )

    node_ids = matched["node_id"].to_numpy(dtype=np.int64)
    years = graph.node_year[node_ids]
    labels = graph.labels[node_ids]
    split_lookup = {}
    for split_name, idx in graph.split.items():
        for n, s in zip(idx, [split_name] * len(idx)):
            split_lookup[int(n)] = s

    documents = pd.DataFrame(
        {
            "node_id": node_ids,
            "paper_id": matched["paper_id"].astype(str).to_numpy(),
            "title": matched["title"].fillna("").astype(str).to_numpy(),
            "abstract": matched["abstract"].fillna("").astype(str).to_numpy(),
            "year": years.astype("int32"),
            "label": labels.astype("int16"),
            "split": [split_lookup.get(int(n), "unknown") for n in node_ids],
        }
    ).sort_values("node_id").reset_index(drop=True)

    edges = pd.DataFrame(
        {"src": graph.edge_index[0].astype(np.int64), "dst": graph.edge_index[1].astype(np.int64)}
    )
    valid = (
        (edges["src"] >= 0) & (edges["src"] < graph.num_nodes)
        & (edges["dst"] >= 0) & (edges["dst"] < graph.num_nodes)
    )
    invalid_count = int((~valid).sum())
    if invalid_count:
        logger.warning("Suppression de %d références d'arêtes invalides", invalid_count)
        edges = edges[valid].reset_index(drop=True)

    full_stats = {
        "num_documents": int(len(documents)),
        "num_matched_paper_ids": int(documents["paper_id"].nunique()),
        "num_citation_edges": int(len(edges)),
        "graph_nodes": int(graph.num_nodes),
        "missing_titles": int((documents["title"].str.strip() == "").sum()),
        "missing_abstracts": int((documents["abstract"].str.strip() == "").sum()),
    }
    return {
        "documents": documents,
        "edges": edges,
        "mapping": mapping,
        "full_stats": full_stats,
        "invalid_edges": invalid_count,
        "unmatched_text_ids": int((merged["_merge"] == "right_only").sum()),
        "graph_only_nodes": int((merged["_merge"] == "left_only").sum()),
    }


def select_mode_subset(cfg: Config, tables: dict[str, Any]) -> dict[str, Any]:
    """En mode dev, sélectionner un sous-ensemble déterministe de documents et les arêtes induites."""
    documents = tables["documents"]
    edges = tables["edges"]
    if cfg.is_full:
        return {**tables, "documents": documents, "edges": edges}

    n = min(cfg.get("dev.sample_size", 20000), len(documents))
    rng = np.random.default_rng(cfg.get("project.random_seed", 42))
    sampled = documents.iloc[np.sort(rng.choice(len(documents), size=n, replace=False))].reset_index(drop=True)
    if cfg.get("dev.subsample_edges", True):
        keep = set(sampled["node_id"].tolist())
        mask = edges["src"].isin(keep) & edges["dst"].isin(keep)
        sub_edges = edges[mask].reset_index(drop=True)
    else:
        sub_edges = edges
    logger.info("Sous-ensemble DEV : %d documents, %d arêtes (sur %d / %d)", len(sampled), len(sub_edges), len(documents), len(edges))
    return {**tables, "documents": sampled, "edges": sub_edges}


def write_artifacts(cfg: Config, graph: GraphData, tables: dict[str, Any], text_df: pd.DataFrame) -> dict[str, Any]:
    """Enregistrer les tables Parquet et les tableaux NumPy requis par les modules en aval."""
    parquet_dir = cfg.path("parquet_dir")
    processed_dir = cfg.path("processed_dir")
    parquet_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    documents = tables["documents"]
    edges = tables["edges"]
    mapping = tables["mapping"]

    write_parquet(documents, parquet_dir / "documents.parquet")
    write_parquet(edges, parquet_dir / "edges.parquet")
    write_parquet(mapping, parquet_dir / "node_mapping.parquet")
    write_parquet(
        documents[["node_id", "split"]],
        parquet_dir / "splits.parquet",
    )
    np.save(processed_dir / "node_features.npy", graph.node_feat)
    np.save(processed_dir / "node_years.npy", graph.node_year.astype(np.int32))
    np.save(processed_dir / "labels.npy", graph.labels.astype(np.int16))

    return validate_integration(
        cfg=cfg,
        documents=documents,
        edges=edges,
        mapping=mapping,
        text_df=text_df,
        graph_num_nodes=graph.num_nodes,
        graph_num_edges=graph.edge_index.shape[1],
        full_stats=tables["full_stats"],
    )


def run_integration(cfg: Config | None = None, download: bool = True) -> dict[str, Any]:
    cfg = cfg or load_config()
    cfg.ensure_dirs()
    if download:
        download_all(cfg)
    graph = load_graph(cfg)
    text_df = load_text(cfg)
    tables = build_integrated_tables(cfg, graph, text_df)
    subset = select_mode_subset(cfg, tables)
    report = write_artifacts(cfg, graph, subset, text_df)
    logger.info("Intégration terminée en mode %s", cfg.mode)
    return report


if __name__ == "__main__":
    import json

    rep = run_integration()
    print(json.dumps({k: v for k, v in rep.items() if k != "dataset_file_sizes"}, indent=2))
