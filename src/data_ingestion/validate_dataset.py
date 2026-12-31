"""Validation de l'intégrité du jeu de données et génération de ``dataset_report.json``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.utils.file_utils import file_size, write_json
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def collect_file_sizes(cfg: Config) -> dict[str, int]:
    """Enregistrer les tailles en octets des fichiers de données bruts et dérivés (à l'exclusion des fichiers .part)."""
    sizes: dict[str, int] = {}
    for folder in (cfg.path("raw_dir"), cfg.path("processed_dir"), cfg.path("parquet_dir")):
        if not folder.exists():
            continue
        for file in sorted(folder.rglob("*")):
            if file.is_file() and not file.name.endswith(".part"):
                try:
                    sizes[file.relative_to(cfg.project_root).as_posix()] = file_size(file)
                except ValueError:
                    sizes[file.name] = file_size(file)
    return sizes


def validate_integration(
    cfg: Config,
    documents: pd.DataFrame,
    edges: pd.DataFrame,
    mapping: pd.DataFrame,
    text_df: pd.DataFrame,
    graph_num_nodes: int,
    graph_num_edges: int,
    full_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculer et enregistrer le rapport de validation obligatoire du jeu de données.

    Rien n'est ignoré silencieusement : les paper_id non appariés et les références
    invalides sont comptabilisés et expliqués dans ``notes``.
    """
    nodes = documents["node_id"].to_numpy(dtype=np.int64)
    invalid_src = int((edges["src"] < 0).sum() + (edges["src"] >= graph_num_nodes).sum()) if len(edges) else 0
    invalid_dst = int((edges["dst"] < 0).sum() + (edges["dst"] >= graph_num_nodes).sum()) if len(edges) else 0
    missing_title = int(documents["title"].isna().sum() + (documents["title"].astype(str).str.strip() == "").sum())
    missing_abstract = int(
        documents["abstract"].isna().sum() + (documents["abstract"].astype(str).str.strip() == "").sum()
    )
    matched_paper_ids = int(documents["paper_id"].nunique())
    text_ids = set(text_df["paper_id"])
    mapped_ids = set(mapping["paper_id"])
    unmatched_text = len(text_ids - mapped_ids)
    unmatched_graph = len(set(mapping["paper_id"]) - text_ids)

    notes = [
        "paper_id -> node_id mapping uses the official OGBN-Arxiv mapping/nodeidx2paperid.csv.gz "
        "shipped inside arxiv.zip; row order of titleabs.tsv.gz is NOT assumed to match node indices.",
    ]
    if unmatched_text:
        notes.append(
            f"{unmatched_text} paper IDs present in titleabs.tsv.gz have no entry in the official "
            "node mapping (e.g., papers outside the OGBN-Arxiv node set); they are reported and excluded."
        )
    if unmatched_graph:
        notes.append(
            f"{unmatched_graph} graph nodes have a paper ID absent from titleabs.tsv.gz; "
            "they are reported as missing documents and excluded from the text corpus."
        )
    if invalid_src or invalid_dst:
        notes.append(
            f"Invalid graph references removed: {invalid_src} out-of-range src, {invalid_dst} out-of-range dst."
        )
    if cfg.mode == "dev":
        notes.append(
            "DEVELOPMENT MODE: documents.parquet holds a deterministic subset; full-corpus integration "
            "statistics are recorded under 'full_corpus'. Use SEARCH_MODE=full for the complete corpus."
        )

    min_required = cfg.get("dataset.min_matched_documents", 100000)
    full_matched = (full_stats or {}).get("num_matched_paper_ids", matched_paper_ids)
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": cfg.mode,
        "num_documents": int(len(documents)),
        "num_graph_nodes": int(graph_num_nodes),
        "num_citation_edges": int(graph_num_edges),
        "num_matched_paper_ids": matched_paper_ids,
        "missing_titles": missing_title,
        "missing_abstracts": missing_abstract,
        "invalid_graph_references": invalid_src + invalid_dst,
        "unmatched_text_paper_ids": unmatched_text,
        "unmatched_graph_nodes": unmatched_graph,
        "duplicate_text_paper_ids": int(text_df["paper_id"].duplicated().sum()),
        "mapping_rows": int(len(mapping)),
        "selected_edge_count": int(len(edges)),
        "selected_node_count": int(len(np.unique(nodes))),
        "year_range": [int(documents["year"].min()), int(documents["year"].max())] if "year" in documents and len(documents) else None,
        "dataset_file_sizes": collect_file_sizes(cfg),
        "full_corpus": full_stats or {},
        "integrity_checks": {
            "min_matched_documents_required": min_required,
            "full_corpus_meets_minimum": bool(full_matched >= min_required),
            "node_ids_within_graph": bool(len(nodes) == 0 or (nodes.min() >= 0 and nodes.max() < graph_num_nodes)),
            "edges_within_graph": bool(invalid_src + invalid_dst == 0),
            "unique_node_ids": bool(documents["node_id"].is_unique),
        },
        "notes": notes,
    }
    report_path = cfg.path("dataset_report")
    write_json(report, report_path)
    logger.info("Rapport de jeu de données écrit dans %s (appariés=%d)", report_path, matched_paper_ids)
    return report


if __name__ == "__main__":
    cfg = load_config()
    docs = pd.read_parquet(cfg.path("parquet_dir") / "documents.parquet")
    edges = pd.read_parquet(cfg.path("parquet_dir") / "edges.parquet")
    mapping = pd.read_parquet(cfg.path("parquet_dir") / "node_mapping.parquet")
    print("Documents :", len(docs), "Arêtes :", len(edges), "Correspondance :", len(mapping))
