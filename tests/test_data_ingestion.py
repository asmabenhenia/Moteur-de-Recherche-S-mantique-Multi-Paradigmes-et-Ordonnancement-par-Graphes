"""Tests unitaires pour la correspondance explicite des identifiants d'articles et la validation du jeu de données."""

from __future__ import annotations

import gzip
import io
import tarfile

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion.load_graph import load_node_mapping
from src.data_ingestion.load_text import parse_titleabs
from src.data_ingestion.validate_dataset import validate_integration


def _make_mapping_gz(path, rows: list[str], header: str = "node idx,paper id"):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(header + "\n" + "\n".join(rows) + "\n")


def test_official_node_mapping_parsed(tmp_path):
    mapping_dir = tmp_path / "ogbn_arxiv" / "mapping"
    mapping_dir.mkdir(parents=True)
    _make_mapping_gz(mapping_dir / "nodeidx2paperid.csv.gz", ["0,9657784", "1,39886162", "2,116214155"])
    df = load_node_mapping(tmp_path)
    assert df.columns.tolist() == ["node_id", "paper_id"]
    assert df["node_id"].tolist() == [0, 1, 2]
    assert df["paper_id"].tolist() == ["9657784", "39886162", "116214155"]


def test_mapping_rejects_duplicates(tmp_path):
    mapping_dir = tmp_path / "ogbn_arxiv" / "mapping"
    mapping_dir.mkdir(parents=True)
    _make_mapping_gz(mapping_dir / "nodeidx2paperid.csv.gz", ["0,111", "1,111"])
    with pytest.raises(ValueError, match="Duplicate paper_id"):
        load_node_mapping(tmp_path)


def test_parse_titleabs_tar_gz_with_nul(tmp_path):
    content = "111\ta graph paper\ta study of graphs\x00 and networks\n222\tanother paper\tabstract text\n"
    tar_path = tmp_path / "titleabs.tsv.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        info = tarfile.TarInfo("titleabs.tsv")
        data = content.encode("utf-8")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    df = parse_titleabs(tar_path)
    assert len(df) == 2
    assert df.loc[0, "paper_id"] == "111"
    assert "\x00" not in df.loc[0, "abstract"]


def test_validation_reports_unmatched_and_invalid(tiny_cfg):
    documents = pd.DataFrame(
        {
            "node_id": [0, 1, 2, 3],
            "paper_id": ["1", "2", "3", "4"],
            "title": ["t1", "", "t3", "t4"],
            "abstract": ["a1", "a2", "", "a4"],
            "year": [2018, 2019, 2020, 2017],
        }
    )
    edges = pd.DataFrame({"src": [0, 1, 99], "dst": [1, 2, 0]})
    mapping = pd.DataFrame({"node_id": [0, 1, 2, 3, 4], "paper_id": ["1", "2", "3", "4", "5"]})
    text_df = pd.DataFrame({"paper_id": ["1", "2", "3", "4", "999"], "title": ["x"] * 5, "abstract": ["y"] * 5})
    report = validate_integration(tiny_cfg, documents, edges, mapping, text_df, 5, 3)
    assert report["num_documents"] == 4
    assert report["missing_titles"] == 1
    assert report["missing_abstracts"] == 1
    assert report["invalid_graph_references"] == 1
    assert report["unmatched_text_paper_ids"] == 1
    assert report["unmatched_graph_nodes"] == 1
    assert report["integrity_checks"]["min_matched_documents_required"] == 4
