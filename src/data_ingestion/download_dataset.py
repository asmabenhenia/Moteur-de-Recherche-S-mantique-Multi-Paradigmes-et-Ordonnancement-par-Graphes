"""Resumable acquisition of the OGBN-Arxiv graph and official title/abstract TSV.

Official sources:
  - Graph: https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
  - Text : https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz

Both archives are downloaded only when valid local files are absent.
"""

from __future__ import annotations

import gzip
import shutil
import zipfile
from pathlib import Path

import torch  # noqa: F401 - MUST precede ogb.nodeproppred on native Windows (WinError 1114 workaround)
from ogb.nodeproppred import NodePropPredDataset

from src.config import Config, load_config
from src.utils.file_utils import download_file, extract_zip, file_size, sha256
from src.utils.logging_config import get_logger
from src.utils.torch_compat import ogb_torch_load_compat

logger = get_logger(__name__)


def remote_content_length(url: str, timeout: int = 30) -> int | None:
    """Query Content-Length without downloading the payload."""
    import requests

    try:
        with requests.head(url, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            value = resp.headers.get("Content-Length")
            return int(value) if value else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not determine Content-Length for %s: %s", url, exc)
        return None


def check_dependencies() -> dict[str, bool]:
    """Check that imports needed by dataset ingestion work on this platform."""
    checks: dict[str, bool] = {}
    for module in ("torch", "ogb", "pandas", "pyarrow", "requests", "scipy"):
        try:
            __import__(module)
            checks[module] = True
        except Exception as exc:  # noqa: BLE001
            logger.error("Dependency %s unavailable: %s", module, exc)
            checks[module] = False
    if not all(checks.values()):
        raise RuntimeError(f"Missing dataset ingestion dependencies: {[k for k, v in checks.items() if not v]}")
    return checks


def verify_gzip_integrity(path: Path) -> None:
    """Stream-decompress the file to validate the gzip CRC32 trailer."""
    with gzip.open(path, "rb") as fh:
        while fh.read(1024 * 1024):
            pass
    logger.info("GZIP CRC integrity verified for %s", path.name)


def download_ogb_graph(cfg: Config) -> Path:
    """Ensure OGBN-Arxiv raw CSVs and OGB's processed graph exist.

    Uses OGB's own download utility when the archive is missing, then invokes
    ``NodePropPredDataset`` which produces ``processed/data_processed``.
    """
    raw_root = cfg.path("raw_dir")
    raw_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = raw_root / "ogbn_arxiv"
    raw_csv = dataset_dir / "raw" / "edge.csv.gz"
    release_marker = dataset_dir / "RELEASE_v1.txt"

    if not raw_csv.exists():
        url = cfg.get("dataset.graph_url")
        zip_name = url.rsplit("/", 1)[-1]
        zip_path = raw_root / zip_name
        expected_size = remote_content_length(url, timeout=cfg.get("dataset.download_timeout_sec", 300))
        if not zip_path.exists() or (expected_size and file_size(zip_path) != expected_size):
            logger.info("Fetching official OGB archive from %s", url)
            download_file(
                url,
                zip_path,
                expected_size=expected_size,
                chunk_bytes=cfg.get("dataset.download_chunk_bytes", 1024 * 1024),
                timeout=cfg.get("dataset.download_timeout_sec", 300),
                max_retries=cfg.get("dataset.max_download_retries", 3),
            )
        # OGB archives contain a top-level "arxiv" directory
        with zipfile.ZipFile(zip_path, "r") as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupted OGB archive: {zip_path}")
        extracted = extract_zip(zip_path, raw_root)
        if extracted != dataset_dir:
            if dataset_dir.exists():
                shutil.rmtree(dataset_dir)
            shutil.move(str(extracted), str(dataset_dir))
        release_marker.write_text("RELEASE_v1\n", encoding="utf-8")
        logger.info("OGB graph archive installed at %s", dataset_dir)
    else:
        logger.info("OGB raw graph already present at %s", raw_csv)

    # NodePropPredDataset builds processed/data_processed from raw CSVs;
    # the RELEASE marker avoids interactive update prompts on re-runs.
    release_marker.parent.mkdir(parents=True, exist_ok=True)
    if not release_marker.exists():
        release_marker.write_text("RELEASE_v1\n", encoding="utf-8")
    if not (dataset_dir / "processed" / "data_processed").exists():
        logger.info("Building OGB processed cache via NodePropPredDataset")
        with ogb_torch_load_compat():
            NodePropPredDataset(name=cfg.get("dataset.ogb_name", "ogbn-arxiv"), root=str(raw_root))
    return dataset_dir


def download_text(cfg: Config) -> Path:
    """Download and validate the official ``titleabs.tsv.gz`` mapping file."""
    url = cfg.get("dataset.text_url")
    target = cfg.path("raw_dir") / "titleabs.tsv.gz"
    expected_size = remote_content_length(url, timeout=cfg.get("dataset.download_timeout_sec", 300))
    if not target.exists() or (expected_size and file_size(target) != expected_size):
        download_file(
            url,
            target,
            expected_size=expected_size,
            chunk_bytes=cfg.get("dataset.download_chunk_bytes", 1024 * 1024),
            timeout=cfg.get("dataset.download_timeout_sec", 300),
            max_retries=cfg.get("dataset.max_download_retries", 3),
        )
    else:
        logger.info("Reusing existing text archive %s", target)
    verify_gzip_integrity(target)
    logger.info("titleabs.tsv.gz: %d bytes, sha256=%s", file_size(target), sha256(target)[:16])
    return target


def download_all(cfg: Config | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    check_dependencies()
    cfg.ensure_dirs()
    graph_dir = download_ogb_graph(cfg)
    text_file = download_text(cfg)
    return {"graph_dir": graph_dir, "text_file": text_file}


if __name__ == "__main__":
    paths = download_all()
    for key, value in paths.items():
        print(f"{key}: {value}")
