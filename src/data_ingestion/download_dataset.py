"""Acquisition reprenable du graphe OGBN-Arxiv et du fichier TSV officiel des titres/résumés.

Sources officielles :
  - Graphe : https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
  - Texte  : https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz

Les deux archives ne sont téléchargées que lorsque des fichiers locaux valides sont absents.
"""

from __future__ import annotations

import gzip
import shutil
import zipfile
from pathlib import Path

import torch  # noqa: F401 - doit précéder ogb.nodeproppred sur Windows natif (contournement de WinError 1114)
from ogb.nodeproppred import NodePropPredDataset

from src.config import Config, load_config
from src.utils.file_utils import download_file, extract_zip, file_size, sha256
from src.utils.logging_config import get_logger
from src.utils.torch_compat import ogb_torch_load_compat

logger = get_logger(__name__)


def remote_content_length(url: str, timeout: int = 30) -> int | None:
    """Interroger Content-Length sans télécharger le contenu de la réponse."""
    import requests

    try:
        with requests.head(url, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            value = resp.headers.get("Content-Length")
            return int(value) if value else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Impossible de déterminer Content-Length pour %s : %s", url, exc)
        return None


def check_dependencies() -> dict[str, bool]:
    """Vérifier que les imports nécessaires à l'ingestion du jeu de données fonctionnent sur cette plateforme."""
    checks: dict[str, bool] = {}
    for module in ("torch", "ogb", "pandas", "pyarrow", "requests", "scipy"):
        try:
            __import__(module)
            checks[module] = True
        except Exception as exc:  # noqa: BLE001
            logger.error("Dépendance %s indisponible : %s", module, exc)
            checks[module] = False
    if not all(checks.values()):
        raise RuntimeError(f"Dépendances d'ingestion du jeu de données manquantes : {[k for k, v in checks.items() if not v]}")
    return checks


def verify_gzip_integrity(path: Path) -> None:
    """Décompresser le fichier en flux afin de valider le pied CRC32 gzip."""
    with gzip.open(path, "rb") as fh:
        while fh.read(1024 * 1024):
            pass
    logger.info("Intégrité CRC GZIP vérifiée pour %s", path.name)


def download_ogb_graph(cfg: Config) -> Path:
    """Garantir la présence des CSV bruts OGBN-Arxiv et du graphe traité par OGB.

    Utilise l'utilitaire de téléchargement propre à OGB lorsque l'archive est
    absente, puis appelle ``NodePropPredDataset`` qui produit ``processed/data_processed``.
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
            logger.info("Récupération de l'archive OGB officielle depuis %s", url)
            download_file(
                url,
                zip_path,
                expected_size=expected_size,
                chunk_bytes=cfg.get("dataset.download_chunk_bytes", 1024 * 1024),
                timeout=cfg.get("dataset.download_timeout_sec", 300),
                max_retries=cfg.get("dataset.max_download_retries", 3),
            )
        # Les archives OGB contiennent un répertoire "arxiv" à la racine
        with zipfile.ZipFile(zip_path, "r") as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Archive OGB corrompue : {zip_path}")
        extracted = extract_zip(zip_path, raw_root)
        if extracted != dataset_dir:
            if dataset_dir.exists():
                shutil.rmtree(dataset_dir)
            shutil.move(str(extracted), str(dataset_dir))
        release_marker.write_text("RELEASE_v1\n", encoding="utf-8")
        logger.info("Archive du graphe OGB installée dans %s", dataset_dir)
    else:
        logger.info("Graphe brut OGB déjà présent dans %s", raw_csv)

    # NodePropPredDataset construit processed/data_processed à partir des CSV bruts ;
    # le marqueur RELEASE évite les invites de mise à jour interactives lors des relances.
    release_marker.parent.mkdir(parents=True, exist_ok=True)
    if not release_marker.exists():
        release_marker.write_text("RELEASE_v1\n", encoding="utf-8")
    if not (dataset_dir / "processed" / "data_processed").exists():
        logger.info("Construction du cache OGB trait? via NodePropPredDataset")
        with ogb_torch_load_compat():
            NodePropPredDataset(name=cfg.get("dataset.ogb_name", "ogbn-arxiv"), root=str(raw_root))
    return dataset_dir


def download_text(cfg: Config) -> Path:
    """Télécharger et valider le fichier de correspondance officiel ``titleabs.tsv.gz``."""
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
        logger.info("Réutilisation de l'archive de texte existante %s", target)
    verify_gzip_integrity(target)
    logger.info("titleabs.tsv.gz : %d octets, sha256=%s", file_size(target), sha256(target)[:16])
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
