"""Utilitaires de fichiers : téléchargements reprenables, JSON atomique, Parquet et contrôles SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def sha256(path: Path | str, chunk_bytes: int = 1024 * 1024) -> str:
    """Calculer l'empreinte SHA-256 d'un fichier par lecture en flux par blocs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_size(path: Path | str) -> int:
    return Path(path).stat().st_size if Path(path).exists() else 0


def download_file(
    url: str,
    destination: Path | str,
    expected_size: int | None = None,
    chunk_bytes: int = 1024 * 1024,
    timeout: int = 300,
    max_retries: int = 3,
    force: bool = False,
) -> Path:
    """Téléchargement reprenable avec point de contrôle ``.part`` et logique de nouvelles tentatives.

    Si un fichier ``.part`` valide existe (et correspond à ``expected_size`` lorsque
    celle-ci est connue), le téléchargement reprend à partir de cet offset en octets
    à l'aide de l'en-tête HTTP ``Range``.
    """
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and not force:
        size = dest.stat().st_size
        if expected_size is None or size == expected_size:
            logger.info("Réutilisation du fichier existant %s (%d octets)", dest, size)
            return dest
        logger.warning(
            "Le fichier existant %s fait %d octets, %d attendus ; nouveau téléchargement",
            dest, size, expected_size,
        )
        dest.unlink()

    for attempt in range(1, max_retries + 1):
        resume_from = part.stat().st_size if part.exists() else 0
        if expected_size is not None and resume_from == expected_size:
            shutil.move(str(part), str(dest))
            return dest
        headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", 0)) + resume_from
                if expected_size is None and resp.headers.get("Content-Length"):
                    expected_size = total
                mode = "ab" if resume_from and resp.status_code == 206 else "wb"
                if mode == "wb":
                    resume_from = 0
                logger.info(
                    "Téléchargement de %s -> %s (tentative %d/%d, offset %d)",
                    url, dest, attempt, max_retries, resume_from,
                )
                with part.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_bytes):
                        if chunk:
                            fh.write(chunk)
            downloaded = part.stat().st_size
            if expected_size is not None and downloaded != expected_size:
                raise IOError(f"Téléchargement incomplet : {downloaded} octets au lieu de {expected_size} attendus")
            shutil.move(str(part), str(dest))
            logger.info("Téléchargement terminé : %s (%d octets, sha256=%s)", dest, downloaded, sha256(dest)[:16])
            return dest
        except Exception as exc:  # noqa: BLE001 - nouvelles tentatives sur les erreurs réseau/E/S avec journalisation
            logger.warning("La tentative de téléchargement %d a échoué : %s", attempt, exc)
            if attempt == max_retries:
                raise RuntimeError(f"Échec du téléchargement de {url} après {max_retries} tentatives") from exc
            time.sleep(2 * attempt)
    raise RuntimeError("Toutes les tentatives de téléchargement ont échoué")


def extract_zip(zip_path: Path | str, destination: Path | str, force: bool = False) -> Path:
    """Extraire une archive ZIP en vérifiant son intégrité via ``ZipFile.testzip``."""
    src = Path(zip_path)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src, "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Membre ZIP corrompu : {bad} dans {src}")
        names = archive.namelist()
        needed_dir = out / "arxiv"
        if needed_dir.exists() and not force:
            logger.info("Archive extraite déjà présente : %s", needed_dir)
            return needed_dir
        archive.extractall(out)
    logger.info("Extraction de %d membres de %s vers %s", len(names), src.name, out)
    return out / "arxiv"


def write_json(data: Any, path: Path | str) -> None:
    """Écrire du JSON de manière atomique (UTF-8, indenté)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, target)


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_parquet(df: pd.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Écrire un DataFrame au format Parquet de manière atomique."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_parquet(tmp, index=False, engine="pyarrow", **kwargs)
    os.replace(tmp, target)
    logger.debug("Écriture de Parquet %s (%d lignes)", target, len(df))


def read_parquet(path: Path | str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns, engine="pyarrow")
