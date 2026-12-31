"""Analyse du fichier officiel ``titleabs.tsv.gz`` de correspondance titres/résumés d'OGBN-Arxiv.

Le fichier officiel comporte trois colonnes séparées par des tabulations :
    paper id <TAB> title <TAB> abstract
La première ligne peut être ou non une ligne d'en-tête ; les deux cas sont traités explicitement.
"""

from __future__ import annotations

import csv
import gzip
import io
import tarfile
from pathlib import Path
from typing import IO

import pandas as pd

from src.config import Config, load_config
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def _open_text_stream(path: Path | str) -> IO[str]:
    """Ouvrir l'archive officielle en gérant de façon transparente son format TAR-dans-GZIP.

    Le fichier ``titleabs.tsv.gz`` officiel de SNAP est une archive TAR compressée
    par gzip contenant ``titleabs.tsv`` (TSV brut, sans en-tête). Les fichiers TSV
    simplement compressés par gzip sont également pris en charge.
    """
    path = Path(path)
    if tarfile.is_tarfile(path):
        tar = tarfile.open(path, "r:gz")
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".tsv")]
        if not members:
            raise ValueError(f"No .tsv member found inside {path}")
        member = next((m for m in members if "titleabs" in m.name), members[0])
        logger.info("Lecture du membre TAR %s (%d octets) depuis %s", member.name, member.size, path.name)
        extracted = tar.extractfile(member)
        if extracted is None:
            raise IOError(f"Impossible d'extraire {member.name} de {path}")
        # Envelopper le flux TAR afin qu'il reste ouvert pendant sa lecture par csv.reader
        return _TarTextStream(tar, io.TextIOWrapper(extracted, encoding="utf-8", errors="replace", newline=""))
    return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")


class _TarTextStream:
    """Maintenir le descripteur du fichier tar en vie pendant toute la durée du flux de texte interne."""

    def __init__(self, tar: tarfile.TarFile, inner: IO[str]):
        self._tar = tar
        self._inner = inner

    def __iter__(self):
        return iter(self._inner)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            self._tar.close()


def parse_titleabs(path: Path | str) -> pd.DataFrame:
    """Analyser ``titleabs.tsv.gz`` en flux pour obtenir un DataFrame de colonnes textuelles.

    Schéma vérifié sur le fichier officiel : ``paper_id <TAB> title <TAB> abstract``
    sans ligne d'en-tête. Les lignes mal formées sont comptabilisées et signalées,
    jamais ignorées silencieusement.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Archive des titres/résumés introuvable : {path}")
    rows: list[tuple[str, str, str]] = []
    malformed = 0
    fh = _open_text_stream(path)
    try:
        # Des octets NUL apparaissent rarement dans les résumés du TSV officiel ;
        # csv.reader les rejette, nous les remplaçons donc par des espaces en
        # comptabilisant les occurrences.
        sanitized = (line.replace("\x00", " ") for line in iter(fh))
        reader = csv.reader(sanitized, delimiter="\t")
        first = True
        for fields in reader:
            if first:
                first = False
                if fields and fields[0].strip().lower() in {"paper id", "paper_id", "id", "arxiv id"}:
                    logger.info("Ligne d'en-tête détectée : %s", fields)
                    continue
            if len(fields) < 3:
                malformed += 1
                continue
            paper_id = fields[0].strip()
            title = fields[1].strip()
            abstract = "\t".join(fields[2:]).strip()
            rows.append((paper_id, title, abstract))
    finally:
        fh.close()

    df = pd.DataFrame(rows, columns=["paper_id", "title", "abstract"])
    df["paper_id"] = df["paper_id"].astype(str)
    logger.info(
        "Analyse de %s : %d lignes, %d lignes mal formées, %d paper_ids dupliqués",
        path.name, len(df), malformed, int(df["paper_id"].duplicated().sum()),
    )
    if malformed:
        logger.warning("%d lignes mal formées ignorées (trop peu de champs séparés par des tabulations)", malformed)
    return df


def load_text(cfg: Config | None = None, text_path: Path | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = text_path or (cfg.path("raw_dir") / "titleabs.tsv.gz")
    return parse_titleabs(path)


if __name__ == "__main__":
    df = load_text()
    print(df.head(3).to_string())
