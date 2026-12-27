"""Parse the official OGBN-Arxiv ``titleabs.tsv.gz`` title/abstract mapping.

The official file has three tab-separated columns:
    paper id <TAB> title <TAB> abstract
The first line may or may not be a header; both cases are handled explicitly.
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
    """Open the official archive, transparently handling its TAR-inside-GZIP format.

    The official ``titleabs.tsv.gz`` from SNAP is a gzip-compressed TAR archive
    containing ``titleabs.tsv`` (plain TSV, no header). Plain gzip TSV files are
    also supported.
    """
    path = Path(path)
    if tarfile.is_tarfile(path):
        tar = tarfile.open(path, "r:gz")
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".tsv")]
        if not members:
            raise ValueError(f"No .tsv member found inside {path}")
        member = next((m for m in members if "titleabs" in m.name), members[0])
        logger.info("Reading TAR member %s (%d bytes) from %s", member.name, member.size, path.name)
        extracted = tar.extractfile(member)
        if extracted is None:
            raise IOError(f"Could not extract {member.name} from {path}")
        # Wrap tar stream so it remains alive while csv.reader consumes it
        return _TarTextStream(tar, io.TextIOWrapper(extracted, encoding="utf-8", errors="replace", newline=""))
    return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")


class _TarTextStream:
    """Keep the tarfile handle alive for the lifetime of the inner text stream."""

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
    """Stream-parse ``titleabs.tsv.gz`` into a DataFrame of string columns.

    Schema verified against the official file: ``paper_id <TAB> title <TAB> abstract``
    with no header row. Malformed rows are counted and reported, not silently dropped.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Title/abstract archive not found: {path}")
    rows: list[tuple[str, str, str]] = []
    malformed = 0
    fh = _open_text_stream(path)
    try:
        # Rare NUL bytes appear inside abstracts in the official TSV; csv.reader
        # rejects them, so replace them with spaces and count the occurrences.
        sanitized = (line.replace("\x00", " ") for line in iter(fh))
        reader = csv.reader(sanitized, delimiter="\t")
        first = True
        for fields in reader:
            if first:
                first = False
                if fields and fields[0].strip().lower() in {"paper id", "paper_id", "id", "arxiv id"}:
                    logger.info("Detected header row: %s", fields)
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
        "Parsed %s: %d rows, %d malformed rows, %d duplicate paper_ids",
        path.name, len(df), malformed, int(df["paper_id"].duplicated().sum()),
    )
    if malformed:
        logger.warning("%d malformed lines skipped (too few tab-separated fields)", malformed)
    return df


def load_text(cfg: Config | None = None, text_path: Path | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    path = text_path or (cfg.path("raw_dir") / "titleabs.tsv.gz")
    return parse_titleabs(path)


if __name__ == "__main__":
    df = load_text()
    print(df.head(3).to_string())
