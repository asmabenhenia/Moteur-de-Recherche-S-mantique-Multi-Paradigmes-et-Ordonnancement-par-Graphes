"""Configuration de la journalisation (console + fichier rotatif)."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(
    name: str = "semantic_search",
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
    log_to_file: bool = True,
) -> logging.Logger:
    """Configurer et retourner un logger nommé (opération idempotente)."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_to_file and log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            directory / f"{name}.log", maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


_HANDLER_TAG = "_search_script_logging_handler"


def _detach_tagged_handlers(logger: logging.Logger) -> None:
    """Retirer et fermer uniquement les handlers créés par ``configure_script_logging``."""
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_TAG, False):
            logger.removeHandler(handler)
            handler.close()


def configure_script_logging(
    log_dir: Path | str,
    name: str = "pipeline",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configurer les journaux d'un script CLI dans ``log_dir`` (issu de ``SEARCH_CONFIG``).

    - Console UTF-8 + fichier rotatif ``<log_dir>/<name>.log`` posés sur le logger racine
      afin de capter aussi les messages des modules ``src.*`` sans les dupliquer ;
    - Seuls les handlers précédemment créés par cette fonction sont retirés : les handlers
      de pytest (``caplog``/``capsys``) ou d'un appelant externe ne sont jamais supprimés ;
    - Ne touche jamais ``PROJECT_ROOT/results/logs`` sauf si ``log_dir`` y pointe
      explicitement (en mode Spark, ``run_pipeline`` refuse ce chevauchement en amont).
    """
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    named_logger = logging.getLogger(name)
    _detach_tagged_handlers(root_logger)
    _detach_tagged_handlers(named_logger)
    named_logger.propagate = True
    named_logger.setLevel(level)
    root_logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    setattr(console, _HANDLER_TAG, True)
    root_logger.addHandler(console)

    file_handler = RotatingFileHandler(
        directory / f"{name}.log", maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    setattr(file_handler, _HANDLER_TAG, True)
    root_logger.addHandler(file_handler)
    return named_logger


def get_logger(name: str = "semantic_search") -> logging.Logger:
    return logging.getLogger(name)
