"""Chargeur de configuration centralisé.

Tous les chemins sont résolus par rapport à la racine du projet (répertoire parent
de ``src/``), afin que le code ne contienne jamais de chemins absolus propres à
une machine donnée.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

_DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "Semantic Scholar Search Engine", "random_seed": 42},
    "paths": {},
    "mode": "dev",
    "dataset": {},
    "dev": {"sample_size": 20000},
    "preprocessing": {
        "window_size": 4,
        "bm25": {"k1": 1.5, "b": 0.75},
    },
    "bm25": {"k1": 1.5, "b": 0.75},
    "lsa": {"n_components": 300},
    "fasttext": {"vector_size": 300},
    "transformer": {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "batch_size": 64,
    },
    "faiss": {"dev_index_type": "Flat", "full_index_type": "HNSW32"},
    "graph": {"alpha": 0.85, "tol": 1e-6, "max_iter": 100},
    "ranking": {"lambda1": 0.45, "lambda2": 0.35, "lambda3": 0.20},
    "experiments": {"textrank_document_count": 20},
}


class Config:
    """Couche d'accès à ``configs/config.yaml`` avec surcharges par variables d'environnement.

    Variables d'environnement :
        SEARCH_MODE : ``dev`` ou ``full`` (surcharge ``mode``).
        SEARCH_CONFIG : chemin optionnel vers un fichier YAML alternatif.
    """

    def __init__(self, config_path: Path | str | None = None, mode: str | None = None):
        self.config_path = Path(config_path) if config_path else Path(
            os.environ.get("SEARCH_CONFIG", CONFIG_PATH)
        )
        if not self.config_path.is_absolute():
            self.config_path = PROJECT_ROOT / self.config_path
        with self.config_path.open("r", encoding="utf-8") as fh:
            self.data: dict[str, Any] = yaml.safe_load(fh) or {}

        selected_mode = mode or os.environ.get("SEARCH_MODE") or self.data.get("mode", "dev")
        if selected_mode not in {"dev", "full"}:
            raise ValueError(f"mode doit valoir 'dev' ou 'full', reçu {selected_mode!r}")
        self.mode = selected_mode
        self.data["mode"] = selected_mode
        self._resolve_paths()

    def _resolve_paths(self) -> None:
        raw_paths = self.data.get("paths", {})
        self.paths: dict[str, Path] = {}
        for key, value in raw_paths.items():
            p = Path(value)
            self.paths[key] = p if p.is_absolute() else PROJECT_ROOT / p
        for name in ("raw_dir", "processed_dir", "parquet_dir", "models_dir", "indexes_dir", "results_dir"):
            self.paths.setdefault(name, PROJECT_ROOT / "data" / name if name.startswith("data") else PROJECT_ROOT / name)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Récupérer une valeur imbriquée à l'aide de la notation par points, par exemple ``graph.alpha``."""
        node: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, key: str) -> Path:
        """Renvoyer un chemin résolu du projet à partir de sa clé courte."""
        if key not in self.paths:
            raise KeyError(f"Clé de chemin inconnue : {key!r}")
        return self.paths[key]

    def ensure_dirs(self) -> None:
        for directory in (
            self.path("raw_dir"),
            self.path("processed_dir"),
            self.path("parquet_dir"),
            self.path("models_dir"),
            self.path("indexes_dir"),
            self.path("results_dir"),
            self.path("figures_dir"),
            self.path("tables_dir"),
            self.path("logs_dir"),
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def load_queries(self) -> list[dict[str, str]]:
        """Charger les dix requêtes du jeu d'évaluation depuis ``configs/queries.json``."""
        with self.path("queries_file").open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @property
    def is_full(self) -> bool:
        return self.mode == "full"

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT


def load_config(config_path: Path | str | None = None, mode: str | None = None) -> Config:
    return Config(config_path=config_path, mode=mode)
