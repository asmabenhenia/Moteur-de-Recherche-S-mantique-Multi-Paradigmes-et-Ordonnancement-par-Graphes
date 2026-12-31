"""Moteur de recherche sémantique multi-paradigmes et ordonnancement par graphes.

``torch`` est préchargé dès l'import du paquet afin d'éviter l'erreur Windows
``WinError 1114`` (``c10.dll``) qui survient lorsque ``sklearn`` ou ``nltk``
initialisent leurs DLL OpenMP avant PyTorch.
"""

from __future__ import annotations

from src.utils.torch_compat import ensure_torch_loaded

ensure_torch_loaded()

__version__ = "1.0.0"
