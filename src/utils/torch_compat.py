"""Shim de compatibilité pour OGB 1.3.6 avec PyTorch >= 2.6 sous Windows.

PyTorch 2.6 a modifié ``torch.load`` pour utiliser par défaut ``weights_only=True``,
ce qui rejette l'objet pickle contenant des tableaux NumPy dans le cache
``processed/data_processed`` d'OGB (``_pickle.UnpicklingError: Weights only load failed``).
OGB 1.3.6 appelle ``torch.load(path)`` sans ce paramètre nommé.

Ce gestionnaire de contexte rétablit temporairement ``weights_only=False``
UNIQUEMENT pendant le chargement du cache local fiable généré par OGB.
Aucun point de contrôle non fiable n'est jamais chargé via ce shim.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


@contextmanager
def ogb_torch_load_compat() -> Iterator[None]:
    original = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = original
