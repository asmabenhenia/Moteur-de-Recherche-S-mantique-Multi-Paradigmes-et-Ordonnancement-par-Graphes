"""Correctifs de compatibilité PyTorch sous Windows : ordre des DLL et chargement OGB.

Deux problèmes distincts et reproductibles sont traités ici :

1. **Ordre de chargement des DLL sous Windows (``WinError 1114`` sur ``c10.dll``)** :
   scikit-learn charge une copie privée du runtime C++ ``sklearn/.libs/msvcp140.dll``
   (aussi déclenchée indirectement par ``import nltk``). Si ce paquet ``msvcp140.dll``
   est chargé dans le processus *avant* ``torch``, l'initialisation ultérieure de
   ``torch/lib/c10.dll`` échoue avec ``OSError: [WinError 1114]`` (vérifié sur cette
   machine : ``ctypes.CDLL('.../sklearn/.libs/msvcp140.dll')`` suffit à déclencher l'échec).
   Ce conflit est irréversible une fois ``msvcp140.dll`` chargé ; la solution fiable est
   donc de charger ``torch`` EN PREMIER via :func:`ensure_torch_loaded`, appelé dès
   l'import du paquet ``src`` (``src/__init__.py``), dans les points d'entrée CLI et
   dans la première cellule des carnets.

2. **Cache OGB 1.3.6 et ``torch.load`` (PyTorch >= 2.6)** :
   PyTorch 2.6 a changé la valeur par défaut de ``torch.load`` à ``weights_only=True``,
   ce qui rejette le pickle contenant des objets NumPy du cache local OGB
   ``processed/data_processed`` (``_pickle.UnpicklingError: Weights only load failed``).
   OGB 1.3.6 appelle ``torch.load(path)`` sans ce mot-clé. Le gestionnaire de contexte
   :func:`ogb_torch_load_compat` restaure temporairement ``weights_only=False`` UNIQUEMENT
   pendant le chargement du cache local de confiance généré par OGB. Aucun point de
   contrôle externe non fiable n'est chargé via ce correctif.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


def ensure_torch_loaded():
    """Charger ``torch`` immédiatement et le retourner (opération idempotente).

    À appeler avant tout import de ``sklearn``, ``nltk`` ou ``ogb`` lorsque du code
    tiers pourrait ensuite importer ``torch`` ou ``sentence_transformers``.
    """
    return torch


@contextmanager
def ogb_torch_load_compat() -> Iterator[None]:
    """Autoriser temporairement le pickle du cache OGB local de confiance."""
    original = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = original
