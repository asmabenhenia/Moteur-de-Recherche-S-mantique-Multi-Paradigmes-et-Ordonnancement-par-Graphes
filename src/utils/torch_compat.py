"""Compatibility shim for OGB 1.3.6 with PyTorch >= 2.6 on Windows.

PyTorch 2.6 changed ``torch.load`` to default to ``weights_only=True``, which
rejects the NumPy-object pickle inside OGB's ``processed/data_processed`` cache
(``_pickle.UnpicklingError: Weights only load failed``). OGB 1.3.6 calls
``torch.load(path)`` without that keyword.

This context manager temporarily restores ``weights_only=False`` ONLY while
loading OGB's locally generated, trusted cache. No untrusted checkpoint is
ever loaded through this shim.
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
