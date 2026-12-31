"""Moteur de recherche sémantique multi-paradigmes et ordonnancement par graphes.

``torch`` est préchargé dès l'import du paquet afin d'éviter l'erreur Windows
``WinError 1114`` (``c10.dll``) qui survient lorsque ``sklearn`` ou ``nltk``
initialisent leurs DLL OpenMP avant PyTorch.

Exception unique : les processus *workers* PySpark de texte (identifiés par la
variable ``SEARCH_PYSPARK_TEXT_WORKER=1`` diffusée par ``spark.executorEnv`` ou par
``pyspark/worker.py`` dans ``sys.argv[0]``) ne préchargent PAS ``torch``. Ils
n'exécutent que Python standard et NLTK : charger ``torch`` dans chaque worker
consommerait ~300–500 Mo de RAM par processus et provoquerait à la fois un conflit
de DLL (``WinError 1114``) et l'arrêt prématuré du worker après l'UDF (``EOFException``
côté JVM). Le driver Spark, les scripts, les carnets et les tests préchargent toujours
``torch`` normalement.
"""

from __future__ import annotations

import os
import sys


def _is_pyspark_worker_process() -> bool:
    """Détecter un processus worker Python de PySpark.

    Les workers de prétraitement textuel n'utilisent que Python standard et NLTK :
    charger ``torch`` dans chaque worker consommerait plusieurs centaines de Mo de
    RAM et entre en conflit avec le runtime C++ chargé par ``nltk`` sous Windows
    (``WinError 1114``), ce qui provoque la mort brutale du worker (``EOFException``).
    """
    if os.environ.get("SEARCH_PYSPARK_TEXT_WORKER") == "1":
        return True
    argv0 = sys.argv[0].replace("\\", "/") if sys.argv else ""
    return argv0.endswith("pyspark/worker.py")


if not _is_pyspark_worker_process():
    from src.utils.torch_compat import ensure_torch_loaded

    ensure_torch_loaded()

__version__ = "1.0.0"
