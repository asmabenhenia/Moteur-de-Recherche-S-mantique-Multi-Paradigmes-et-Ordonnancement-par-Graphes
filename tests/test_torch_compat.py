"""Tests de non-régression du correctif DLL PyTorch Windows et du chargement OGB."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest
import torch

from src.utils.torch_compat import ensure_torch_loaded, ogb_torch_load_compat

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_ensure_torch_loaded_est_idempotent():
    module1 = ensure_torch_loaded()
    module2 = ensure_torch_loaded()
    assert module1 is torch and module2 is torch


def test_ogb_torch_load_compat_definit_weights_only_false_et_restaure(monkeypatch):
    appels = []
    original = torch.load

    def faux_load(*args, **kwargs):
        appels.append(kwargs.get("weights_only"))
        return "ok"

    monkeypatch.setattr(torch, "load", faux_load)
    with ogb_torch_load_compat():
        assert torch.load("fichier") == "ok"
        assert torch.load("fichier", weights_only=True) == "ok"
    assert appels == [False, True]
    assert torch.load is faux_load  # valeur d'avant le contexte restaurée immédiatement à la sortie


def test_ogb_torch_load_compat_restaure_meme_apres_exception():
    original = torch.load
    with pytest.raises(RuntimeError, match="erreur simulée"):
        with ogb_torch_load_compat():
            raise RuntimeError("erreur simulée")
    assert torch.load is original


def test_sous_processus_import_src_precharge_torch_avant_sklearn_nltk_ogb():
    """Importer ``src`` en premier précharge torch avant sklearn/nltk/ogb (WinError 1114 évité)."""
    code = (
        "import sys\n"
        "import src\n"
        "assert 'torch' in sys.modules, 'src doit précharger torch'\n"
        "import sklearn.feature_extraction.text\n"
        "import nltk\n"
        "import ogb.nodeproppred\n"
        "import torch\n"
        "print('TORCH_OK', torch.__version__)\n"
    )
    resultat = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resultat.returncode == 0, f"Échec sous-processus : {resultat.stderr[-800:]}"
    assert "TORCH_OK" in resultat.stdout


def test_sous_processus_search_engine_transformer_a_froid_apres_tfidf_nltk():
    """Reproduit le scénario du carnet 03 : TF-IDF/sklearn importé avant le moteur Transformer."""
    code = (
        "from src.text_mining.tfidf import TfidfModel\n"
        "from src.preprocessing.lemmatization import lemmatize_tokens\n"
        "from src.ranking.search_engine import SearchEngine\n"
        "from src.config import load_config\n"
        "moteur = SearchEngine(load_config())\n"
        "ids, sims = moteur.semantic_candidates('graph neural networks', 'transformer', top_k=3)\n"
        "assert len(ids) == 3 and len(sims) == 3\n"
        "print('RECHERCHE_OK', ids.tolist())\n"
    )
    resultat = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert resultat.returncode == 0, f"Échec SearchEngine à froid : {resultat.stderr[-800:]}"
    assert "RECHERCHE_OK" in resultat.stdout
