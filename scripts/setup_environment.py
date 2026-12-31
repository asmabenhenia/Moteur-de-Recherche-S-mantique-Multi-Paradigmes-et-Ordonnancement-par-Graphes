"""Vérification de l'environnement et installation des dépendances pour Windows / Python 3.10+.

Utilisation :
    python scripts/setup_environment.py            # vérification + installation des paquets manquants
    python scripts/setup_environment.py --check    # vérification uniquement
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
REPORT_PATH = PROJECT_ROOT / "results" / "logs" / "environment_report.json"

REQUIRED_PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "requests", "PyYAML",
    "ogb", "torch", "networkx", "nltk", "gensim", "pyspark",
    "sentence-transformers", "transformers", "faiss-cpu", "streamlit",
    "matplotlib", "seaborn", "jupyter", "pytest", "tqdm",
]

NLTK_DATA = ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]


def check_python() -> tuple[bool, str]:
    version = sys.version_info
    ok = version >= (3, 10) and version < (3, 13)
    return ok, f"Python {version.major}.{version.minor}.{version.micro} ({platform.system()} {platform.release()})"


def installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def install_requirements() -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS), "--disable-pip-version-check"]
    print("Exécution :", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def download_nltk_data() -> dict[str, bool]:
    import nltk

    status: dict[str, bool] = {}
    for pkg in NLTK_DATA:
        base = f"tokenizers/{pkg}" if pkg in ("punkt", "punkt_tab") else f"corpora/{pkg}"
        # NLTK peut stocker le corpus en dossier décompressé ou en archive .zip (wordnet, omw-1.4).
        candidates = (base, f"{base}.zip")
        found = False
        for rel in candidates:
            try:
                nltk.data.find(rel)
                found = True
                break
            except LookupError:
                continue
        status[pkg] = True if found else bool(nltk.download(pkg, quiet=True))
    return status


def verify_imports() -> dict[str, str | None]:
    """Vérifie les importations, en important torch AVANT sklearn/nltk/ogb sous Windows.

    Sous Windows natif, le chargement préalable de la copie privée du runtime C++
    ``sklearn/.libs/msvcp140.dll`` (déclenché par ``sklearn`` ou ``nltk``) fait échouer
    l'initialisation ultérieure de ``torch/lib/c10.dll`` avec WinError 1114. Une fois
    cette DLL chargée, l'échec est irréversible dans le processus : torch doit être
    importé en premier.
    """
    import torch  # noqa: F401 - préchargement de torch avant sklearn/nltk/OGB sous Windows

    results: dict[str, str | None] = {}
    modules = [
        "torch", "ogb.nodeproppred", "numpy", "pandas", "pyarrow", "scipy",
        "sklearn", "gensim", "pyspark", "sentence_transformers", "transformers",
        "faiss", "networkx", "streamlit", "matplotlib", "seaborn", "pytest",
        "yaml", "requests", "nltk",
    ]
    for name in modules:
        try:
            __import__(name)
            results[name] = installed_version(name.split(".")[0]) or "ok"
        except Exception as exc:  # noqa: BLE001
            results[name] = f"ÉCHEC : {type(exc).__name__}: {exc}"
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Vérifier et installer les dépendances du projet")
    parser.add_argument("--check", action="store_true", help="Vérifier uniquement, sans installer")
    parser.add_argument("--install-nltk", action="store_true", help="Télécharger les corpus NLTK")
    args = parser.parse_args()

    py_ok, py_info = check_python()
    print(py_info)
    missing = [p for p in REQUIRED_PACKAGES if installed_version(p) is None]
    print("Paquets manquants :", missing or "aucun")

    if missing and not args.check:
        install_requirements()
    elif missing:
        print("Exécutez sans --check pour installer les paquets manquants.")

    # Charger torch avant download_nltk_data() qui importe nltk (ordre des DLL sous Windows).
    if "torch" not in missing:
        import torch  # noqa: F401

    nltk_status = download_nltk_data() if (args.install_nltk or not args.check) else {}
    import_status = verify_imports()
    failures = {k: v for k, v in import_status.items() if isinstance(v, str) and v.startswith("ÉCHEC")}

    report = {
        "python": py_info,
        "python_supported": py_ok,
        "platform": platform.platform(),
        "package_versions": {p: installed_version(p) for p in REQUIRED_PACKAGES},
        "nltk_data": nltk_status,
        "imports": import_status,
        "failures": failures,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Échecs d'importation :", failures or "aucun")
    print("Rapport d'environnement :", REPORT_PATH)
    return 1 if (not py_ok or failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
