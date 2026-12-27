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
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def download_nltk_data() -> dict[str, bool]:
    import nltk

    status: dict[str, bool] = {}
    for pkg in NLTK_DATA:
        try:
            nltk.data.find(f"corpora/{pkg}" if pkg != "punkt_tab" else "tokenizers/punkt_tab")
            status[pkg] = True
        except LookupError:
            status[pkg] = bool(nltk.download(pkg, quiet=True))
    return status


def verify_imports() -> dict[str, str | None]:
    """Verify imports, importing torch BEFORE ogb.nodeproppred on Windows.

    On native Windows, numpy/scipy/sklearn loaded first can initialise an
    incompatible OpenMP DLL, making ``import torch`` fail with WinError 1114
    when triggered indirectly through ``ogb.nodeproppred.evaluate``.
    """
    import torch  # noqa: F401 - Windows DLL-order workaround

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
            results[name] = f"FAIL: {type(exc).__name__}: {exc}"
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and install project dependencies")
    parser.add_argument("--check", action="store_true", help="Only check, do not install")
    parser.add_argument("--install-nltk", action="store_true", help="Download NLTK corpora")
    args = parser.parse_args()

    py_ok, py_info = check_python()
    print(py_info)
    missing = [p for p in REQUIRED_PACKAGES if installed_version(p) is None]
    print("Missing packages:", missing or "none")

    if missing and not args.check:
        install_requirements()
    elif missing:
        print("Run without --check to install missing packages.")

    nltk_status = download_nltk_data() if (args.install_nltk or not args.check) else {}
    import_status = verify_imports()
    failures = {k: v for k, v in import_status.items() if isinstance(v, str) and v.startswith("FAIL")}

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
    print("Import failures:", failures or "none")
    print("Environment report:", REPORT_PATH)
    return 1 if (not py_ok or failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
