"""Point d'entrée principal du moteur de recherche sémantique Semantic Scholar.

Exemples :
    python run.py --stage setup
    python run.py --stage download
    python run.py --mode dev --stage pipeline
    python run.py --mode dev --stage experiments
    python run.py --stage validate
    python run.py --app
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch  # noqa: F401 - charger torch en premier dans le point d'entrée Windows

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_script(name: str, extra: list[str] | None = None) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / name)] + (extra or [])
    print("Exécution :", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


def run_pipeline(mode: str, methods: list[str], no_library_pr: bool) -> int:
    for stage in ("download", "integrate", "preprocess", "textmining", "embeddings", "graph"):
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_pipeline.py"),
            "--mode", mode, "--stage", stage, "--methods", *methods,
        ]
        if no_library_pr and stage == "graph":
            cmd.append("--no-library-pr")
        print("Exécution :", " ".join(cmd))
        code = subprocess.call(cmd, cwd=str(ROOT))
        if code != 0:
            return code
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Moteur de recherche sémantique multi-paradigmes")
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    parser.add_argument(
        "--stage",
        choices=["setup", "download", "integrate", "preprocess", "textmining", "embeddings", "graph", "pipeline", "experiments", "validate"],
        default="validate",
    )
    parser.add_argument("--experiments", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", default=["lsa", "fasttext", "transformer"])
    parser.add_argument("--no-library-pr", action="store_true")
    parser.add_argument("--app", action="store_true", help="Lancer l'interface Streamlit")
    args = parser.parse_args()

    if args.app:
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py")],
            cwd=str(ROOT),
        )
    mode_args = ["--mode", args.mode] if args.mode else []
    if args.stage == "setup":
        return run_script("setup_environment.py")
    if args.stage == "validate":
        return run_script("validate_project.py", mode_args)
    if args.stage in {"download", "integrate", "preprocess", "textmining", "embeddings", "graph"}:
        return run_script("run_pipeline.py", mode_args + ["--stage", args.stage, "--methods", *args.methods] + (["--no-library-pr"] if args.no_library_pr else []))
    if args.stage == "pipeline":
        return run_pipeline(args.mode or "dev", args.methods, args.no_library_pr)
    if args.stage == "experiments":
        return run_script("run_experiments.py", mode_args + ["--experiments", *[str(x) for x in args.experiments]])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
