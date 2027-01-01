"""Tests pour PageRank distribué GraphFrames : erreurs explicites, parité from-scratch et CLI isolé.

Les tests d'intégration Spark/GraphFrames ne s'exécutent que si le jar officiel et les bindings
Python ont été fournis sur la machine (ici dans ``<temp>/graphframes_runtime`` après accord
utilisateur). En production, ``src/graph/pagerank_graphframes.py`` ne contient aucun repli :
l'absence du jar lève toujours ``GraphFramesUnavailableError``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import Config
from src.graph.pagerank_graphframes import (
    GRAPHFRAMES_JAR_FILENAME,
    GraphFramesUnavailableError,
    compare_rank_vectors,
    default_graphframes_root,
    pagerank_graphframes,
    resolve_graphframes_paths,
    run_graphframes_comparison,
)
from src.graph.pagerank_scratch import PageRankResult, pagerank_power_iteration
from src.utils.file_utils import write_parquet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _runtime_paths_or_none() -> tuple[Path, Path] | None:
    root = default_graphframes_root()
    jar = root / "jars" / GRAPHFRAMES_JAR_FILENAME
    py = root / "python"
    if jar.is_file() and (py / "graphframes" / "classic" / "graphframe.py").is_file():
        return jar, py
    return None


RUNTIME_PRESENT = _runtime_paths_or_none() is not None


def _make_isolated_spark_cfg(tmp_path: Path, num_nodes: int = 32) -> Config:
    data = {
        "project": {"name": "test_gf", "random_seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "parquet_dir": str(tmp_path / "parquet"),
            "models_dir": str(tmp_path / "models"),
            "indexes_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
            "tables_dir": str(tmp_path / "results" / "tables"),
            "logs_dir": str(tmp_path / "results" / "logs"),
            "queries_file": "configs/queries.json",
        },
        "mode": "dev",
        "dataset": {"expected_nodes": num_nodes},
        "preprocessing": {
            "window_size": 4,
            "spark": {
                "enabled": True,
                "master": "local[2]",
                "driver_memory": "1g",
                "executor_memory": "1g",
                "shuffle_partitions": 4,
                "input_partitions": 2,
                "max_result_size": "512m",
            },
        },
        "graph": {"alpha": 0.85, "tol": 1e-9, "max_iter": 200},
    }
    cfg = Config.__new__(Config)
    cfg.config_path = tmp_path / "config_gf.yaml"
    cfg.data = data
    cfg.mode = "dev"
    cfg._resolve_paths()
    cfg.ensure_dirs()
    return cfg


# ---------------------------------------------------------------------------
# 1. Tests unitaires sans JVM : erreurs explicites, aucun repli silencieux
# ---------------------------------------------------------------------------


def test_resolve_graphframes_paths_missing_jar_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("SEARCH_GRAPHFRAMES_JAR", raising=False)
    monkeypatch.delenv("SEARCH_GRAPHFRAMES_HOME", raising=False)
    with pytest.raises(GraphFramesUnavailableError, match="Jar GraphFrames introuvable"):
        resolve_graphframes_paths(jar_path=tmp_path / "inexistant.jar")


def test_resolve_graphframes_paths_missing_python_bindings_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("SEARCH_GRAPHFRAMES_PYTHON_DIR", raising=False)
    dummy_jar = tmp_path / GRAPHFRAMES_JAR_FILENAME
    dummy_jar.write_bytes(b"dummy")
    with pytest.raises(GraphFramesUnavailableError, match="Bindings Python"):
        resolve_graphframes_paths(jar_path=dummy_jar, python_dir=tmp_path / "python_absent")


def test_graphframes_parameter_validation_without_spark():
    with pytest.raises(ValueError, match="alpha"):
        pagerank_graphframes(None, None, num_nodes=6, alpha=1.0)
    with pytest.raises(ValueError, match="tol"):
        pagerank_graphframes(None, None, num_nodes=6, tol=0.0)
    with pytest.raises(ValueError, match="num_nodes"):
        pagerank_graphframes(None, None, num_nodes=0)


def test_run_graphframes_comparison_refuses_non_spark_config(tmp_path):
    cfg = _make_isolated_spark_cfg(tmp_path)
    cfg.data["preprocessing"]["spark"]["enabled"] = False
    with pytest.raises(ValueError, match="preprocessing.spark.enabled"):
        run_graphframes_comparison(cfg)
    assert not (cfg.path("processed_dir") / "graphframes_pagerank.npy").exists()


def test_compare_rank_vectors_metrics():
    r1 = np.array([0.5, 0.3, 0.2])
    r2 = np.array([0.5, 0.3, 0.2])
    res = PageRankResult(ranks=r1, iterations=5, converged=True, final_l1_error=1e-9)
    comp = compare_rank_vectors(r1, r2, res, res)
    assert comp["l1_difference"] == 0.0
    assert comp["max_absolute_difference"] == 0.0
    assert comp["top10_overlap"] == 3


# ---------------------------------------------------------------------------
# 2. Tests d'intégration Spark + GraphFrames réels (jar présent sur la machine)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gf_spark(tmp_path_factory):
    if not RUNTIME_PRESENT:
        pytest.skip("Runtime GraphFrames externe non fourni (jar ou bindings absents) — tests Spark ignorés.")
    from src.utils.spark_session import start_spark_session

    jar, _py = _runtime_paths_or_none()
    spark_cfg = {
        "master": "local[2]",
        "driver_memory": "1g",
        "executor_memory": "1g",
        "shuffle_partitions": 4,
        "max_result_size": "512m",
        "temp_dir": str(tmp_path_factory.mktemp("gf_spark_tmp")),
        "extra_jars": [str(jar)],
    }
    spark = start_spark_session(spark_cfg, project_root=PROJECT_ROOT, app_name="pytest-graphframes")
    try:
        yield spark
    finally:
        spark.stop()


@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_graphframes_pagerank_matches_scratch_with_dead_ends_and_spider_trap(gf_spark, tiny_adj):
    _jar, py_parent = resolve_graphframes_paths()

    # edges_df avec doublons et identifiants invalides : doit être dédupliqué et filtré.
    src, dst = tiny_adj.nonzero()
    raw_edges = list(zip(src.tolist(), dst.tolist()))
    noisy_edges = raw_edges + raw_edges[:3] + [(999, 0), (1, -5)]
    edges_df = gf_spark.createDataFrame(noisy_edges, ["src", "dst"])

    gf_res = pagerank_graphframes(
        gf_spark, edges_df, num_nodes=6, alpha=0.85, tol=1e-10, max_iter=300,
        python_dir=py_parent,
    )
    sc_res = pagerank_power_iteration(tiny_adj, alpha=0.85, tol=1e-10, max_iter=300)

    assert gf_res.converged and sc_res.converged
    assert gf_res.dangling_nodes == 1 and sc_res.dangling_nodes == 1
    assert gf_res.ranks.sum() == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(gf_res.ranks, sc_res.ranks, atol=1e-8, rtol=1e-6)

    # Cas limite : un unique sommet pendant sans arête conserve toute la masse = 1.0.
    empty_edges = (
        gf_spark.range(0, 1)
        .selectExpr("cast(null as bigint) as src", "cast(null as bigint) as dst")
        .where("src is not null")
    )
    single = pagerank_graphframes(
        gf_spark, empty_edges, num_nodes=1, alpha=0.85, tol=1e-10, max_iter=20, python_dir=py_parent,
    )
    assert single.ranks[0] == pytest.approx(1.0, abs=1e-12)
    assert single.dangling_nodes == 1

    # Refus explicite d'un non-DataFrame Spark (pas de conversion silencieuse).
    with pytest.raises(ValueError, match="DataFrame Spark"):
        pagerank_graphframes(gf_spark, [(0, 1)], num_nodes=6, python_dir=py_parent)


@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_run_graphframes_comparison_writes_only_isolated_dirs(gf_spark, tmp_path):
    num_nodes = 32
    rng = np.random.default_rng(7)
    src = rng.integers(0, 20, size=120)  # sommets 20..31 majoritairement pendants
    dst = rng.integers(0, num_nodes, size=120)
    edges_pdf = pd.DataFrame({"src": src.astype("int64"), "dst": dst.astype("int64")})

    cfg = _make_isolated_spark_cfg(tmp_path, num_nodes=num_nodes)
    write_parquet(edges_pdf, cfg.path("parquet_dir") / "edges.parquet")

    # Sentinelle : le global_pagerank.npy existant ne doit pas être écrasé.
    sentinel = np.full(num_nodes, 1.0 / num_nodes, dtype=np.float64)
    np.save(cfg.path("processed_dir") / "global_pagerank.npy", sentinel)
    sentinel_bytes = (cfg.path("processed_dir") / "global_pagerank.npy").read_bytes()

    _jar, py_parent = resolve_graphframes_paths()
    out = run_graphframes_comparison(cfg, with_networkx=True, spark=gf_spark, python_dir=py_parent)
    comp = out["comparison"]
    report = out["report"]

    assert comp["alpha"] == pytest.approx(0.85)
    assert comp["l1_difference"] < 1e-7
    assert comp["max_absolute_difference"] < 1e-8
    assert comp["spearman_correlation"] > 0.999999
    assert comp["top10_overlap"] == 10
    assert report["sum"] == pytest.approx(1.0, abs=1e-9)
    assert report["dangling_nodes"] > 0

    proc_dir = cfg.path("processed_dir")
    for name in ("graphframes_pagerank.npy", "graphframes_pagerank_report.json", "graphframes_vs_scratch_pagerank.json"):
        assert (proc_dir / name).is_file()
    assert Path(report["pagerank_npy_output"]).parent.resolve() == proc_dir.resolve()
    assert (proc_dir / "global_pagerank.npy").read_bytes() == sentinel_bytes

    loaded = np.load(proc_dir / "graphframes_pagerank.npy")
    assert loaded.shape == (num_nodes,)

    loaded_comp = json.loads((proc_dir / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))
    assert loaded_comp["graphframes_jar_sha256"] == report["graphframes_jar_sha256"]
    assert "networkx_crosscheck" in loaded_comp


@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_cli_stage_graphframes_isolated_search_config(tmp_path):
    num_nodes = 48
    rng = np.random.default_rng(11)
    src = rng.integers(0, 30, size=150).astype("int64")
    dst = rng.integers(0, num_nodes, size=150).astype("int64")
    cfg_path = tmp_path / "config_cli_gf.yaml"
    cfg_yaml = {
        "mode": "dev",
        "project": {"name": "cli_gf", "random_seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "parquet_dir": str(tmp_path / "parquet"),
            "models_dir": str(tmp_path / "models"),
            "indexes_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
            "tables_dir": str(tmp_path / "results" / "tables"),
            "logs_dir": str(tmp_path / "results" / "logs"),
            "queries_file": "configs/queries.json",
        },
        "dataset": {"expected_nodes": num_nodes},
        "preprocessing": {
            "window_size": 4,
            "spark": {
                "enabled": True,
                "master": "local[2]",
                "driver_memory": "1g",
                "executor_memory": "1g",
                "shuffle_partitions": 4,
                "input_partitions": 2,
                "max_result_size": "512m",
            },
        },
        "graph": {"alpha": 0.85, "tol": 1e-9, "max_iter": 200},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_yaml), encoding="utf-8")

    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"src": src, "dst": dst}).to_parquet(parquet_dir / "edges.parquet", index=False)

    env = os.environ.copy()
    env["SEARCH_CONFIG"] = str(cfg_path)
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("JAVA_HOME", None)
    env.pop("SEARCH_SPARK_JAVA_HOME", None)
    proc = subprocess.run(
        [
            sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"),
            "--mode", "dev", "--stage", "graphframes", "--no-library-pr",
        ],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=240,
    )
    assert proc.returncode == 0, f"Échec CLI graphframes :\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    comp = json.loads((tmp_path / "processed" / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))
    assert comp["l1_difference"] < 1e-6
    assert comp["top10_overlap"] == 10


def test_cli_graphframes_refuses_protected_paths_before_spark(tmp_path):
    cfg_yaml = {
        "mode": "dev",
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(PROJECT_ROOT / "data" / "processed"),
            "parquet_dir": str(tmp_path / "parquet"),
            "models_dir": str(tmp_path / "models"),
            "indexes_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
            "tables_dir": str(tmp_path / "results" / "tables"),
            "logs_dir": str(tmp_path / "logs"),
            "queries_file": "configs/queries.json",
        },
        "preprocessing": {"spark": {"enabled": True}},
    }
    cfg_file = tmp_path / "bad_cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg_yaml), encoding="utf-8")
    env = os.environ.copy()
    env["SEARCH_CONFIG"] = str(cfg_file)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"), "--mode", "dev", "--stage", "graphframes"],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60,
    )
    assert proc.returncode == 1
    assert "protégé" in (proc.stderr + proc.stdout)
