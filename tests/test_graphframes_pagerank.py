"""Tests pour PageRank distribué GraphFrames natif (``GraphFrame.pageRank``), comparaison et CLI isolé.

Les tests d'intégration Spark/GraphFrames ne s'exécutent que si le jar officiel et les bindings
Python ont été fournis sur la machine (ici dans ``<temp>/graphframes_runtime`` après accord
utilisateur). En production, ``src/graph/pagerank_graphframes.py`` ne contient aucun repli :
l'absence du jar lève toujours ``GraphFramesUnavailableError`` et GraphX ne fournit pas de
booléen ``converged`` (le rapport expose honnêtement ``None`` et le résidu L1 mesuré après coup).
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import Config
from src.graph.pagerank_graphframes import (
    GRAPHFRAMES_JAR_FILENAME,
    GraphFramesPageRankResult,
    GraphFramesUnavailableError,
    _align_and_normalize_raw_ranks,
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


def _persisted_rdd_count(spark) -> int:
    return int(spark.sparkContext._jsc.getPersistentRDDs().size())


@pytest.fixture
def _test_timeout_guard(request):
    """Garde-fou dur anti-blocage (sans dépendance pytest-timeout, non installé).

    Si le test dépasse la limite (240 s par défaut pour Spark, 330 s pour les CLI qui ont
    leur propre timeout subprocess à 300 s), on écrit explicitement la cause sur stderr,
    on rafraîchit les flux et on termine le processus en code 3 (échec franc, jamais silencieux).
    """
    limit_sec = float(getattr(request, "param", 240))

    def _on_timeout() -> None:
        sys.stderr.write(
            f"\n[TIMEOUT GARDE-FOU] Le test {request.node.nodeid} a depasse {limit_sec:.0f} s : "
            "arret force du processus pytest (code 3) pour eviter tout blocage indefini.\n"
        )
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(3)

    timer = threading.Timer(limit_sec, _on_timeout)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def _run_cli_killing_tree_on_timeout(cmd: list[str], env: dict[str, str], timeout: float) -> subprocess.CompletedProcess:
    """Exécuter la CLI avec timeout, en tuant tout l'arbre (dont java.exe) si timeout dépassé."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=30,
        )
        out, err = proc.communicate(timeout=30)
        raise AssertionError(
            f"Timeout de {timeout} s dépassé pour {cmd} (arbre de processus tué via taskkill /T).\n"
            f"Stdout (fin) :\n{out[-2000:]}\nStderr (fin) :\n{err[-2000:]}"
        )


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
# 1. Tests unitaires sans JVM : erreurs explicites, normalisation, aucun repli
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
    with pytest.raises(ValueError, match="alpha"):
        pagerank_graphframes(None, None, num_nodes=6, alpha=0.0)
    with pytest.raises(ValueError, match="tol"):
        pagerank_graphframes(None, None, num_nodes=6, tol=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        pagerank_graphframes(None, None, num_nodes=6, max_iter=0)
    with pytest.raises(ValueError, match="num_nodes"):
        pagerank_graphframes(None, None, num_nodes=0)
    with pytest.raises(ValueError, match="mode"):
        pagerank_graphframes(None, None, num_nodes=6, mode="inexistant")


def test_align_and_normalize_raw_ranks_strict():
    rows = [{"id": 1, "pagerank": 3.0}, {"id": 0, "pagerank": 1.0}]
    ranks, raw_sum = _align_and_normalize_raw_ranks(rows, 2)
    np.testing.assert_allclose(ranks, [0.25, 0.75], atol=1e-15)
    assert raw_sum == pytest.approx(4.0)
    assert ranks.sum() == pytest.approx(1.0, abs=1e-15)

    with pytest.raises(RuntimeError, match="manquants"):
        _align_and_normalize_raw_ranks([{"id": 0, "pagerank": 1.0}], 2)
    with pytest.raises(RuntimeError, match="dupliqué"):
        _align_and_normalize_raw_ranks(
            [{"id": 0, "pagerank": 1.0}, {"id": 0, "pagerank": 2.0}], 2
        )
    with pytest.raises(RuntimeError, match="hors bornes"):
        _align_and_normalize_raw_ranks([{"id": 5, "pagerank": 1.0}], 2)
    with pytest.raises(RuntimeError, match="non finie"):
        _align_and_normalize_raw_ranks(
            [{"id": 0, "pagerank": float("nan")}, {"id": 1, "pagerank": 1.0}], 2
        )
    with pytest.raises(RuntimeError, match="négative"):
        _align_and_normalize_raw_ranks(
            [{"id": 0, "pagerank": -1.0}, {"id": 1, "pagerank": 2.0}], 2
        )


def test_run_graphframes_comparison_refuses_non_spark_config(tmp_path):
    cfg = _make_isolated_spark_cfg(tmp_path)
    cfg.data["preprocessing"]["spark"]["enabled"] = False
    with pytest.raises(ValueError, match="preprocessing.spark.enabled"):
        run_graphframes_comparison(cfg)
    assert not (cfg.path("processed_dir") / "graphframes_pagerank.npy").exists()


def test_compare_rank_vectors_metrics():
    r1 = np.array([0.5, 0.3, 0.2])
    r2 = np.array([0.5, 0.3, 0.2])
    gf_res = GraphFramesPageRankResult(
        ranks=r1,
        raw_ranks_sum=3.0,
        num_nodes=3,
        num_edges_unique=2,
        dangling_nodes=1,
        alpha=0.85,
        reset_probability=0.15,
        mode="max_iter",
        max_iter_requested=100,
        tol_requested=1e-6,
        iterations_executed=100,
        converged_reported_by_graphx=None,
        residual_l1_google=1e-12,
        converged_residual_lt_tol=True,
        dangling_mass_normalized=0.05,
        elapsed_pagerank_call_sec=0.1,
        elapsed_collect_and_stats_sec=0.05,
        elapsed_total_sec=0.2,
    )
    sc_res = PageRankResult(ranks=r2, iterations=5, converged=True, final_l1_error=1e-9)
    comp = compare_rank_vectors(r1, r2, gf_res, sc_res)
    assert comp["l1_difference"] == 0.0
    assert comp["max_absolute_difference"] == 0.0
    assert comp["top10_overlap"] == 3
    assert comp["graphframes_converged_reported_by_graphx"] is None
    assert comp["graphframes_reset_probability"] == pytest.approx(0.15)
    assert comp["scratch_converged"] is True

    with pytest.raises(ValueError, match="Dimensions"):
        compare_rank_vectors(np.array([0.5, 0.5]), np.array([1.0]))


# ---------------------------------------------------------------------------
# 2. Tests d'intégration Spark + GraphFrames réels (jar présent sur la machine)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="function")
def gf_spark(tmp_path_factory):
    """Une session Spark neuve par test : au plus 1 à 2 appels pageRank() par session JVM.

    Évite l'accumulation de lignages/caches GraphX entre tests sur une session partagée.
    """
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
    # PySpark sous Windows ne tue la JVM qu'a l'atexit du processus Python : spark.stop() seul
    # laisse un java.exe inactif immobiliser ~900 Mo de RAM pendant les tests suivants.
    # On capture donc la gateway avant spark.stop() pour terminer aussi le processus JVM en fin de test.
    gateway = getattr(spark.sparkContext, "_gateway", None)
    try:
        yield spark
    finally:
        spark.stop()
        from pyspark import SparkContext
        from pyspark.sql import SparkSession

        if gateway is not None:
            try:
                gateway.shutdown()
            except Exception as exc:  # noqa: BLE001 - avertir explicitement sans jamais masquer
                warnings.warn(f"Fermeture Py4J apres spark.stop() : {type(exc).__name__}: {exc}")
            proc = getattr(gateway, "proc", None)
            if proc is not None and proc.poll() is None:
                if os.name == "nt":
                    res = subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True, text=True, timeout=30,
                    )
                    if res.returncode != 0 and proc.poll() is None:
                        warnings.warn(f"taskkill /F /T JVM gateway incomplet : {res.stderr or res.stdout}")
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        with SparkContext._lock:
            SparkContext._active_spark_context = None
            SparkContext._gateway = None
            SparkContext._jvm = None
        SparkSession._instantiatedSession = None
        SparkSession._activeSession = None
        gc.collect()


@pytest.mark.usefixtures("_test_timeout_guard")
@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_graphframes_native_pagerank_matches_scratch_and_cleans_rdds(gf_spark, tiny_adj):
    _jar, py_parent = resolve_graphframes_paths()

    # edges_df avec doublons et identifiants invalides : doit être dédupliqué et filtré.
    src, dst = tiny_adj.nonzero()
    raw_edges = list(zip(src.tolist(), dst.tolist()))
    noisy_edges = raw_edges + raw_edges[:3] + [(999, 0), (1, -5)]
    edges_df = gf_spark.createDataFrame(noisy_edges, ["src", "dst"])

    rdds_before = _persisted_rdd_count(gf_spark)
    gf_res = pagerank_graphframes(
        gf_spark, edges_df, num_nodes=6, alpha=0.85, tol=1e-9, max_iter=40,
        mode="max_iter", python_dir=py_parent,
    )
    sc_res = pagerank_power_iteration(tiny_adj, alpha=0.85, tol=1e-12, max_iter=500)

    assert isinstance(gf_res, GraphFramesPageRankResult)
    assert gf_res.mode == "max_iter"
    assert gf_res.iterations_executed == 40
    # GraphX ne fournit aucun booléen de convergence ni historique L1 : on ne les invente pas.
    assert gf_res.converged_reported_by_graphx is None
    assert gf_res.l1_errors == []
    assert gf_res.reset_probability == pytest.approx(0.15)
    assert gf_res.dangling_nodes == 1 and sc_res.dangling_nodes == 1
    assert gf_res.num_edges_unique == int(tiny_adj.nnz)
    # GraphX normalizeRankSum met la somme brute à N (pas à 1) ; notre sortie est normalisée à 1.
    assert gf_res.raw_ranks_sum == pytest.approx(6.0, rel=1e-6)
    assert gf_res.ranks.shape == (6,)
    assert gf_res.ranks.sum() == pytest.approx(1.0, abs=1e-12)
    assert sc_res.converged
    # Le point fixe normalisé de GraphX (sans redistribution explicite des pendants par pas)
    # coïncide avec celui du from-scratch sur ce petit graphe après convergence.
    np.testing.assert_allclose(gf_res.ranks, sc_res.ranks, atol=1e-9, rtol=1e-6)
    assert gf_res.residual_l1_google < 1e-9
    assert gf_res.converged_residual_lt_tol is True
    # Le nœud isolé (id=5, unique pendant de tiny_adj) reçoit sa part de téléportation, non nulle.
    assert gf_res.ranks[5] > 0.0
    # Aucune fuite de RDD persistés dans la SparkContext après l'appel.
    assert _persisted_rdd_count(gf_spark) == rdds_before

    # Cas limite : 4 sommets isolés sans aucune arête -> chacun reçoit exactement 1/4 de la masse.
    empty_edges = gf_spark.createDataFrame([], "src long, dst long")
    iso_res = pagerank_graphframes(
        gf_spark, empty_edges, num_nodes=4, alpha=0.85, tol=1e-6, max_iter=10,
        mode="max_iter", python_dir=py_parent,
    )
    assert iso_res.dangling_nodes == 4
    np.testing.assert_allclose(iso_res.ranks, [0.25, 0.25, 0.25, 0.25], atol=1e-12)
    assert iso_res.ranks.sum() == pytest.approx(1.0, abs=1e-12)
    assert _persisted_rdd_count(gf_spark) == rdds_before

    # Refus explicite d'un non-DataFrame Spark (pas de conversion silencieuse) et de colonnes absentes.
    with pytest.raises(ValueError, match="DataFrame Spark"):
        pagerank_graphframes(gf_spark, [(0, 1)], num_nodes=6, python_dir=py_parent)
    bad_cols = gf_spark.createDataFrame([(0, 1)], ["a", "b"])
    with pytest.raises(ValueError, match="src"):
        pagerank_graphframes(gf_spark, bad_cols, num_nodes=6, python_dir=py_parent)


@pytest.mark.usefixtures("_test_timeout_guard")
@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_graphframes_native_pagerank_tol_mode_honest_reporting(gf_spark, tiny_adj):
    _jar, py_parent = resolve_graphframes_paths()
    src, dst = tiny_adj.nonzero()
    edges_df = gf_spark.createDataFrame(list(zip(src.tolist(), dst.tolist())), ["src", "dst"])

    rdds_before = _persisted_rdd_count(gf_spark)
    gf_res = pagerank_graphframes(
        gf_spark, edges_df, num_nodes=6, alpha=0.85, tol=1e-6, max_iter=100,
        mode="tol", python_dir=py_parent,
    )
    sc_exact = pagerank_power_iteration(tiny_adj, alpha=0.85, tol=1e-12, max_iter=500)

    assert gf_res.mode == "tol"
    assert gf_res.iterations_executed is None  # Pregel tol non borné par max_iter et nb de pas non exposé
    assert gf_res.converged_reported_by_graphx is None
    assert gf_res.ranks.shape == (6,)
    assert gf_res.ranks.sum() == pytest.approx(1.0, abs=1e-12)
    # En mode tol, le critère est un seuil local sur delta (non le L1 global) : écart petit mais non nul.
    assert float(np.abs(gf_res.ranks - sc_exact.ranks).sum()) < 1e-4
    assert _persisted_rdd_count(gf_spark) == rdds_before


@pytest.mark.usefixtures("_test_timeout_guard")
@pytest.mark.skipif(not RUNTIME_PRESENT, reason="Jar ou bindings GraphFrames absents (test externe optionnel)")
def test_run_graphframes_comparison_writes_only_isolated_dirs(gf_spark, tmp_path):
    num_nodes = 32
    rng = np.random.default_rng(7)
    src = rng.integers(0, 20, size=120)  # sommets 20..31 majoritairement pendants
    dst = rng.integers(0, num_nodes, size=120)
    edges_pdf = pd.DataFrame({"src": src.astype("int64"), "dst": dst.astype("int64")})

    cfg = _make_isolated_spark_cfg(tmp_path, num_nodes=num_nodes)
    # maxIter bas (60 au lieu de 200) : tol=1e-9 conservé pour le scratch et toutes les
    # assertions de précision (l1 < 1e-6, max_abs < 1e-7) sont strictement inchangées.
    # Un seul appel pageRank() a lieu dans ce test, sur sa propre session Spark.
    cfg.data["graph"]["max_iter"] = 60
    write_parquet(edges_pdf, cfg.path("parquet_dir") / "edges.parquet")

    # Sentinelle : le global_pagerank.npy existant ne doit pas être écrasé (ni touché).
    sentinel = np.full(num_nodes, 1.0 / num_nodes, dtype=np.float64)
    np.save(cfg.path("processed_dir") / "global_pagerank.npy", sentinel)
    sentinel_path = cfg.path("processed_dir") / "global_pagerank.npy"
    sentinel_bytes = sentinel_path.read_bytes()
    sentinel_mtime = sentinel_path.stat().st_mtime_ns

    _jar, py_parent = resolve_graphframes_paths()
    out = run_graphframes_comparison(cfg, with_networkx=True, spark=gf_spark, python_dir=py_parent)
    comp = out["comparison"]
    report = out["report"]

    assert comp["alpha"] == pytest.approx(0.85)
    assert comp["l1_difference"] < 1e-6
    assert comp["max_absolute_difference"] < 1e-7
    assert comp["spearman_correlation"] > 0.9999
    assert comp["top10_overlap"] == 10
    assert comp["graphframes_converged_reported_by_graphx"] is None
    assert comp["graphframes_raw_sum_before_normalization"] == pytest.approx(num_nodes, rel=1e-6)
    assert comp["dead_end_analysis"]["dangling_nodes"] > 0
    assert comp["dead_end_analysis"]["graphframes_dangling_mass_normalized"] > 0
    assert report["sum_after_normalization"] == pytest.approx(1.0, abs=1e-12)
    assert report["converged_reported_by_graphx"] is None
    assert report["raw_ranks_sum_before_normalization"] == pytest.approx(num_nodes, rel=1e-6)
    assert report["dangling_nodes"] > 0
    assert report["global_pagerank_npy_modified"] is False
    assert comp["existing_global_pagerank_npy_read_only"]["read_only_check"] is True

    proc_dir = cfg.path("processed_dir")
    produced = {"graphframes_pagerank.npy", "graphframes_pagerank_report.json", "graphframes_vs_scratch_pagerank.json"}
    for name in produced:
        assert (proc_dir / name).is_file()
    # Aucun autre fichier créé dans processed_dir (notamment pas global_pagerank_report.json ni scratch).
    assert {p.name for p in proc_dir.iterdir()} == produced | {"global_pagerank.npy"}
    assert Path(report["pagerank_npy_output"]).parent.resolve() == proc_dir.resolve()
    assert sentinel_path.read_bytes() == sentinel_bytes
    assert sentinel_path.stat().st_mtime_ns == sentinel_mtime

    loaded = np.load(proc_dir / "graphframes_pagerank.npy")
    assert loaded.shape == (num_nodes,)
    assert loaded.sum() == pytest.approx(1.0, abs=1e-12)

    loaded_comp = json.loads((proc_dir / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))
    assert loaded_comp["graphframes_jar_sha256"] == report["graphframes_jar_sha256"]
    assert "networkx_crosscheck" in loaded_comp
    assert "dead_end_handling_explanation" in loaded_comp


@pytest.mark.parametrize("_test_timeout_guard", [330], indirect=True)
@pytest.mark.usefixtures("_test_timeout_guard")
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
        # max_iter bas (40, comme le test unitaire Spark) : sur ce graphe de 48 sommets, le scratch
        # tol=1e-9 converge en 18 pas et GraphX atteint le meme point fixe a maxIter=40 (L1 theorique
        # vs scratch ~1.4e-10 << 1e-6). maxIter=200 avait depasse le timeout de 300 s sur ce PC 8 Go
        # (lignee GraphX non checkpointee, prevRankGraph depersiste a chaque pas, JVM inactives en RAM).
        # Toutes les assertions ci-dessous et les timeouts (300 s subprocess / 330 s watchdog) sont inchanges.
        "graph": {"alpha": 0.85, "tol": 1e-9, "max_iter": 40},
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
    proc = _run_cli_killing_tree_on_timeout(
        [
            sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"),
            "--mode", "dev", "--stage", "graphframes", "--no-library-pr",
        ],
        env=env, timeout=300,
    )
    assert proc.returncode == 0, f"Échec CLI graphframes :\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    comp = json.loads((tmp_path / "processed" / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))
    assert comp["l1_difference"] < 1e-6
    assert comp["top10_overlap"] == 10
    assert comp["graphframes_sum"] == pytest.approx(1.0, abs=1e-12)
    assert comp["graphframes_raw_sum_before_normalization"] == pytest.approx(num_nodes, rel=1e-6)
    assert not (tmp_path / "processed" / "global_pagerank.npy").exists()


def test_cli_graphframes_refuses_when_spark_disabled(tmp_path):
    num_nodes = 16
    cfg_path = tmp_path / "config_no_spark.yaml"
    cfg_yaml = {
        "mode": "dev",
        "project": {"name": "cli_gf_nospark", "random_seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "parquet_dir": str(tmp_path / "parquet"),
            "models_dir": str(tmp_path / "models"),
            "indexes_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
            "tables_dir": str(tmp_path / "results" / "tables"),
            "logs_dir": str(tmp_path / "logs"),
            "queries_file": str(tmp_path / "queries.json"),
        },
        "dataset": {"expected_nodes": num_nodes},
        "preprocessing": {"spark": {"enabled": False}},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_yaml), encoding="utf-8")
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"src": [0], "dst": [1]}).to_parquet(parquet_dir / "edges.parquet", index=False)

    env = os.environ.copy()
    env["SEARCH_CONFIG"] = str(cfg_path)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = _run_cli_killing_tree_on_timeout(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"), "--mode", "dev", "--stage", "graphframes"],
        env=env, timeout=60,
    )
    assert proc.returncode == 1
    assert "preprocessing.spark.enabled" in (proc.stderr + proc.stdout)
    assert not (tmp_path / "processed" / "graphframes_pagerank.npy").exists()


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
    proc = _run_cli_killing_tree_on_timeout(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"), "--mode", "dev", "--stage", "graphframes"],
        env=env, timeout=60,
    )
    assert proc.returncode == 1
    assert "protégé" in (proc.stderr + proc.stdout)
