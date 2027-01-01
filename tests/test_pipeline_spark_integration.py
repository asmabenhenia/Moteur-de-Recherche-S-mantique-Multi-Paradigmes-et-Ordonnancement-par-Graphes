"""Tests d'intégration du pipeline principal branché sur PySpark (Step B).

Vérifie, via de vrais sous-processus CLI lancés avec ``SEARCH_CONFIG`` isolé sous ``tmp_path``
(hors du dépôt et hors OneDrive) :
- ``preprocess`` et ``textmining`` exécutent réellement PySpark lorsque
  ``preprocessing.spark.enabled: true`` et écrivent dans les dossiers du ``SEARCH_CONFIG`` ;
- le TF-IDF de ``textmining`` est bien le TF-IDF Spark (table Parquet écrite par Spark +
  ``SparkTfidfQueryModel``), sans aucun artefact scikit-learn (``tfidf_vectorizer.pkl`` /
  ``tfidf_matrix.npz``) ;
- les étapes aval ``embeddings`` (LSA), ``graph``, ``search`` et l'expérience 3
  (``run_experiments.py``) lisent ces sorties et écrivent uniquement dans les dossiers
  isolés de ``SEARCH_CONFIG`` ;
- aucun chemin protégé du projet (``data/parquet``, ``results/logs``, ``results/tables``)
  n'est accepté comme cible, et aucun échec Java/Spark ni absence de sortie Spark ne provoque
  de repli vers pandas, ``documents.parquet`` ou scikit-learn.

Les tests CLI utilisent chacun leur propre sous-processus (JVM démarrée puis arrêtée par
l'étape elle-même) : aucune ``SparkSession`` n'est partagée avec la JVM du processus pytest.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import PROJECT_ROOT

RUN_PIPELINE = PROJECT_ROOT / "scripts" / "run_pipeline.py"
RUN_EXPERIMENTS = PROJECT_ROOT / "scripts" / "run_experiments.py"

EXPECTED_PROCESSED_COLUMNS = [
    "node_id", "paper_id", "title", "abstract", "year", "label", "split",
    "clean_title", "clean_abstract", "clean_text", "processed_text", "tokens",
    "bigrams", "trigrams", "token_count",
]

PROJECT_LOGS = (
    PROJECT_ROOT / "results" / "logs" / "pipeline.log",
    PROJECT_ROOT / "results" / "logs" / "experiments.log",
)


# ---------------------------------------------------------------------------
# Helpers (chemins, empreintes, corpus synthétique, YAML isolé, sous-processus)
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str | None:
    import hashlib

    if not path.exists() or path.is_dir():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_state(path: Path) -> tuple:
    """Empreinte stable d'un fichier projet (existence, taille, mtime_ns, sha256)."""
    if not path.exists():
        return (False, None, None, None)
    st = path.stat()
    return (True, st.st_size, st.st_mtime_ns, _sha256(path))


def _project_logs_states() -> dict[str, tuple]:
    return {str(p): _file_state(p) for p in PROJECT_LOGS}


def _synthetic_documents(n_docs: int = 48) -> pd.DataFrame:
    """Documents synthétiques variés avec ``node_id`` petits (0..n-1) compatibles avec le graphe."""
    phrases = [
        "graph neural networks for node classification with message passing",
        "neural networks learn representations from citation networks",
        "semantic search with latent semantic analysis and graph embeddings",
        "information retrieval ranking models with probabilistic relevance",
        "attention mechanisms improve graph neural network representations",
        "community detection and spectral clustering in citation graphs",
        "machine learning models for text classification and information extraction",
        "distributed computing with large scale graph processing systems",
        "deep neural networks for link prediction in knowledge graphs",
        "random walks and pagerank algorithms for web graph mining",
        "transformer language models pretraining for scientific document retrieval",
        "probabilistic topic models and bayesian inference on text corpora",
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n_docs):
        a = phrases[i % len(phrases)]
        b = phrases[(i * 3 + 1) % len(phrases)]
        c = phrases[(i * 7 + 5) % len(phrases)]
        d = phrases[(i * 5 + 2) % len(phrases)]
        rows.append(
            {
                "node_id": np.int64(i),
                "paper_id": f"arxiv-synth-{2000 + (i % 9)}.{1000 + i}",
                "title": f"{a} with {b}",
                "abstract": (
                    f"We study {b} and {c}. This paper proposes {d} for large scale benchmarks. "
                    f"Experiments on citation networks show that {a} improves retrieval accuracy ({i})."
                ),
                "year": np.int32(2012 + (i % 12)),
                "label": np.int16(i % 6),
                "split": "train" if i % 3 else "test",
            }
        )
    pdf = pd.DataFrame(rows)
    pdf["node_id"] = pdf["node_id"].astype("int64")
    pdf["year"] = pdf["year"].astype("int32")
    pdf["label"] = pdf["label"].astype("int16")
    assert len(pdf) <= 64  # expected_nodes = 64 dans le YAML de test
    return pdf


def _synthetic_edges(n_docs: int = 48, n_edges: int = 160) -> pd.DataFrame:
    rng = np.random.RandomState(7)
    src = rng.randint(0, n_docs, size=n_edges).astype(np.int64)
    dst = rng.randint(0, n_docs, size=n_edges).astype(np.int64)
    return pd.DataFrame({"src": src, "dst": dst})


def _write_isolated_config(
    root_dir: Path,
    *,
    spark_enabled: bool = True,
    path_overrides: dict[str, str] | None = None,
    config_name: str = "search_config_stepB.yaml",
) -> Path:
    """Créer un vrai YAML complet dont tous les ``paths.*`` pointent par défaut dans ``root_dir``.

    Seuls les chemins explicitement passés dans ``path_overrides`` (pour tester les refus) peuvent
    pointer vers le projet ; ils ne sont alors jamais créés ni modifiés car le pipeline refuse en amont.
    """
    base_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    data = copy.deepcopy(base_cfg)
    data["mode"] = "dev"
    data["dataset"]["expected_nodes"] = 64

    data["paths"] = {
        "raw_dir": str(root_dir / "raw"),
        "processed_dir": str(root_dir / "processed"),
        "parquet_dir": str(root_dir / "parquet"),
        "models_dir": str(root_dir / "models"),
        "indexes_dir": str(root_dir / "indexes"),
        "results_dir": str(root_dir / "results"),
        "figures_dir": str(root_dir / "results" / "figures"),
        "tables_dir": str(root_dir / "results" / "tables"),
        "logs_dir": str(root_dir / "logs"),
        "queries_file": str(root_dir / "config" / "queries.json"),
        "dataset_report": str(root_dir / "processed" / "dataset_report.json"),
    }
    if path_overrides:
        data["paths"].update(path_overrides)

    queries = [
        {"id": "q1", "query": "graph neural networks node classification", "category": "test"},
        {"id": "q2", "query": "semantic search information retrieval", "category": "test"},
        {"id": "q3", "query": "pagerank citation graph ranking", "category": "test"},
    ]
    queries_path = Path(data["paths"]["queries_file"])
    if queries_path.resolve().is_relative_to(root_dir.resolve()):
        queries_path.parent.mkdir(parents=True, exist_ok=True)
        queries_path.write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")

    data["preprocessing"]["spark"]["enabled"] = bool(spark_enabled)
    data["preprocessing"]["spark"]["master"] = "local[2]"
    data["preprocessing"]["spark"]["driver_memory"] = "1g"
    data["preprocessing"]["spark"]["executor_memory"] = "1g"
    data["preprocessing"]["spark"]["shuffle_partitions"] = 8
    data["preprocessing"]["spark"]["input_partitions"] = 2
    data["preprocessing"]["min_bigram_count"] = 1
    data["preprocessing"]["min_trigram_count"] = 1
    data["preprocessing"]["min_pmi_count"] = 1
    data["preprocessing"]["top_collocations"] = 300
    data["lsa"]["n_components"] = 8
    data["lsa"]["min_df"] = 1
    data["lsa"]["max_df"] = 1.0
    data["lsa"]["max_features"] = 2000
    data["ranking"]["candidate_pool"] = 10

    config_path = root_dir / config_name
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return config_path


def _run_cli(
    script: Path,
    args: list[str],
    config_path: Path,
    *,
    extra_env: dict[str, str | None] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    for key in ("SEARCH_SPARK_JAVA_HOME", "JAVA_HOME", "SEARCH_MODE"):
        env.pop(key, None)
    env["SEARCH_CONFIG"] = str(config_path)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value

    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _extract_stage_result(stdout: str, stage: str) -> dict:
    """Extraire l'objet JSON imprimé par ``run_pipeline.py`` pour ``stage`` (après les lignes de log)."""
    decoder = json.JSONDecoder()
    marker = f'{{\n  "stage": "{stage}"'
    idx = stdout.rfind(marker)
    if idx == -1:
        raise AssertionError(f"JSON de résultat introuvable pour l'étape {stage} dans stdout :\n{stdout[-3000:]}")
    obj, _ = decoder.raw_decode(stdout[idx:])
    return obj


def _is_spark_parquet_dir(path: Path) -> bool:
    """Vrai si ``path`` est un dossier Parquet écrit par Spark (``_SUCCESS`` + ``part-*``)."""
    if not path.is_dir():
        return False
    names = [p.name for p in path.iterdir()]
    has_success = any(n == "_SUCCESS" for n in names)
    has_parts = any(n.startswith("part-") and n.endswith(".parquet") for n in names)
    return has_success and has_parts


# ---------------------------------------------------------------------------
# Fixtures partagées au niveau module : un seul prétraitement + textmining Spark
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def isolated_workspace(tmp_path_factory) -> dict[str, Any]:
    """Dossier isolé contenant l'entrée (``documents.parquet``, ``edges.parquet``) et le YAML ``SEARCH_CONFIG``."""
    base = tmp_path_factory.mktemp("stepB_pipeline_principal")
    parquet_dir = base / "parquet"
    parquet_dir.mkdir(parents=True)
    docs_pdf = _synthetic_documents(48)
    input_parquet = parquet_dir / "documents.parquet"
    docs_pdf.to_parquet(input_parquet, index=False, engine="pyarrow")
    _synthetic_edges(48).to_parquet(parquet_dir / "edges.parquet", index=False, engine="pyarrow")

    config_path = _write_isolated_config(base, spark_enabled=True)
    return {
        "base": base,
        "config_path": config_path,
        "parquet_dir": parquet_dir,
        "models_dir": base / "models",
        "processed_dir": base / "processed",
        "results_dir": base / "results",
        "logs_dir": base / "logs",
        "input_parquet": input_parquet,
        "input_sha_before": _sha256(input_parquet),
        "project_logs_before": _project_logs_states(),
        "project_dev_processed": _file_state(PROJECT_ROOT / "data" / "parquet" / "processed_documents.parquet"),
        "n_docs": 48,
    }


@pytest.fixture(scope="module")
def spark_text_runs(isolated_workspace: dict[str, Any]) -> dict[str, subprocess.CompletedProcess[str]]:
    """Lancer réellement ``preprocess`` puis ``textmining`` via ``scripts/run_pipeline.py`` en sous-processus."""
    proc_preprocess = _run_cli(
        RUN_PIPELINE,
        ["--mode", "dev", "--stage", "preprocess"],
        isolated_workspace["config_path"],
        timeout=360,
    )
    proc_textmining = None
    if proc_preprocess.returncode == 0:
        proc_textmining = _run_cli(
            RUN_PIPELINE,
            ["--mode", "dev", "--stage", "textmining"],
            isolated_workspace["config_path"],
            timeout=360,
        )
    return {"preprocess": proc_preprocess, "textmining": proc_textmining}


# ---------------------------------------------------------------------------
# 1. Prétraitement et textmining Spark dans les dossiers de SEARCH_CONFIG
# ---------------------------------------------------------------------------


def test_preprocess_spark_ecrit_dans_les_dossiers_du_search_config(isolated_workspace, spark_text_runs):
    proc = spark_text_runs["preprocess"]
    assert proc.returncode == 0, f"preprocess a échoué (rc={proc.returncode})\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"

    parquet_dir = isolated_workspace["parquet_dir"]
    proc_parquet = parquet_dir / "processed_documents.parquet"
    assert _is_spark_parquet_dir(proc_parquet), f"{proc_parquet} n'est pas un dossier Parquet Spark natif ({list(parquet_dir.iterdir())})"

    df = pd.read_parquet(proc_parquet)
    assert list(df.columns) == EXPECTED_PROCESSED_COLUMNS
    assert len(df) == isolated_workspace["n_docs"]
    assert df["processed_text"].str.len().gt(0).all()

    for name in ("unigrams.parquet", "bigrams_pmi.parquet", "trigrams_pmi.parquet"):
        assert _is_spark_parquet_dir(parquet_dir / name), f"{name} devrait être un dossier Parquet Spark"

    # Rapport écrit par run_spark_text_pipeline dans parquet_dir, sans TF-IDF à cette étape.
    report = json.loads((parquet_dir / "spark_run_report.json").read_text(encoding="utf-8"))
    assert int(report["processed_documents_rows"]) == isolated_workspace["n_docs"]
    summary = _extract_stage_result(proc.stdout, "preprocess")
    assert summary["spark_enabled"] is True
    assert summary["result"]["engine"] == "PySpark"
    assert summary["result"]["tfidf_computed_at_this_stage"] is False

    # L'entrée lue en lecture seule n'a pas été modifiée, et les journaux vont dans logs_dir isolé.
    assert _sha256(isolated_workspace["input_parquet"]) == isolated_workspace["input_sha_before"]
    log_file = isolated_workspace["logs_dir"] / "pipeline.log"
    assert log_file.is_file()
    assert "pipeline" in log_file.read_text(encoding="utf-8")
    for path_str, before in isolated_workspace["project_logs_before"].items():
        assert _file_state(Path(path_str)) == before, f"Log projet modifié : {path_str}"


def test_textmining_spark_tfidf_sans_sklearn_ni_repli(isolated_workspace, spark_text_runs):
    proc = spark_text_runs["textmining"]
    assert proc is not None, "textmining n'a pas été lancé (preprocess a échoué)"
    assert proc.returncode == 0, f"textmining a échoué (rc={proc.returncode})\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"

    parquet_dir = isolated_workspace["parquet_dir"]
    models_dir = isolated_workspace["models_dir"]
    tfidf_dir = parquet_dir / "tfidf_keywords.parquet"
    assert _is_spark_parquet_dir(tfidf_dir), f"{tfidf_dir} doit être un dossier Parquet écrit par Spark"

    kw_df = pd.read_parquet(tfidf_dir)
    assert set(["node_id", "tfidf_keywords", "tfidf_scores"]).issubset(kw_df.columns)
    assert len(kw_df) == isolated_workspace["n_docs"]
    assert kw_df["tfidf_keywords"].map(len).gt(0).all()

    # Modèle de requête Spark sauvegardé, rapport confirmant TF-IDF Spark et aucun sklearn.
    from src.text_mining.spark_tfidf import MODEL_FILENAME, SparkTfidfQueryModel

    model_dir = models_dir / "tfidf_spark"
    assert (model_dir / MODEL_FILENAME).is_file()
    report = json.loads((model_dir / "textmining_spark_report.json").read_text(encoding="utf-8"))
    assert report["tfidf_engine"] == "spark"
    assert report["sklearn_build_tfidf_used"] is False
    assert report["tfidf_keywords_is_spark_directory"] is True
    assert report["tfidf_keywords_rows"] == isolated_workspace["n_docs"]
    assert report["documents_count"] == isolated_workspace["n_docs"]
    assert report["query_model_verification"]["exact_top5_order_matches"] >= int(
        0.95 * report["query_model_verification"]["checked"]
    )

    qm = SparkTfidfQueryModel.from_directory(model_dir)
    assert len(qm.vocabulary) == report["tfidf_vocab"] > 0
    assert len(qm.vectorize_query("graph neural networks").indices) > 0

    # Aucun artefact TF-IDF scikit-learn historique créé dans models_dir.
    assert not (models_dir / "tfidf").exists(), "models/tfidf ne doit pas être créé en mode Spark"
    assert list(models_dir.rglob("tfidf_vectorizer.pkl")) == []
    assert list(models_dir.rglob("tfidf_matrix.npz")) == []

    # BM25 et TextRank produits à partir des sorties Spark dans les dossiers isolés.
    assert (models_dir / "bm25").is_dir()
    tr_df = pd.read_parquet(parquet_dir / "textrank_keywords.parquet")
    assert len(tr_df) == isolated_workspace["n_docs"]

    for path_str, before in isolated_workspace["project_logs_before"].items():
        assert _file_state(Path(path_str)) == before, f"Log projet modifié : {path_str}"


# ---------------------------------------------------------------------------
# 2. Les étapes aval lisent les sorties Spark dans les dossiers de SEARCH_CONFIG
# ---------------------------------------------------------------------------


def test_etapes_aval_embeddings_graph_search_lisent_les_sorties_spark(isolated_workspace, spark_text_runs):
    assert spark_text_runs["textmining"] is not None and spark_text_runs["textmining"].returncode == 0
    cfg_path = isolated_workspace["config_path"]
    parquet_dir = isolated_workspace["parquet_dir"]
    n_docs = isolated_workspace["n_docs"]

    # Embeddings LSA (lit <parquet_dir>/processed_documents.parquet produit par Spark).
    p_emb = _run_cli(RUN_PIPELINE, ["--mode", "dev", "--stage", "embeddings", "--methods", "lsa"], cfg_path, timeout=180)
    assert p_emb.returncode == 0, f"embeddings a échoué :\n{p_emb.stdout[-2000:]}\n{p_emb.stderr[-2000:]}"
    lsa_stats = json.loads(
        (isolated_workspace["results_dir"] / "tables" / "embedding_stats_lsa.json").read_text(encoding="utf-8")
    )
    assert lsa_stats["num_documents"] == n_docs
    assert Path(lsa_stats["documents_source"]) == (parquet_dir / "processed_documents.parquet").resolve()
    assert (isolated_workspace["base"] / "indexes" / "lsa" / "faiss.index").exists()

    # Graphe + PageRank global et NetworkX (lit <parquet_dir>/edges.parquet, écrit dans processed_dir isolé).
    p_graph = _run_cli(RUN_PIPELINE, ["--mode", "dev", "--stage", "graph"], cfg_path, timeout=180)
    assert p_graph.returncode == 0, f"graph a échoué :\n{p_graph.stdout[-2000:]}\n{p_graph.stderr[-2000:]}"
    pr = np.load(isolated_workspace["processed_dir"] / "global_pagerank.npy")
    assert pr.shape == (64,)
    graph_json = _extract_stage_result(p_graph.stdout, "graph")["result"]
    assert Path(graph_json["edges_source"]) == (parquet_dir / "edges.parquet").resolve()
    assert Path(graph_json["pagerank_output"]).parent == isolated_workspace["processed_dir"].resolve()

    # Recherche hybride : lit documents Spark, BM25/TextRank, LSA/FAISS, graphe et modèle TF-IDF Spark.
    p_search = _run_cli(
        RUN_PIPELINE,
        ["--mode", "dev", "--stage", "search", "--search-method", "lsa", "--search-top-k", "5", "--search-max-queries", "2"],
        cfg_path,
        timeout=180,
    )
    assert p_search.returncode == 0, f"search a échoué :\n{p_search.stdout[-2000:]}\n{p_search.stderr[-2000:]}"
    search_res = _extract_stage_result(p_search.stdout, "search")["result"]
    assert search_res["documents_loaded"] == n_docs
    assert search_res["bm25_documents"] == n_docs
    assert search_res["queries_run"] == 2
    assert search_res["tfidf_spark_model_used_for_query_keywords"] is True
    payload = json.loads(Path(search_res["results_json"]).read_text(encoding="utf-8"))
    assert payload["spark_enabled"] is True
    assert Path(payload["documents_source"]) == (parquet_dir / "processed_documents.parquet").resolve()
    assert Path(payload["tfidf_spark_model_dir"]) == (isolated_workspace["models_dir"] / "tfidf_spark").resolve()
    assert len(payload["queries"]) == 2
    assert all(len(q["results"]) > 0 and isinstance(q["tfidf_spark_keywords"], list) for q in payload["queries"])


def test_experience_3_lit_le_tfidf_spark_et_ecrit_dans_search_config(isolated_workspace, spark_text_runs):
    assert spark_text_runs["textmining"] is not None and spark_text_runs["textmining"].returncode == 0
    p_exp = _run_cli(RUN_EXPERIMENTS, ["--mode", "dev", "--experiments", "3"], isolated_workspace["config_path"], timeout=180)
    assert p_exp.returncode == 0, f"expérience 3 a échoué :\n{p_exp.stdout[-2000:]}\n{p_exp.stderr[-2000:]}"

    tables_dir = isolated_workspace["results_dir"] / "tables"
    figures_dir = isolated_workspace["results_dir"] / "figures"
    assert (tables_dir / "exp3_textrank_vs_tfidf.csv").is_file()
    assert (figures_dir / "exp3_multiword_comparison.png").is_file()
    assert (isolated_workspace["logs_dir"] / "experiments.log").is_file()
    assert (isolated_workspace["logs_dir"] / "experiment_timings.json").is_file()

    # Preuve directe : les mots-clés TF-IDF de l'expérience 3 sont exactement ceux du Parquet Spark.
    eval_json = json.loads((tables_dir / "exp3_textrank_evaluation.json").read_text(encoding="utf-8"))
    tfidf_map = pd.read_parquet(isolated_workspace["parquet_dir"] / "tfidf_keywords.parquet").set_index("node_id")["tfidf_keywords"].to_dict()
    assert eval_json["summary"]["num_documents"] == len(eval_json["documents"]) > 0
    for rec in eval_json["documents"]:
        expected_str = ", ".join(list(tfidf_map[rec["node_id"]]))
        assert rec["tfidf_keywords"] == expected_str

    for path_str, before in isolated_workspace["project_logs_before"].items():
        assert _file_state(Path(path_str)) == before, f"Log projet modifié : {path_str}"


# ---------------------------------------------------------------------------
# 3. Refus des dossiers protégés du projet et absence totale de repli silencieux
# ---------------------------------------------------------------------------


def test_refus_parquet_dir_protege_du_projet_avant_toute_ecriture(tmp_path):
    parquet_iso = tmp_path / "entree_iso"
    parquet_iso.mkdir()
    _synthetic_documents(5).to_parquet(parquet_iso / "documents.parquet", index=False)
    proj_parquet = PROJECT_ROOT / "data" / "parquet"
    dev_target = proj_parquet / "processed_documents.parquet"
    dev_before = _file_state(dev_target)
    logs_before = _project_logs_states()

    # parquet_dir pointe vers data/parquet du dépôt ; logs_dir reste isolé pour vérifier qu'aucun log n'y est ouvert.
    cfg_path = _write_isolated_config(
        tmp_path,
        spark_enabled=True,
        path_overrides={"parquet_dir": str(proj_parquet)},
    )
    proc = _run_cli(RUN_PIPELINE, ["--mode", "dev", "--stage", "preprocess"], cfg_path, timeout=60)
    assert proc.returncode != 0
    combined = proc.stdout + "\n" + proc.stderr
    assert "protégé" in combined and "repli" in combined.lower()
    assert not (tmp_path / "logs" / "pipeline.log").exists(), "Le journal ne doit pas être ouvert avant validation des chemins"
    assert _file_state(dev_target) == dev_before
    assert _project_logs_states() == logs_before


def test_refus_logs_et_tables_proteges_pour_pipeline_et_experiences(tmp_path):
    logs_before = _project_logs_states()
    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_before = sorted(p.name for p in tables_dir.iterdir()) if tables_dir.exists() else []

    cfg_logs = _write_isolated_config(
        tmp_path,
        spark_enabled=True,
        path_overrides={"logs_dir": str(PROJECT_ROOT / "results" / "logs")},
        config_name="cfg_logs_proteges.yaml",
    )
    p_pipe = _run_cli(RUN_PIPELINE, ["--mode", "dev", "--stage", "textmining"], cfg_logs, timeout=60)
    assert p_pipe.returncode != 0 and "protégé" in p_pipe.stderr

    p_exp = _run_cli(RUN_EXPERIMENTS, ["--mode", "dev", "--experiments", "3"], cfg_logs, timeout=60)
    assert p_exp.returncode != 0 and "protégé" in p_exp.stderr

    cfg_tables = _write_isolated_config(
        tmp_path,
        spark_enabled=True,
        path_overrides={"tables_dir": str(tables_dir)},
        config_name="cfg_tables_proteges.yaml",
    )
    p_exp_tables = _run_cli(RUN_EXPERIMENTS, ["--mode", "dev", "--experiments", "3"], cfg_tables, timeout=60)
    assert p_exp_tables.returncode != 0 and "protégé" in p_exp_tables.stderr

    assert _project_logs_states() == logs_before
    assert (sorted(p.name for p in tables_dir.iterdir()) if tables_dir.exists() else []) == tables_before


def test_aucun_repli_quand_java_invalide_en_preprocess_et_textmining(tmp_path):
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    _synthetic_documents(6).to_parquet(parquet_dir / "documents.parquet", index=False)
    cfg_path = _write_isolated_config(tmp_path, spark_enabled=True)
    bogus_java = str(tmp_path / "java_inexistant_stepB_test")

    p_pre = _run_cli(
        RUN_PIPELINE,
        ["--mode", "dev", "--stage", "preprocess"],
        cfg_path,
        extra_env={"SEARCH_SPARK_JAVA_HOME": bogus_java},
        timeout=60,
    )
    assert p_pre.returncode != 0
    assert "repli" in (p_pre.stdout + p_pre.stderr).lower()
    assert not (parquet_dir / "processed_documents.parquet").exists(), "Aucun Parquet pandas ne doit remplacer la sortie Spark"

    # Même avec une entrée processed_documents existante (préparée hors test), textmining ne doit pas
    # démarrer de TF-IDF alternatif quand Java est invalide.
    (parquet_dir / "processed_documents.parquet").mkdir()
    p_tm = _run_cli(
        RUN_PIPELINE,
        ["--mode", "dev", "--stage", "textmining"],
        cfg_path,
        extra_env={"SEARCH_SPARK_JAVA_HOME": bogus_java},
        timeout=60,
    )
    assert p_tm.returncode != 0
    assert "repli" in (p_tm.stdout + p_tm.stderr).lower()
    assert not (parquet_dir / "tfidf_keywords.parquet").exists()
    assert not (tmp_path / "models" / "tfidf").exists()
    assert not (tmp_path / "models" / "tfidf_spark" / "spark_tfidf_model.json").exists()


def test_textmining_spark_exige_processed_documents_sans_repli_sur_documents_ou_pandas(tmp_path):
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    # documents.parquet (entrée brute) présent, mais PAS processed_documents.parquet (sortie Spark) :
    # textmining doit échouer explicitement au lieu de lire documents.parquet ou de lancer preprocess pandas.
    _synthetic_documents(6).to_parquet(parquet_dir / "documents.parquet", index=False)
    cfg_path = _write_isolated_config(tmp_path, spark_enabled=True)

    proc = _run_cli(RUN_PIPELINE, ["--mode", "dev", "--stage", "textmining"], cfg_path, timeout=60)
    assert proc.returncode != 0
    combined = proc.stdout + "\n" + proc.stderr
    assert "Aucun repli" in combined and "processed_documents.parquet" in combined
    assert not (parquet_dir / "tfidf_keywords.parquet").exists()
    assert not (tmp_path / "models" / "tfidf").exists()
    assert not (tmp_path / "models" / "bm25").exists()
