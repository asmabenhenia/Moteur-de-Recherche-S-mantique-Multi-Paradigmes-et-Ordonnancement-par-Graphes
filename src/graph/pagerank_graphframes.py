"""PageRank global distribué avec GraphFrames (PySpark) et comparaison à l'implémentation from-scratch.

Principe
--------
Le PageRank from-scratch (:func:`src.graph.pagerank_scratch.pagerank_power_iteration`) calcule :

    r(t+1) = alpha * (Q^T r(t) + s(t) * v) + (1 - alpha) * v

où ``Q = D_out^{-1} adj`` (arêtes ``src -> dst`` : ``src`` cite ``dst``), ``v = 1/N`` est la
téléportation uniforme, ``s(t) = sum_{i pendant} r_i(t)`` la masse des nœuds sans arête sortante
(*dead ends*), et ``r(t+1)`` est renormalisé à somme 1. Le critère d'arrêt est
``||r(t+1) - r(t)||_1 < tol`` évalué avant renormalisation, comme dans le from-scratch.

Ici la même itération est exécutée de façon distribuée sur Spark avec
``GraphFrame.aggregateMessages`` : chaque sommet non pendant envoie ``rank / out_deg`` à ses
voisins sortants, chaque sommet récepteur somme les messages reçus (les sommets sans message
reçoivent 0 via ``left join``), et la masse totale des pendants est collectée sous la forme
d'un seul scalaire par itération puis redistribuée uniformément sur tous les sommets.
Le pipeline ``pageRank`` natif de GraphX n'est pas utilisé comme substitut car sa normalisation
et sa gestion des pendants diffèrent de la formule du projet ; GraphFrames sert de moteur de
passage de messages distribué sur le graphe complet des ``N`` sommets.

Aucun téléchargement automatique, aucune installation et aucun repli silencieux vers le
from-scratch ou pandas : toute indisponibilité du jar ou des bindings lève
:class:`GraphFramesUnavailableError`.
"""

from __future__ import annotations

import importlib.machinery
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from src.config import Config, load_config
from src.graph.pagerank_library import pagerank_networkx
from src.graph.pagerank_scratch import PageRankResult, pagerank_power_iteration
from src.utils.file_utils import read_parquet, sha256, write_json
from src.utils.logging_config import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)

GRAPHFRAMES_VERSION = "0.9.0-spark3.5"
GRAPHFRAMES_PYTHON_TAG = "v0.9.0"
GRAPHFRAMES_JAR_FILENAME = f"graphframes-spark3_2.12-{GRAPHFRAMES_VERSION}.jar"


class GraphFramesUnavailableError(RuntimeError):
    """GraphFrames (jar JVM ou bindings Python) est indisponible : erreur explicite sans repli."""


def default_graphframes_root() -> Path:
    """Dossier conventionnel hors dépôt contenant le runtime GraphFrames téléchargé hors ligne."""
    env_root = os.environ.get("SEARCH_GRAPHFRAMES_HOME")
    if env_root:
        return Path(env_root).resolve()
    return (Path(tempfile.gettempdir()) / "graphframes_runtime").resolve()


def resolve_graphframes_paths(
    cfg: Config | None = None,
    jar_path: str | Path | None = None,
    python_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Localiser le jar GraphFrames et le dossier contenant le package Python ``graphframes``.

    Ordre de priorité (aucun téléchargement, aucune installation implicite) :
    1. arguments explicites ``jar_path`` / ``python_dir`` ;
    2. variables d'environnement ``SEARCH_GRAPHFRAMES_JAR`` / ``SEARCH_GRAPHFRAMES_PYTHON_DIR`` ;
    3. clés de configuration ``graph.graphframes_jar`` / ``graph.graphframes_python_dir`` ;
    4. convention ``<temp>/graphframes_runtime/jars/<jar>`` et ``<temp>/graphframes_runtime/python``.
    """
    cfg_jar = cfg.get("graph.graphframes_jar") if cfg is not None else None
    cfg_py = cfg.get("graph.graphframes_python_dir") if cfg is not None else None
    root = default_graphframes_root()

    jar_raw = jar_path or os.environ.get("SEARCH_GRAPHFRAMES_JAR") or cfg_jar
    py_raw = python_dir or os.environ.get("SEARCH_GRAPHFRAMES_PYTHON_DIR") or cfg_py

    jar_file = Path(jar_raw).expanduser().resolve() if jar_raw else (root / "jars" / GRAPHFRAMES_JAR_FILENAME)
    if not jar_file.is_file():
        raise GraphFramesUnavailableError(
            f"Jar GraphFrames introuvable : {jar_file}. "
            "Aucun téléchargement automatique n'est effectué et aucun repli vers le from-scratch n'est permis. "
            "Fournir le jar officiel via SEARCH_GRAPHFRAMES_JAR ou graph.graphframes_jar "
            f"(artefact Maven io.graphframes:graphframes-spark3_2.12:{GRAPHFRAMES_VERSION}, après accord utilisateur)."
        )

    py_base_raw = Path(py_raw).expanduser().resolve() if py_raw else (root / "python").resolve()
    if (py_base_raw / "graphframes").is_dir():
        py_parent = py_base_raw
        pkg_dir = py_base_raw / "graphframes"
    elif py_base_raw.name == "graphframes" and py_base_raw.is_dir():
        py_parent = py_base_raw.parent
        pkg_dir = py_base_raw
    else:
        py_parent = py_base_raw
        pkg_dir = py_base_raw / "graphframes"

    required_py = [
        pkg_dir / "classic" / "graphframe.py",
        pkg_dir / "lib" / "aggregate_messages.py",
    ]
    missing_py = [str(p) for p in required_py if not p.is_file()]
    if missing_py:
        raise GraphFramesUnavailableError(
            f"Bindings Python officiels GraphFrames introuvables (fichiers manquants : {missing_py}). "
            "Aucun pip install ni téléchargement implicite n'est lancé. "
            f"Fournir le dossier 'python' des sources officielles tag {GRAPHFRAMES_PYTHON_TAG} "
            "via SEARCH_GRAPHFRAMES_PYTHON_DIR ou graph.graphframes_python_dir."
        )
    return jar_file, py_parent


def load_graphframes_api(spark: Any, python_dir: str | Path) -> tuple[Any, Any]:
    """Charger ``GraphFrame`` (classique, non Connect) et ``AggregateMessages`` officiels.

    Pourquoi ``graphframes.classic.graphframe`` plutôt que ``from graphframes import GraphFrame`` :
    dans le tag officiel v0.9.0, ``graphframes/__init__.py`` importe ``graphframe.py`` qui importe
    inconditionnellement le client Spark Connect (``graphframes.connect.graphframe_client``), lequel
    exige ``grpc_status`` (paquet ``grpcio-status`` non installé et non nécessaire en Spark classique).
    En mode Spark classique, le ``GraphFrame`` public délègue précisément à ``GraphFrameClassic``
    (même classe ``org.graphframes.GraphFrame`` côté JVM). Les fichiers officiels téléchargés ne sont
    pas modifiés : on expose simplement ``graphframes`` comme paquet pointant sur leur dossier.

    Vérifie également que ``org.graphframes.GraphFramePythonAPI`` est chargeable par le
    classloader de contexte JVM de la session Spark active.
    """
    py_base = Path(python_dir).resolve()
    pkg_dir = py_base / "graphframes"
    if not pkg_dir.is_dir():
        raise GraphFramesUnavailableError(f"Dossier package Python graphframes introuvable : {pkg_dir}")

    if str(py_base) not in sys.path:
        sys.path.insert(0, str(py_base))

    if "graphframes" not in sys.modules:
        pkg = types.ModuleType("graphframes")
        pkg.__path__ = [str(pkg_dir)]
        pkg.__package__ = "graphframes"
        pkg.__version__ = "0.9.0"
        spec = importlib.machinery.ModuleSpec("graphframes", loader=None, is_package=True)
        spec.submodule_search_locations = [str(pkg_dir)]
        pkg.__spec__ = spec
        sys.modules["graphframes"] = pkg

    try:
        from graphframes.classic.graphframe import GraphFrame  # type: ignore[import-not-found]
        from graphframes.lib import AggregateMessages as AM  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - remonter une erreur explicite en français
        raise GraphFramesUnavailableError(
            f"Échec du chargement des classes Python officielles GraphFrames depuis {py_base} : "
            f"{type(exc).__name__}: {exc}. Aucun repli effectué."
        ) from exc

    try:
        spark.sparkContext._jvm.Thread.currentThread().getContextClassLoader().loadClass(
            "org.graphframes.GraphFramePythonAPI"
        )
    except Exception as exc:  # noqa: BLE001
        raise GraphFramesUnavailableError(
            "La classe JVM 'org.graphframes.GraphFramePythonAPI' est absente du classloader de la SparkSession. "
            "Vérifier que la session Spark a été démarrée avec le jar GraphFrames (spark.jars et "
            "spark.driver.extraClassPath / extraClassPath exécuteur, configurés via extra_jars). "
            f"Cause technique : {type(exc).__name__}: {exc}. Aucun repli from-scratch/pandas n'est effectué."
        ) from exc

    return GraphFrame, AM


def pagerank_graphframes(
    spark: Any,
    edges_df: Any,
    num_nodes: int,
    alpha: float = 0.85,
    tol: float = 1e-6,
    max_iter: int = 100,
    jar_path: str | Path | None = None,
    python_dir: str | Path | None = None,
) -> PageRankResult:
    """Exécuter le PageRank global distribué par GraphFrames sur un DataFrame Spark d'arêtes.

    Paramètres
    ----------
    spark : SparkSession active (démarrée avec le jar GraphFrames dans son classpath).
    edges_df : DataFrame Spark contenant les colonnes ``src`` et ``dst`` (sens ``src -> dst``).
        Les arêtes hors bornes ``[0, num_nodes)`` sont écartées et les doublons ``(src, dst)``
        sont dédupliqués, exactement comme la matrice CSR binaire du from-scratch.
    num_nodes : nombre total de sommets ``0..num_nodes-1`` (tous créés, même isolés).
    alpha, tol, max_iter : facteur d'amortissement (0.85 par défaut), tolérance L1 et itérations max.

    Renvoie un :class:`PageRankResult` identique en structure à celui du from-scratch.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit appartenir à (0, 1)")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol doit être positif et max_iter >= 1")
    if int(num_nodes) < 1:
        raise ValueError("num_nodes doit être >= 1")
    num_nodes = int(num_nodes)
    if spark is None or edges_df is None or not hasattr(edges_df, "select"):
        raise ValueError("pagerank_graphframes exige une SparkSession et un DataFrame Spark d'arêtes (aucun repli local).")
    cols = set(edges_df.columns)
    if not {"src", "dst"}.issubset(cols):
        raise ValueError(f"edges_df doit contenir les colonnes 'src' et 'dst' (colonnes reçues : {sorted(cols)})")

    _jar_file, py_parent = resolve_graphframes_paths(jar_path=jar_path, python_dir=python_dir)
    GraphFrame, AM = load_graphframes_api(spark, py_parent)

    from pyspark.sql import functions as F

    n = num_nodes
    start_total = time.perf_counter()

    clean_edges = (
        edges_df.select(F.col("src").cast("long").alias("src"), F.col("dst").cast("long").alias("dst"))
        .filter(
            (F.col("src") >= 0) & (F.col("src") < n)
            & (F.col("dst") >= 0) & (F.col("dst") < n)
        )
        .dropDuplicates(["src", "dst"])
        .cache()
    )
    base_vertices = None
    current_cached = None
    next_cached = None
    history: list[float] = []
    converged = False
    final_err = float("inf")
    iteration = 0

    try:
        out_deg_df = (
            clean_edges.groupBy("src")
            .count()
            .withColumnRenamed("src", "id")
            .withColumnRenamed("count", "out_deg")
        )
        all_ids = spark.range(0, n).toDF("id")
        base_vertices = (
            all_ids.join(out_deg_df, on="id", how="left")
            .na.fill({"out_deg": 0})
            .select("id", F.col("out_deg").cast("double").alias("out_deg"))
            .cache()
        )
        edge_count = clean_edges.count()
        dangling_nodes = int(base_vertices.filter(F.col("out_deg") == 0).count())
        logger.info(
            "PageRank GraphFrames : N=%d sommets, arêtes uniques=%d (brutes lues via Spark), pendants=%d, alpha=%.2f",
            n, edge_count, dangling_nodes, alpha,
        )

        current_cached = AM.getCachedDataFrame(base_vertices.withColumn("rank", F.lit(1.0 / n)))
        current_cached.count()

        start_loop = time.perf_counter()
        for iteration in range(1, max_iter + 1):
            # Masse des nœuds pendants au pas courant (un seul scalaire collecté).
            dm_row = current_cached.agg(
                F.sum(F.when(F.col("out_deg") == 0, F.col("rank")).otherwise(F.lit(0.0))).alias("dm")
            ).first()
            dangling_mass = float(dm_row["dm"] or 0.0)

            gf = GraphFrame(current_cached, clean_edges)
            msg_expr = F.when(
                AM.src["out_deg"] > 0, AM.src["rank"] / AM.src["out_deg"]
            ).otherwise(F.lit(0.0))
            in_sum_df = gf.aggregateMessages(
                F.sum(AM.msg).alias("in_sum"), sendToDst=msg_expr
            )

            joined = (
                current_cached.select("id", "out_deg", "rank")
                .join(in_sum_df, on="id", how="left")
                .na.fill({"in_sum": 0.0})
            )
            r_raw = (
                F.lit(alpha) * (F.col("in_sum") + F.lit(dangling_mass / n))
                + F.lit((1.0 - alpha) / n)
            ).cast("double")
            scored = joined.withColumn("r_raw", r_raw)

            stats_row = scored.agg(
                F.sum("r_raw").alias("total"),
                F.sum(F.abs(F.col("r_raw") - F.col("rank"))).alias("err"),
            ).first()
            total = float(stats_row["total"])
            err = float(stats_row["err"] or 0.0)
            norm_div = total if total > 0.0 else 1.0

            next_df = scored.select(
                "id", "out_deg", (F.col("r_raw") / F.lit(norm_div)).cast("double").alias("rank")
            )
            # getCachedDataFrame passe par df.rdd.cache() + createDataFrame(rdd, schema) :
            # coupe la généalogie SQL Catalyst à chaque pas (évite StackOverflow sur 50+ itérations).
            next_cached = AM.getCachedDataFrame(next_df)
            next_cached.count()  # matérialiser le cache avant de libérer l'itération précédente

            if current_cached is not None:
                current_cached.unpersist()
            current_cached = next_cached
            next_cached = None

            history.append(err)
            final_err = err
            if iteration % 10 == 0 or err < tol or iteration == 1:
                logger.info(
                    "GraphFrames PageRank it=%d : L1=%.3e, masse_pendante=%.6f", iteration, err, dangling_mass,
                )
            if err < tol:
                converged = True
                break
        loop_elapsed = time.perf_counter() - start_loop

        rows = current_cached.select("id", "rank").orderBy("id").collect()
        if len(rows) != n:
            raise RuntimeError(
                f"Le résultat GraphFrames contient {len(rows)} sommets au lieu de {n} (incohérence de graphe)."
            )
        ranks = np.array([float(r["rank"]) for r in rows], dtype=np.float64)
        total_wall = time.perf_counter() - start_total
        logger.info(
            "PageRank GraphFrames terminé : itérations=%d, convergence=%s, L1=%.3e, temps_boucle=%.2fs, temps_total_avec_chargement=%.2fs",
            iteration, converged, final_err, loop_elapsed, total_wall,
        )
        result = PageRankResult(
            ranks=ranks,
            iterations=iteration,
            converged=converged,
            l1_errors=history,
            elapsed_sec=loop_elapsed,
            dangling_nodes=dangling_nodes,
            alpha=alpha,
            final_l1_error=final_err,
        )
        # Métadonnées non intrusives attachées pour le rapport (attribut dynamique documenté).
        result.graphframes_total_wall_sec = total_wall  # type: ignore[attr-defined]
        result.graphframes_num_edges = int(edge_count)  # type: ignore[attr-defined]
        return result
    finally:
        for df in (next_cached, current_cached, base_vertices, clean_edges):
            if df is not None:
                try:
                    df.unpersist()
                except Exception as unp_exc:  # noqa: BLE001 - nettoyage après échec ou fin
                    logger.warning("Impossible de libérer un cache Spark (%s) : %s", type(df), unp_exc)


def _build_binary_csr(edges_pdf: Any, num_nodes: int) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    """Construire la même matrice d'adjacence CSR binaire que ``build_citation_graph`` (en mémoire)."""
    src_all = edges_pdf["src"].to_numpy(dtype=np.int64)
    dst_all = edges_pdf["dst"].to_numpy(dtype=np.int64)
    valid = (src_all >= 0) & (src_all < num_nodes) & (dst_all >= 0) & (dst_all < num_nodes)
    src, dst = src_all[valid], dst_all[valid]
    adj = sparse.csr_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)),
        shape=(num_nodes, num_nodes),
        dtype=np.float64,
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    return adj, src, dst, int((~valid).sum())


def compare_rank_vectors(
    gf_ranks: np.ndarray,
    scratch_ranks: np.ndarray,
    gf_res: PageRankResult,
    scratch_res: PageRankResult,
    top_ks: tuple[int, ...] = (10, 100),
) -> dict[str, Any]:
    """Calculer les métriques de comparaison entre deux vecteurs de PageRank de même taille."""
    if gf_ranks.shape != scratch_ranks.shape:
        raise ValueError(
            f"Dimensions de rangs incompatibles : GraphFrames {gf_ranks.shape} vs scratch {scratch_ranks.shape}"
        )
    diff = np.abs(gf_ranks - scratch_ranks)
    spearman = float(spearmanr(gf_ranks, scratch_ranks).statistic)
    order_gf = np.argsort(-gf_ranks, kind="stable")
    order_sc = np.argsort(-scratch_ranks, kind="stable")
    overlaps = {
        f"top{k}_overlap": int(len(set(order_gf[:k].tolist()) & set(order_sc[:k].tolist())))
        for k in top_ks
    }
    return {
        "l1_difference": float(diff.sum()),
        "l2_difference": float(np.linalg.norm(diff)),
        "max_absolute_difference": float(diff.max()),
        "spearman_correlation": spearman,
        **overlaps,
        "graphframes_sum": float(gf_ranks.sum()),
        "scratch_sum": float(scratch_ranks.sum()),
        "graphframes_min": float(gf_ranks.min()),
        "graphframes_max": float(gf_ranks.max()),
        "scratch_min": float(scratch_ranks.min()),
        "scratch_max": float(scratch_ranks.max()),
        "graphframes_iterations": int(gf_res.iterations),
        "scratch_iterations": int(scratch_res.iterations),
        "graphframes_converged": bool(gf_res.converged),
        "scratch_converged": bool(scratch_res.converged),
        "graphframes_final_l1_error": float(gf_res.final_l1_error),
        "scratch_final_l1_error": float(scratch_res.final_l1_error),
        "graphframes_loop_sec": float(gf_res.elapsed_sec),
        "scratch_loop_sec": float(scratch_res.elapsed_sec),
        "graphframes_total_wall_sec": float(getattr(gf_res, "graphframes_total_wall_sec", gf_res.elapsed_sec)),
        "graphframes_dangling_nodes": int(gf_res.dangling_nodes),
        "scratch_dangling_nodes": int(scratch_res.dangling_nodes),
        "alpha": float(gf_res.alpha),
    }


def run_graphframes_comparison(
    cfg: Config | None = None,
    with_networkx: bool = True,
    spark: Any | None = None,
    jar_path: str | Path | None = None,
    python_dir: str | Path | None = None,
    alpha: float | None = None,
    tol: float | None = None,
    max_iter: int | None = None,
) -> dict[str, Any]:
    """Pipeline complet de comparaison PageRank GraphFrames vs from-scratch sur ``edges.parquet``.

    - Lit les arêtes depuis ``cfg.path('parquet_dir') / 'edges.parquet'`` via Spark (et pandas pour
      le from-scratch de référence, conservé intact).
    - Écrit UNIQUEMENT dans ``cfg.path('processed_dir')`` :
      ``graphframes_pagerank.npy``, ``graphframes_pagerank_report.json`` et
      ``graphframes_vs_scratch_pagerank.json`` (ne modifie pas ``global_pagerank.npy``).
    - Exige ``preprocessing.spark.enabled: true`` et protège les dossiers du dépôt via
      ``ensure_safe_output_dir`` avant toute écriture.
    """
    cfg = cfg or load_config()
    if not bool(cfg.get("preprocessing.spark.enabled", False)):
        raise ValueError(
            "L'étape PageRank GraphFrames exige 'preprocessing.spark.enabled: true' "
            "dans la configuration active (SEARCH_CONFIG isolé requis). Aucun repli local/pandas n'est effectué."
        )

    from src.preprocessing.spark_pipeline import ensure_safe_output_dir

    for key in ("processed_dir", "logs_dir"):
        ensure_safe_output_dir(
            cfg.path(key), input_path=None, cfg=cfg, project_root=cfg.project_root
        )

    edges_path = cfg.path("parquet_dir") / "edges.parquet"
    if not edges_path.exists():
        raise FileNotFoundError(f"Fichier d'arêtes introuvable : {edges_path}")

    alpha_val = float(alpha if alpha is not None else cfg.get("graph.alpha", 0.85))
    tol_val = float(tol if tol is not None else cfg.get("graph.tol", 1e-6))
    max_iter_val = int(max_iter if max_iter is not None else cfg.get("graph.max_iter", 100))
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha doit appartenir à (0, 1)")

    jar_file, py_parent = resolve_graphframes_paths(cfg, jar_path=jar_path, python_dir=python_dir)
    jar_sha256 = sha256(jar_file)

    features_path = cfg.path("processed_dir") / "node_features.npy"
    num_nodes = (
        int(np.load(features_path, mmap_mode="r").shape[0])
        if features_path.exists()
        else int(cfg.get("dataset.expected_nodes", 169343))
    )

    owns_session = False
    spark_session = spark
    if spark_session is None:
        spark_cfg = dict(cfg.get("preprocessing.spark", {}) or {})
        extra_jars = [str(j) for j in (spark_cfg.get("extra_jars") or [])]
        jar_str = str(jar_file.resolve())
        if jar_str not in extra_jars:
            extra_jars.append(jar_str)
        spark_cfg["extra_jars"] = extra_jars
        spark_session, owns_session = get_spark_session(
            spark_cfg=spark_cfg,
            project_root=cfg.project_root,
            app_name="OGBN-Arxiv GraphFrames PageRank",
        )

    try:
        spark_version = str(spark_session.version)
        edges_spark = spark_session.read.parquet(str(edges_path.resolve())).select("src", "dst")

        gf_res = pagerank_graphframes(
            spark_session,
            edges_spark,
            num_nodes=num_nodes,
            alpha=alpha_val,
            tol=tol_val,
            max_iter=max_iter_val,
            jar_path=jar_file,
            python_dir=py_parent,
        )

        # From-scratch conservé et exécuté indépendamment sur la même adjacence binaire.
        edges_pdf = read_parquet(edges_path, columns=["src", "dst"])
        adj, src_valid, dst_valid, invalid_removed = _build_binary_csr(edges_pdf, num_nodes)
        scratch_res = pagerank_power_iteration(
            adj, alpha=alpha_val, tol=tol_val, max_iter=max_iter_val
        )

        comparison = compare_rank_vectors(gf_res.ranks, scratch_res.ranks, gf_res, scratch_res)
        comparison.update(
            {
                "num_nodes": int(num_nodes),
                "num_edges_csr_nnz": int(adj.nnz),
                "invalid_references_removed": int(invalid_removed),
                "tol": float(tol_val),
                "max_iter": int(max_iter_val),
                "dead_end_handling": (
                    "Masse des nœuds sans arête sortante sommée à chaque pas puis redistribuée "
                    "uniformément via le vecteur de téléportation v = 1/N (identique au from-scratch) ; "
                    "pas de collecte du vecteur de rangs à chaque itération."
                ),
                "edge_convention": "arête (src, dst) : src cite dst ; le rang circule de src vers dst",
                "graphframes_jar": str(jar_file.resolve()),
                "graphframes_jar_sha256": jar_sha256,
                "graphframes_python_dir": str(py_parent.resolve()),
                "spark_version": spark_version,
                "pagerank_scratch_kept": "src.graph.pagerank_scratch.pagerank_power_iteration",
            }
        )

        saved_global_path = cfg.path("processed_dir") / "global_pagerank.npy"
        if saved_global_path.exists():
            saved_pr = np.load(saved_global_path, mmap_mode="r")
            if saved_pr.shape == gf_res.ranks.shape:
                comparison["l1_diff_vs_existing_global_pagerank_npy"] = float(
                    np.abs(gf_res.ranks - np.asarray(saved_pr)).sum()
                )

        if with_networkx:
            lib_res = pagerank_networkx(
                src_valid, dst_valid, num_nodes, alpha=alpha_val, tol=tol_val, max_iter=max_iter_val
            )
            nx_diff_gf = np.abs(gf_res.ranks - lib_res.ranks)
            comparison["networkx_crosscheck"] = {
                "method": lib_res.method,
                "graphframes_vs_networkx_l1": float(nx_diff_gf.sum()),
                "graphframes_vs_networkx_max_abs": float(nx_diff_gf.max()),
                "graphframes_vs_networkx_spearman": float(spearmanr(gf_res.ranks, lib_res.ranks).statistic),
                "networkx_time_sec": float(lib_res.elapsed_sec),
            }

        report = {
            "engine": "graphframes.aggregateMessages (boucle de puissance distribuée)",
            "graphframes_maven_artifact": f"io.graphframes:graphframes-spark3_2.12:{GRAPHFRAMES_VERSION}",
            "graphframes_python_tag": GRAPHFRAMES_PYTHON_TAG,
            "graphframes_jar": str(jar_file.resolve()),
            "graphframes_jar_sha256": jar_sha256,
            "spark_version": spark_version,
            "num_nodes": int(num_nodes),
            "num_edges_unique": int(getattr(gf_res, "graphframes_num_edges", adj.nnz)),
            "alpha": alpha_val,
            "tol": tol_val,
            "max_iter": max_iter_val,
            "iterations": int(gf_res.iterations),
            "converged": bool(gf_res.converged),
            "final_l1_error": float(gf_res.final_l1_error),
            "elapsed_loop_sec": float(gf_res.elapsed_sec),
            "elapsed_total_wall_sec": float(getattr(gf_res, "graphframes_total_wall_sec", gf_res.elapsed_sec)),
            "dangling_nodes": int(gf_res.dangling_nodes),
            "sum": float(gf_res.ranks.sum()),
            "min": float(gf_res.ranks.min()),
            "max": float(gf_res.ranks.max()),
            "pagerank_npy_output": str((cfg.path("processed_dir") / "graphframes_pagerank.npy").resolve()),
            "comparison_output": str((cfg.path("processed_dir") / "graphframes_vs_scratch_pagerank.json").resolve()),
        }

        np.save(cfg.path("processed_dir") / "graphframes_pagerank.npy", gf_res.ranks)
        write_json(report, cfg.path("processed_dir") / "graphframes_pagerank_report.json")
        write_json(comparison, cfg.path("processed_dir") / "graphframes_vs_scratch_pagerank.json")

        logger.info(
            "Comparaison GraphFrames vs scratch : L1=%.3e, max_abs=%.3e, Spearman=%.8f, top10=%s",
            comparison["l1_difference"], comparison["max_absolute_difference"],
            comparison["spearman_correlation"], comparison["top10_overlap"],
        )
        return {"report": report, "comparison": comparison}
    finally:
        if owns_session and spark_session is not None:
            spark_session.stop()
