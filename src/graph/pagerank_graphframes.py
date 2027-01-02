"""PageRank global distribué avec l'algorithme natif ``GraphFrame.pageRank`` de GraphFrames (GraphX).

Principe et honnêteté méthodologique
------------------------------------
Ce module utilise exclusivement l'implémentation intégrée
:meth:`graphframes.classic.graphframe.GraphFrame.pageRank` (qui appelle côté JVM
``org.graphframes.GraphFrame.pageRank()`` puis ``org.graphframes.lib.PageRank``,
lequel délègue à ``org.apache.spark.graphx.lib.PageRank`` — vérifié dans les sources
officielles tag v0.9.0 et Spark 3.5.3), et non une boucle Python de
``aggregateMessages``. Le PageRank from-scratch
(:func:`src.graph.pagerank_scratch.pagerank_power_iteration`, non modifié) reste la
référence de comparaison à ``alpha = 0.85``.

1. Paramètres et convention ``alpha`` : GraphX appelle ``resetProbability`` la
   probabilité de téléportation (saut aléatoire). Pour retrouver le facteur
   d'amortissement du projet ``alpha = 0.85``, on passe donc
   ``resetProbability = 1 - alpha = 0.15`` (GraphX note ``alpha`` dans sa
   documentation ce que le projet appelle ``resetProbability``).
2. Deux modes mutuellement exclusifs de ``GraphFrame.pageRank`` (l'API officielle
   lève un ``assert`` si les deux sont fournis ; nous ne passons jamais les deux) :
   - ``mode="max_iter"`` (défaut) : passe ``maxIter=max_iter`` uniquement.
     Itération de puissance synchrone exécutée exactement ``max_iter`` fois
     (bornée par ``graph.max_iter``), initialisée à ``PR_0 = 1.0`` pour tout sommet,
     avec mise à jour ``PR_{k+1} = resetProb + (1 - resetProb) * (Q^T PR_k)``.
     GraphX ne renvoie ni indicateur de convergence ni historique L1 : on rapporte
     donc ``converged_reported_by_graphx = None`` et on calcule honnêtement, après
     coup, le résidu L1 exact de l'équation de Google ``||T(r) - r||_1``.
   - ``mode="tol"`` : passe ``tol=tol`` uniquement. Pregel par résidu par sommet
     (un sommet n'émet que si son incrément ``delta > tol``) et
     ``maxIterations = Int.MaxValue`` en interne dans Spark 3.5.3 : le nombre de
     super-pas n'est ni borné par ``max_iter`` ni exposé dans le résultat. Le
     ``tol`` GraphX n'est donc PAS la tolérance L1 globale du from-scratch.
3. Gestion des nœuds pendants (*dead ends*) et *spider traps* :
   - Pendant les itérations, un sommet sans arête sortante n'a aucune arête sortante
     dans ``Q`` et n'émet donc aucun message de rang : sa masse n'est PAS
     redistribuée aux autres sommets à chaque pas comme dans
     ``r(t+1) = alpha * (Q^T r + s(t) * v) + (1 - alpha) * v``. Les pièges araignées
     (composantes fermées sans sortie) reçoivent en revanche la téléportation
     constante ``resetProb`` à chaque pas (mode ``max_iter``), ce qui les empêche
     d'absorber toute la masse à la convergence.
   - À la toute fin, GraphX exécute ``normalizeRankSum`` (SPARK-18847) qui met la
     somme des rangs bruts à ``N`` (et non à 1). On normalise ensuite explicitement
     ``r = pagerank / sum(pagerank)`` pour obtenir une somme égale à 1.
   - Au point fixe exact, les deux distributions normalisées sont mathématiquement
     identiques (l'équation GraphX ``g = resetProb * 1 + alpha * Q^T g`` a une unique
     solution colinéaire à celle de Google ``r* = alpha * Q^T r* + s* * v`` car
     ``v = 1/N`` et ``s*`` est un scalaire). Tout écart observé après
     normalisation provient donc d'une convergence non exacte (nombre fini
     d'itérations, critère d'arrêt Pregel local par résidu vs L1 global, initiale
     différente et non-conservation transitoire de la masse des pendants).

Aucun téléchargement automatique, aucune installation et aucun repli silencieux vers
le from-scratch, NetworkX ou pandas : toute indisponibilité du jar ou des bindings
lève :class:`GraphFramesUnavailableError`, et toute incohérence de sortie lève une
erreur explicite en français.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import math
import os
import sys
import tempfile
import time
import types
from dataclasses import dataclass, field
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
# Empreinte SHA-1 officielle Maven Central de graphframes-spark3_2.12-0.9.0-spark3.5.jar
# (vérifiée contre https://repo1.maven.org/maven2/io/graphframes/graphframes-spark3_2.12/0.9.0-spark3.5/).
GRAPHFRAMES_JAR_SHA1_OFFICIAL = "5b218c7135aa54607c19809828c5cfeaa7f31077"

VALID_MODES = ("max_iter", "tol")


class GraphFramesUnavailableError(RuntimeError):
    """GraphFrames (jar JVM ou bindings Python) est indisponible : erreur explicite sans repli."""


@dataclass
class GraphFramesPageRankResult:
    """Résultat honnête de ``GraphFrame.pageRank`` (aucune convergence fictive).

    Contrairement à :class:`PageRankResult` du from-scratch, GraphX n'expose ni
    historique d'erreur L1 par itération ni booléen de convergence. Les champs
    ``converged_reported_by_graphx`` (toujours ``None``) et ``residual_l1_google``
    (résidu ``||T(r) - r||_1`` calculé par nos soins après normalisation à somme 1)
    distinguent explicitement ce qui vient de GraphX de ce qui est mesuré par nos soins.
    """

    ranks: np.ndarray
    raw_ranks_sum: float
    num_nodes: int
    num_edges_unique: int
    dangling_nodes: int
    alpha: float
    reset_probability: float
    mode: str
    max_iter_requested: int
    tol_requested: float
    iterations_executed: int | None
    converged_reported_by_graphx: bool | None
    residual_l1_google: float
    converged_residual_lt_tol: bool
    dangling_mass_normalized: float
    elapsed_pagerank_call_sec: float
    elapsed_collect_and_stats_sec: float
    elapsed_total_sec: float
    rdds_unpersistes_nettoyage: int = 0
    l1_errors: list[float] = field(default_factory=list)  # jamais fourni par GraphX : liste vide assumée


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
    4. convention ``<temp>/graphframes_runtime/jars/<jar>`` et ``<temp>/graphframes_runtime/python``
       (ou racine ``SEARCH_GRAPHFRAMES_HOME``).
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


def _persisted_rdd_ids(spark: Any) -> set[int]:
    """Ensemble des identifiants des RDD actuellement persistés dans la SparkContext (via JavaMap Py4J)."""
    smap = spark.sparkContext._jsc.getPersistentRDDs()
    return {int(k) for k in smap.keys()}


def _unpersist_rdds_created_after(spark: Any, before_ids: set[int]) -> int:
    """Dépersister uniquement les RDD persistés créés depuis ``before_ids``.

    Nécessaire car ``GraphFrame.pageRank`` (GraphX ``runWithOptions`` ou Pregel) met
    en cache des RDD intermédiaires — et en mode ``tol`` le ``pagerankGraph.cache()``
    initial de Spark 3.5.3 n'est même pas rattaché au ``GraphFrame`` retourné.
    Ne touche jamais aux RDD déjà persistés avant l'appel (nos propres caches compris).
    Aucune exception n'est masquée silencieusement : tout échec de libération est journalisé.
    """
    removed = 0
    smap = spark.sparkContext._jsc.getPersistentRDDs()
    for rid in sorted(_persisted_rdd_ids(spark) - before_ids):
        try:
            rdd = smap.get(rid)
            if rdd is not None:
                rdd.unpersist(False)
                removed += 1
        except Exception as exc:  # noqa: BLE001 - journaliser sans masquer l'exception principale
            logger.warning("Impossible de dépersister le RDD interne GraphX id=%s : %s", rid, exc)
    return removed


def _safe_unpersist(obj: Any, label: str) -> None:
    """Appeler ``unpersist`` sur un DataFrame / GraphFrame en journalisant tout échec (jamais silencieux)."""
    if obj is None:
        return
    try:
        unpersist = getattr(obj, "unpersist", None)
        if callable(unpersist):
            try:
                unpersist(True)
            except TypeError:
                unpersist()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Échec de unpersist sur %s : %s: %s", label, type(exc).__name__, exc)


def _align_and_normalize_raw_ranks(rows: list[Any], num_nodes: int) -> tuple[np.ndarray, float]:
    """Aligner les lignes ``(id, pagerank)`` sur ``0..num_nodes-1`` et normaliser à somme 1.

    Vérifie strictement l'unicité et la couverture complète des ``num_nodes`` sommets,
    l'absence de valeur non finie ou négative et la positivité de la somme brute.
    Lève :class:`RuntimeError` en français sinon (aucun repli).
    """
    n = int(num_nodes)
    raw = np.full(n, np.nan, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    for row in rows:
        vid = int(row["id"])
        if vid < 0 or vid >= n:
            raise RuntimeError(
                f"Identifiant de sommet hors bornes renvoyé par GraphFrames : id={vid} hors [0, {n}). "
                "Aucun repli effectué."
            )
        if seen[vid]:
            raise RuntimeError(
                f"Identifiant de sommet dupliqué dans le résultat GraphFrames : id={vid}. "
                "Le résultat doit contenir exactement une ligne par sommet."
            )
        val = float(row["pagerank"])
        if not math.isfinite(val):
            raise RuntimeError(
                f"Valeur de PageRank non finie (NaN ou Inf) pour le sommet {vid} dans la sortie GraphFrames."
            )
        if val < 0.0:
            raise RuntimeError(f"Valeur de PageRank négative ({val}) pour le sommet {vid} dans GraphFrames.")
        raw[vid] = val
        seen[vid] = True

    n_seen = int(seen.sum())
    if n_seen != n:
        missing = np.flatnonzero(~seen)[:10].tolist()
        raise RuntimeError(
            f"Le résultat GraphFrames contient {n_seen} sommets distincts au lieu de {n} "
            f"(exemples d'identifiants manquants : {missing}). Les sommets isolés doivent être conservés."
        )
    raw_sum = float(raw.sum(dtype=np.float64))
    if not math.isfinite(raw_sum) or raw_sum <= 0.0:
        raise RuntimeError(
            f"Somme brute des PageRank GraphFrames invalide ({raw_sum}) : normalisation impossible."
        )
    ranks = raw / raw_sum
    # Seconde division par la somme flottante pour que la somme finale soit 1 à l'epsilon machine près.
    ranks = ranks / float(ranks.sum(dtype=np.float64))
    return ranks, raw_sum


def _compute_google_residual_spark(
    spark: Any,
    all_vertices: Any,
    clean_edges: Any,
    out_deg_df: Any,
    ranks: np.ndarray,
    alpha: float,
    dangling_mass_normalized: float,
) -> float:
    """Calculer de façon distribuée le résidu L1 réel ``||T(r) - r||_1`` de la matrice de Google.

    ``T`` est exactement l'opérateur du from-scratch :
    ``T(r)_dst = alpha * (sum_{src->dst} r_src / out_deg(src) + s_dang / N) + (1 - alpha) / N``.
    Contrairement à GraphX qui ne fournit pas d'erreur L1, ce scalaire mesure à quel point
    le vecteur normalisé retourné satisfait réellement l'équation de PageRank du projet.
    """
    from pyspark.sql import functions as F

    n = int(ranks.shape[0])
    pairs = [(int(i), float(ranks[i])) for i in range(n)]
    r_df = spark.createDataFrame(pairs, ["id", "r"]).cache()
    try:
        r_df.count()
        src_weights = (
            r_df.join(out_deg_df, r_df["id"] == out_deg_df["src"], how="inner")
            .select(F.col("id").alias("src"), (F.col("r") / F.col("out_deg")).alias("w"))
        )
        in_sum = (
            clean_edges.join(src_weights, on="src")
            .groupBy("dst")
            .agg(F.sum("w").alias("in_sum"))
            .select(F.col("dst").alias("id"), F.col("in_sum"))
        )
        check = (
            all_vertices.join(r_df.select("id", "r"), on="id", how="left")
            .join(in_sum, on="id", how="left")
            .na.fill({"in_sum": 0.0})
        )
        r_next = (
            F.lit(alpha) * (F.col("in_sum") + F.lit(dangling_mass_normalized / n))
            + F.lit((1.0 - alpha) / n)
        )
        err_row = check.agg(F.sum(F.abs(r_next - F.col("r"))).alias("l1")).first()
        val = float(err_row["l1"]) if err_row is not None and err_row["l1"] is not None else float("nan")
        return val
    finally:
        _safe_unpersist(r_df, "r_df (résidu L1)")


def pagerank_graphframes(
    spark: Any,
    edges_df: Any,
    num_nodes: int,
    alpha: float = 0.85,
    tol: float = 1e-6,
    max_iter: int = 100,
    mode: str = "max_iter",
    jar_path: str | Path | None = None,
    python_dir: str | Path | None = None,
) -> GraphFramesPageRankResult:
    """Exécuter le PageRank natif ``GraphFrame.pageRank`` sur un DataFrame Spark d'arêtes.

    Paramètres
    ----------
    spark : SparkSession active (démarrée avec le jar GraphFrames dans son classpath).
    edges_df : DataFrame Spark contenant les colonnes ``src`` et ``dst`` (sens ``src -> dst`` :
        ``src`` cite ``dst`` et le rang circule de ``src`` vers ``dst``, comme ``adj[src, dst] = 1``
        du from-scratch). Les arêtes hors bornes ``[0, num_nodes)`` sont écartées et les
        doublons ``(src, dst)`` dédupliqués, exactement comme la matrice CSR binaire du
        from-scratch (arêtes non pondérées).
    num_nodes : nombre total de sommets ``0..num_nodes-1`` (tous présents dans ``vertices``,
        y compris isolés et pendants).
    alpha : facteur d'amortissement du projet dans ``(0, 1)`` (0.85 par défaut) ; on passe
        ``resetProbability = 1.0 - alpha`` à GraphX.
    tol : tolérance du projet (utilisée telle quelle par GraphX uniquement si ``mode="tol"``,
        et utilisée ici pour évaluer ``converged_residual_lt_tol`` sur notre résidu L1 réel).
    max_iter : nombre d'itérations passé à ``maxIter`` si ``mode="max_iter"``.
    mode : ``"max_iter"`` (défaut, borné par ``max_iter``) ou ``"tol"`` (Pregel résiduel
        non borné par ``max_iter`` côté GraphX). Jamais les deux à la fois.

    Renvoie un :class:`GraphFramesPageRankResult` dont ``ranks`` est normalisé à somme 1
    et aligné sur ``0..num_nodes-1``.
    """
    if not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha doit appartenir à (0, 1), valeur reçue : {alpha!r}")
    if not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol doit être strictement positif et fini, valeur reçue : {tol!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter doit être un entier >= 1, valeur reçue : {max_iter!r}")
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, (int, np.integer)) or int(num_nodes) < 1:
        raise ValueError(f"num_nodes doit être un entier >= 1, valeur reçue : {num_nodes!r}")
    if mode not in VALID_MODES:
        raise ValueError(f"mode doit appartenir à {VALID_MODES}, valeur reçue : {mode!r}")
    if spark is None or edges_df is None or not hasattr(edges_df, "select") or not hasattr(edges_df, "columns"):
        raise ValueError(
            "pagerank_graphframes exige une SparkSession et un DataFrame Spark d'arêtes "
            "(aucune conversion ni repli local/pandas)."
        )
    cols = set(edges_df.columns)
    if not {"src", "dst"}.issubset(cols):
        raise ValueError(f"edges_df doit contenir les colonnes 'src' et 'dst' (colonnes reçues : {sorted(cols)})")

    alpha = float(alpha)
    tol = float(tol)
    max_iter = int(max_iter)
    n = int(num_nodes)
    reset_prob = 1.0 - alpha

    _jar_file, py_parent = resolve_graphframes_paths(jar_path=jar_path, python_dir=python_dir)
    GraphFrame, _AM = load_graphframes_api(spark, py_parent)

    from pyspark.sql import functions as F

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
    all_vertices = spark.range(0, n).toDF("id").cache()
    out_deg_df = (
        clean_edges.groupBy("src")
        .count()
        .withColumn("out_deg", F.col("count").cast("double"))
        .select("src", "out_deg")
        .cache()
    )

    gf_in = None
    gf_out = None
    before_rdds: set[int] = set()
    rdds_cleaned = 0
    try:
        edge_count = int(clean_edges.count())
        non_dangling = int(out_deg_df.count())
        all_vertices.count()  # matérialise le cache des N sommets
        dangling_nodes = n - non_dangling
        before_rdds = _persisted_rdd_ids(spark)

        logger.info(
            "PageRank GraphFrames natif (GraphFrame.pageRank) : mode=%s, N=%d sommets, arêtes uniques=%d, "
            "pendants=%d (%.2f%%), alpha=%.4f, resetProbability=%.4f",
            mode, n, edge_count, dangling_nodes, 100.0 * dangling_nodes / n, alpha, reset_prob,
        )

        # Un seul GraphFrame d'entrée : tous les sommets 0..N-1, arêtes propres (src, dst).
        gf_in = GraphFrame(all_vertices, clean_edges.select("src", "dst"))

        t_call0 = time.perf_counter()
        if mode == "max_iter":
            # Uniquement maxIter (jamais tol simultanément, ce qui déclencherait l'assert officiel).
            gf_out = gf_in.pageRank(resetProbability=reset_prob, maxIter=max_iter)
        else:
            # Uniquement tol (GraphX Pregel par résidu, maxIterations interne non borné par max_iter).
            gf_out = gf_in.pageRank(resetProbability=reset_prob, tol=tol)
        elapsed_pagerank_call_sec = time.perf_counter() - t_call0

        t_collect0 = time.perf_counter()
        vdf = gf_out.vertices
        if not {"id", "pagerank"}.issubset(set(vdf.columns)):
            raise RuntimeError(
                f"La colonne 'pagerank' (ou 'id') est absente du GraphFrame retourné par pageRank() : "
                f"colonnes présentes = {vdf.columns}"
            )

        # Lire les rangs GraphX une SEULE fois : normalizeRankSum (GraphX) retourne un
        # mapVertices non cache dont les parents intermediaires ont ete depersistes a chaque
        # iteration. Deux actions distinctes sur vdf (ex. jointure + collect) risqueraient de
        # rejouer toute la chaine GraphX de maxIter iterations. Les ids non pendants proviennent
        # de notre cache out_deg_df deja materialise, sans re-evaluer le GraphFrame retourne.
        non_dangling_ids = {int(r["src"]) for r in out_deg_df.select("src").collect()}
        rows = vdf.select("id", "pagerank").collect()
        sum_dang_raw = float(
            sum(float(r["pagerank"]) for r in rows if int(r["id"]) not in non_dangling_ids)
        )
        ranks, raw_sum = _align_and_normalize_raw_ranks(rows, n)
        dangling_mass_normalized = sum_dang_raw / raw_sum

        residual_l1 = _compute_google_residual_spark(
            spark, all_vertices, clean_edges.select("src", "dst"), out_deg_df,
            ranks, alpha, dangling_mass_normalized,
        )
        elapsed_collect_and_stats_sec = time.perf_counter() - t_collect0
    finally:
        _safe_unpersist(gf_out, "gf_out (GraphFrame retourné par pageRank)")
        _safe_unpersist(gf_in, "gf_in (GraphFrame d'entrée, cachedTopologyGraphX)")
        rdds_cleaned = _unpersist_rdds_created_after(spark, before_rdds)
        _safe_unpersist(out_deg_df, "out_deg_df")
        _safe_unpersist(all_vertices, "all_vertices")
        _safe_unpersist(clean_edges, "clean_edges")
        try:
            spark.sparkContext._jvm.java.lang.System.gc()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Appel JVM System.gc() non disponible : %s", exc)

    elapsed_total_sec = time.perf_counter() - start_total
    iterations_executed = int(max_iter) if mode == "max_iter" else None
    converged_res_lt_tol = bool(math.isfinite(residual_l1) and residual_l1 < tol)
    logger.info(
        "GraphFrame.pageRank terminé : somme brute=%.6f (N=%d), somme normalisée=%.15f, "
        "résidu L1 Google post-run=%.3e (< tol=%.1e : %s), temps appel pageRank()=%.2fs, "
        "temps collect+stats=%.2fs, RDD GraphX dépersister=%d",
        raw_sum, n, float(ranks.sum()), residual_l1, tol, converged_res_lt_tol,
        elapsed_pagerank_call_sec, elapsed_collect_and_stats_sec, rdds_cleaned,
    )
    return GraphFramesPageRankResult(
        ranks=ranks,
        raw_ranks_sum=float(raw_sum),
        num_nodes=n,
        num_edges_unique=edge_count,
        dangling_nodes=int(dangling_nodes),
        alpha=alpha,
        reset_probability=float(reset_prob),
        mode=mode,
        max_iter_requested=int(max_iter),
        tol_requested=float(tol),
        iterations_executed=iterations_executed,
        converged_reported_by_graphx=None,
        residual_l1_google=float(residual_l1),
        converged_residual_lt_tol=converged_res_lt_tol,
        dangling_mass_normalized=float(dangling_mass_normalized),
        elapsed_pagerank_call_sec=float(elapsed_pagerank_call_sec),
        elapsed_collect_and_stats_sec=float(elapsed_collect_and_stats_sec),
        elapsed_total_sec=float(elapsed_total_sec),
        rdds_unpersistes_nettoyage=int(rdds_cleaned),
    )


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


def _basic_vector_comparison(a: np.ndarray, b: np.ndarray, top_ks: tuple[int, ...] = (10, 100)) -> dict[str, Any]:
    """Métriques vectorielles simples entre deux vecteurs de rangs (sans NaN JSON)."""
    diff = np.abs(a - b)
    sp = float(spearmanr(a, b).statistic)
    order_a = np.argsort(-a, kind="stable")
    order_b = np.argsort(-b, kind="stable")
    overlaps = {
        f"top{k}_overlap": int(len(set(order_a[:k].tolist()) & set(order_b[:k].tolist())))
        for k in top_ks
    }
    return {
        "l1_difference": float(diff.sum()),
        "l2_difference": float(np.linalg.norm(diff)),
        "max_absolute_difference": float(diff.max()),
        "spearman_correlation": sp if math.isfinite(sp) else None,
        **overlaps,
    }


def compare_rank_vectors(
    gf_ranks: np.ndarray,
    scratch_ranks: np.ndarray,
    gf_res: GraphFramesPageRankResult | None = None,
    scratch_res: PageRankResult | None = None,
    top_ks: tuple[int, ...] = (10, 100),
) -> dict[str, Any]:
    """Calculer les métriques de comparaison entre PageRank GraphFrames normalisé et from-scratch."""
    gf_ranks = np.asarray(gf_ranks, dtype=np.float64)
    scratch_ranks = np.asarray(scratch_ranks, dtype=np.float64)
    if gf_ranks.shape != scratch_ranks.shape or gf_ranks.ndim != 1:
        raise ValueError(
            f"Dimensions de rangs incompatibles : GraphFrames {gf_ranks.shape} vs scratch {scratch_ranks.shape}"
        )
    out = _basic_vector_comparison(gf_ranks, scratch_ranks, top_ks=top_ks)
    out.update(
        {
            "graphframes_sum": float(gf_ranks.sum()),
            "scratch_sum": float(scratch_ranks.sum()),
            "graphframes_min": float(gf_ranks.min()),
            "graphframes_max": float(gf_ranks.max()),
            "scratch_min": float(scratch_ranks.min()),
            "scratch_max": float(scratch_ranks.max()),
        }
    )
    if gf_res is not None:
        out.update(
            {
                "graphframes_mode": gf_res.mode,
                "graphframes_reset_probability": float(gf_res.reset_probability),
                "graphframes_max_iter_requested": int(gf_res.max_iter_requested),
                "graphframes_iterations_executed": gf_res.iterations_executed,
                "graphframes_converged_reported_by_graphx": None,
                "graphframes_converged_report_note": (
                    "GraphX pageRank() ne renvoie ni booléen de convergence ni historique L1. "
                    "En mode max_iter, exactement maxIter pas sont exécutés sans critère d'arrêt ; "
                    "en mode tol, Pregel s'arrête quand aucun sommet n'a un incrément local > tol "
                    "(critère par sommet sur des rangs non normalisés, distinct du L1 global)."
                ),
                "graphframes_residual_l1_google_post_run": float(gf_res.residual_l1_google),
                "graphframes_residual_lt_tol": bool(gf_res.converged_residual_lt_tol),
                "graphframes_raw_sum_before_normalization": float(gf_res.raw_ranks_sum),
                "graphframes_call_sec": float(gf_res.elapsed_pagerank_call_sec),
                "graphframes_collect_and_stats_sec": float(gf_res.elapsed_collect_and_stats_sec),
                "graphframes_total_sec": float(gf_res.elapsed_total_sec),
            }
        )
    if scratch_res is not None:
        out.update(
            {
                "scratch_iterations": int(scratch_res.iterations),
                "scratch_converged": bool(scratch_res.converged),
                "scratch_final_l1_error": float(scratch_res.final_l1_error),
                "scratch_elapsed_sec": float(scratch_res.elapsed_sec),
            }
        )
    if gf_res is not None:
        out["alpha"] = float(gf_res.alpha)
    elif scratch_res is not None:
        out["alpha"] = float(scratch_res.alpha)
    return out


def run_graphframes_comparison(
    cfg: Config | None = None,
    with_networkx: bool = True,
    spark: Any | None = None,
    jar_path: str | Path | None = None,
    python_dir: str | Path | None = None,
    alpha: float | None = None,
    tol: float | None = None,
    max_iter: int | None = None,
    mode: str | None = None,
    num_nodes: int | None = None,
) -> dict[str, Any]:
    """Pipeline de comparaison entre ``GraphFrame.pageRank`` et le from-scratch sur ``edges.parquet``.

    - Lit les arêtes depuis ``cfg.path('parquet_dir') / 'edges.parquet'`` via Spark (et pandas pour
      le from-scratch de référence, conservé intact dans ``pagerank_scratch.py``).
    - Écrit UNIQUEMENT dans ``cfg.path('processed_dir')`` :
      ``graphframes_pagerank.npy``, ``graphframes_pagerank_report.json`` et
      ``graphframes_vs_scratch_pagerank.json`` (ne modifie JAMAIS ``global_pagerank.npy``
      ni aucun artefact ``dev`` / ``results/full``).
    - Exige ``preprocessing.spark.enabled: true`` et protège ``processed_dir`` et ``logs_dir``
      via ``ensure_safe_output_dir`` avant toute création de dossier ou écriture.
    """
    cfg = cfg or load_config()
    if not bool(cfg.get("preprocessing.spark.enabled", False)):
        raise ValueError(
            "L'étape PageRank GraphFrames exige 'preprocessing.spark.enabled: true' "
            "dans la configuration active (SEARCH_CONFIG isolé requis). Aucun repli local/pandas n'est effectué."
        )

    from src.preprocessing.spark_pipeline import ensure_safe_output_dir

    processed_dir = cfg.path("processed_dir")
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
    mode_val = str(mode if mode is not None else cfg.get("graph.graphframes_mode", "max_iter"))
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha doit appartenir à (0, 1)")
    if tol_val <= 0:
        raise ValueError("tol doit être positif")
    if max_iter_val < 1:
        raise ValueError("max_iter doit être >= 1")
    if mode_val not in VALID_MODES:
        raise ValueError(f"mode doit appartenir à {VALID_MODES}, valeur reçue : {mode_val!r}")

    if num_nodes is not None:
        num_nodes_val = int(num_nodes)
        num_nodes_source = "paramètre explicite num_nodes"
    else:
        features_path = processed_dir / "node_features.npy"
        if features_path.exists():
            num_nodes_val = int(np.load(features_path, mmap_mode="r").shape[0])
            num_nodes_source = "processed_dir/node_features.npy (dimension 0)"
        else:
            num_nodes_val = int(cfg.get("dataset.expected_nodes", 169343))
            num_nodes_source = "dataset.expected_nodes de la configuration active"
    if num_nodes_val < 1:
        raise ValueError(f"num_nodes doit être >= 1, valeur résolue : {num_nodes_val}")

    jar_file, py_parent = resolve_graphframes_paths(cfg, jar_path=jar_path, python_dir=python_dir)
    jar_sha256 = sha256(jar_file)
    h_sha1 = hashlib.sha1()
    with jar_file.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h_sha1.update(chunk)
    jar_sha1 = h_sha1.hexdigest()

    logger.info(
        "num_nodes=%d (%s) — sans fichier node_features.npy dans un dossier isolé, l'espace complet "
        "des sommets OGB est conservé comme dans build_citation_graph.",
        num_nodes_val, num_nodes_source,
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
            app_name="OGBN-Arxiv GraphFrames PageRank natif",
        )

    try:
        spark_version = str(spark_session.version)
        edges_spark = spark_session.read.parquet(str(edges_path.resolve())).select("src", "dst")

        gf_res = pagerank_graphframes(
            spark_session,
            edges_spark,
            num_nodes=num_nodes_val,
            alpha=alpha_val,
            tol=tol_val,
            max_iter=max_iter_val,
            mode=mode_val,
            jar_path=jar_file,
            python_dir=py_parent,
        )

        # From-scratch conservé et exécuté indépendamment sur la même adjacence binaire.
        edges_pdf = read_parquet(edges_path, columns=["src", "dst"])
        adj, src_valid, dst_valid, invalid_removed = _build_binary_csr(edges_pdf, num_nodes_val)
        out_deg_csr = np.asarray(adj.sum(axis=1)).ravel()
        dangling_mask = out_deg_csr == 0
        n_dang = int(dangling_mask.sum())

        scratch_res = pagerank_power_iteration(
            adj, alpha=alpha_val, tol=tol_val, max_iter=max_iter_val
        )
        # Référence from-scratch quasi exacte pour séparer l'effet de la tolérance du scratch
        # de l'erreur d'itération finie propre à GraphX.
        ref_tol = min(tol_val * 1e-4, 1e-10)
        ref_max_iter = max(max_iter_val * 10, 1000)
        scratch_exact = pagerank_power_iteration(
            adj, alpha=alpha_val, tol=ref_tol, max_iter=ref_max_iter, record_history=False
        )

        comparison = compare_rank_vectors(gf_res.ranks, scratch_res.ranks, gf_res, scratch_res)
        comparison.update(
            {
                "num_nodes": int(num_nodes_val),
                "num_nodes_source": num_nodes_source,
                "num_edges_csr_nnz": int(adj.nnz),
                "num_edges_unique_spark": int(gf_res.num_edges_unique),
                "invalid_references_removed": int(invalid_removed),
                "tol": float(tol_val),
                "max_iter": int(max_iter_val),
                "edge_convention": "arête (src, dst) : src cite dst ; le rang circule de src vers dst",
                "vs_scratch_quasi_exact": {
                    **_basic_vector_comparison(gf_res.ranks, scratch_exact.ranks),
                    "reference_tol": float(ref_tol),
                    "reference_max_iter": int(ref_max_iter),
                    "reference_iterations": int(scratch_exact.iterations),
                    "reference_converged": bool(scratch_exact.converged),
                    "reference_final_l1_error": float(scratch_exact.final_l1_error),
                },
                "scratch_config_vs_scratch_quasi_exact": _basic_vector_comparison(
                    scratch_res.ranks, scratch_exact.ranks
                ),
                "dead_end_analysis": {
                    "dangling_nodes": n_dang,
                    "non_dangling_nodes": int(num_nodes_val) - n_dang,
                    "dangling_fraction": float(n_dang) / float(num_nodes_val),
                    "graphframes_dangling_mass_normalized": float(gf_res.ranks[dangling_mask].sum()),
                    "scratch_dangling_mass_normalized": float(scratch_res.ranks[dangling_mask].sum()),
                    "graphframes_non_dangling_mass_normalized": float(gf_res.ranks[~dangling_mask].sum()),
                    "scratch_non_dangling_mass_normalized": float(scratch_res.ranks[~dangling_mask].sum()),
                    "graphframes_dangling_mean_rank": float(gf_res.ranks[dangling_mask].mean()) if n_dang else 0.0,
                    "graphframes_non_dangling_mean_rank": float(gf_res.ranks[~dangling_mask].mean()) if n_dang < num_nodes_val else 0.0,
                    "scratch_dangling_mean_rank": float(scratch_res.ranks[dangling_mask].mean()) if n_dang else 0.0,
                    "scratch_non_dangling_mean_rank": float(scratch_res.ranks[~dangling_mask].mean()) if n_dang < num_nodes_val else 0.0,
                    "graphframes_raw_dangling_mass_over_raw_sum": float(gf_res.dangling_mass_normalized),
                },
                "dead_end_handling_explanation": (
                    "1) Pendant les itérations GraphX, un nœud pendant (degré sortant 0) n'a aucune arête "
                    "sortante et n'émet aucun message de rang : sa masse n'est pas redistribuée aux autres "
                    "nœuds à chaque pas, contrairement à s(t)*v dans le from-scratch. "
                    "2) La téléportation GraphX est un scalaire constant resetProbability = 1 - alpha "
                    "(ajouté à chaque sommet à chaque pas en mode max_iter), non un terme à somme normalisée. "
                    "3) En fin de calcul, GraphX normalizeRankSum (SPARK-18847) met la somme des rangs bruts "
                    "à N (pas à 1) : nous normalisons ensuite r = pagerank / sum(pagerank) à somme 1. "
                    "4) Les pièges araignées reçoivent la téléportation constante à chaque pas (pas "
                    "d'absorption infinie de la masse au point fixe), mais en mode tol le critère d'arrêt "
                    "Pregel est un seuil local sur l'incrément de chaque sommet (non normalisé), et non "
                    "le seuil L1 global ||r(t+1)-r(t)||_1 du from-scratch. "
                    "5) Au point fixe exact, les distributions normalisées sont mathématiquement égales ; "
                    "l'écart observé ici mesure la convergence non exacte (itérations finies / tolérances)."
                ),
                "graphframes_jar": str(jar_file.resolve()),
                "graphframes_jar_sha256": jar_sha256,
                "graphframes_jar_sha1": jar_sha1,
                "graphframes_jar_sha1_matches_maven_official": bool(jar_sha1 == GRAPHFRAMES_JAR_SHA1_OFFICIAL),
                "graphframes_python_dir": str(py_parent.resolve()),
                "spark_version": spark_version,
                "pagerank_scratch_kept": "src.graph.pagerank_scratch.pagerank_power_iteration (non modifié)",
            }
        )

        saved_global_path = processed_dir / "global_pagerank.npy"
        if saved_global_path.exists():
            saved_pr = np.load(saved_global_path, mmap_mode="r")
            existing_info: dict[str, Any] = {
                "path": str(saved_global_path.resolve()),
                "read_only_check": True,
                "shape": list(saved_pr.shape),
            }
            if saved_pr.shape == gf_res.ranks.shape:
                existing_info["graphframes_l1_difference"] = float(
                    np.abs(gf_res.ranks - np.asarray(saved_pr)).sum()
                )
                existing_info["scratch_l1_difference"] = float(
                    np.abs(scratch_res.ranks - np.asarray(saved_pr)).sum()
                )
            comparison["existing_global_pagerank_npy_read_only"] = existing_info

        if with_networkx:
            lib_res = pagerank_networkx(
                src_valid, dst_valid, num_nodes_val, alpha=alpha_val, tol=tol_val, max_iter=max_iter_val
            )
            comparison["networkx_crosscheck"] = {
                "method": lib_res.method,
                "graphframes_vs_networkx_l1": float(np.abs(gf_res.ranks - lib_res.ranks).sum()),
                "graphframes_vs_networkx_max_abs": float(np.abs(gf_res.ranks - lib_res.ranks).max()),
                "graphframes_vs_networkx_spearman": float(spearmanr(gf_res.ranks, lib_res.ranks).statistic),
                "scratch_vs_networkx_l1": float(np.abs(scratch_res.ranks - lib_res.ranks).sum()),
                "scratch_vs_networkx_max_abs": float(np.abs(scratch_res.ranks - lib_res.ranks).max()),
                "networkx_time_sec": float(lib_res.elapsed_sec),
            }

        report = {
            "engine": "GraphFrame.pageRank (implémentation intégrée GraphFrames déléguant à GraphX org.apache.spark.graphx.lib.PageRank)",
            "graphframes_version": GRAPHFRAMES_VERSION,
            "graphframes_maven_artifact": f"io.graphframes:graphframes-spark3_2.12:{GRAPHFRAMES_VERSION}",
            "graphframes_python_tag": GRAPHFRAMES_PYTHON_TAG,
            "graphframes_jar": str(jar_file.resolve()),
            "graphframes_jar_sha256": jar_sha256,
            "graphframes_jar_sha1": jar_sha1,
            "graphframes_python_dir": str(py_parent.resolve()),
            "spark_version": spark_version,
            "num_nodes": int(num_nodes_val),
            "num_nodes_source": num_nodes_source,
            "num_edges_unique": int(gf_res.num_edges_unique),
            "alpha": alpha_val,
            "reset_probability": float(gf_res.reset_probability),
            "mode": mode_val,
            "tol": tol_val,
            "max_iter": int(max_iter_val),
            "iterations_executed": gf_res.iterations_executed,
            "converged_reported_by_graphx": None,
            "converged_report_note": (
                "GraphX pageRank() ne renvoie pas de booléen de convergence. Valeur null intentionnelle "
                "(aucun statut de convergence inventé). Voir residual_l1_google_post_run mesuré par nos soins."
            ),
            "residual_l1_google_post_run": float(gf_res.residual_l1_google),
            "residual_l1_lt_tol": bool(gf_res.converged_residual_lt_tol),
            "raw_ranks_sum_before_normalization": float(gf_res.raw_ranks_sum),
            "sum_after_normalization": float(gf_res.ranks.sum()),
            "min": float(gf_res.ranks.min()),
            "max": float(gf_res.ranks.max()),
            "dangling_nodes": int(gf_res.dangling_nodes),
            "elapsed_pagerank_call_sec": float(gf_res.elapsed_pagerank_call_sec),
            "elapsed_collect_and_stats_sec": float(gf_res.elapsed_collect_and_stats_sec),
            "elapsed_total_graphframes_sec": float(gf_res.elapsed_total_sec),
            "pagerank_npy_output": str((processed_dir / "graphframes_pagerank.npy").resolve()),
            "comparison_output": str((processed_dir / "graphframes_vs_scratch_pagerank.json").resolve()),
            "global_pagerank_npy_modified": False,
        }

        # Écriture exclusive dans processed_dir (déjà validé par ensure_safe_output_dir).
        processed_dir.mkdir(parents=True, exist_ok=True)
        np.save(processed_dir / "graphframes_pagerank.npy", gf_res.ranks)
        write_json(report, processed_dir / "graphframes_pagerank_report.json")
        write_json(comparison, processed_dir / "graphframes_vs_scratch_pagerank.json")

        logger.info(
            "Comparaison GraphFrame.pageRank vs scratch : L1=%.3e, max_abs=%.3e, Spearman=%.8f, "
            "top10=%s, top100=%s, L1 vs référence quasi exacte=%.3e",
            comparison["l1_difference"], comparison["max_absolute_difference"],
            comparison["spearman_correlation"], comparison["top10_overlap"], comparison["top100_overlap"],
            comparison["vs_scratch_quasi_exact"]["l1_difference"],
        )
        return {"report": report, "comparison": comparison}
    finally:
        if owns_session and spark_session is not None:
            spark_session.stop()
