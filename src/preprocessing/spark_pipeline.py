"""Pipeline PySpark de prétraitement textuel complet et strict (Step A).

Exécution réellement distribuée dans les workers PySpark :
1. lecture Parquet par Spark (chemin Windows brut ``str(path)``, jamais ``Path.as_uri()``) ;
2. nettoyage ``clean_text`` (UDF Spark), tokenisation regex + retrait stopwords (UDF Spark),
   lemmatisation WordNet (UDF Spark) — mêmes fonctions que le chemin local, parité garantie ;
3. comptage, ``processed_text`` et chaînes bigrammes/trigrammes calculés en SQL Spark sur les
   tokens lemmatisés ;
4. écriture Parquet par Spark de ``processed_documents.parquet`` (15 colonnes exactes) ;
5. comptages unigrammes/bigrammes/trigrammes et PMI/PPMI en DataFrames Spark ;
6. TF-IDF distribué Spark (formule IDF lissée scikit-learn + TF sublinéaire + norme L2) et
   écriture Parquet Spark de ``tfidf_keywords.parquet`` + sauvegarde du pont requête ;
7. arrêt de la session **uniquement à la fin** si elle appartient à cet appel (jamais avant
   la lemmatisation ou la PMI).

Sécurité des sorties : ``ensure_safe_output_dir`` refuse toujours toute écriture dans les
dossiers ``dev``/``full`` du dépôt (``data/parquet``, ``data/processed``, ``models``, ``indexes``,
``results``, etc.) ou tout chevauchement destructif avec l'entrée. Les dossiers d'une
configuration isolée (``SEARCH_CONFIG`` hors projet) sont autorisés lorsqu'ils sont passés
explicitement (étapes du pipeline principal). Aucun repli silencieux vers pandas n'existe.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from src.config import Config
from src.preprocessing.collocations import compute_collocations_spark, ngram_string_expr
from src.preprocessing.spark_functions import lemmatize_token_list, probe_worker_environment
from src.preprocessing.text_cleaning import clean_dataframe
from src.preprocessing.tokenization import tokenize_dataframe
from src.text_mining.spark_tfidf import build_tfidf_spark
from src.utils.file_utils import write_json
from src.utils.logging_config import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)

PROCESSED_COLUMNS: list[str] = [
    "node_id", "paper_id", "title", "abstract", "year", "label", "split",
    "clean_title", "clean_abstract", "clean_text", "processed_text", "tokens",
    "bigrams", "trigrams", "token_count",
]

INPUT_REQUIRED_COLUMNS: list[str] = ["node_id", "paper_id", "title", "abstract", "year", "label", "split"]

# Sous-dossiers du dépôt contenant les artefacts protégés (dev ou full) ou le code.
PROTECTED_RELATIVE_DIRS: tuple[str, ...] = (
    "data/parquet",
    "data/processed",
    "data/raw",
    "models",
    "indexes",
    "results",
    "configs",
    "src",
)


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def protected_directories(cfg: Config | None = None, project_root: Path | str | None = None) -> list[Path]:
    """Liste résolue des répertoires protégés en écriture par le pipeline Spark."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    protected = {(root / rel).resolve() for rel in PROTECTED_RELATIVE_DIRS}
    protected.add(root.resolve())

    if cfg is not None:
        # Protéger les chemins déclarés dans la configuration UNIQUEMENT lorsqu'ils se trouvent
        # dans le dépôt du projet. Lorsqu'un fichier SEARCH_CONFIG isole redirige parquet_dir,
        # models_dir, etc. vers un dossier hors projet, ces dossiers sont précisément les
        # destinations de sortie autorisées (et ne doivent donc pas être marqués protégés).
        for key in (
            "parquet_dir", "processed_dir", "raw_dir", "models_dir", "indexes_dir",
            "results_dir", "figures_dir", "tables_dir", "logs_dir",
        ):
            try:
                p = cfg.path(key).resolve()
            except KeyError:
                continue
            if _is_inside(p, root):
                protected.add(p)
        try:
            q_parent = cfg.path("queries_file").resolve().parent
            if _is_inside(q_parent, root):
                protected.add(q_parent)
        except KeyError:
            pass
    return sorted(protected, key=lambda p: len(str(p)))


def ensure_safe_output_dir(
    output_dir: Path | str,
    input_path: Path | str | None = None,
    cfg: Config | None = None,
    project_root: Path | str | None = None,
    *,
    allow_input_sibling: bool = False,
) -> Path:
    """Valider qu'un dossier de sortie Spark est isolé et n'écrase ni ``dev`` ni l'entrée.

    Lève ``ValueError`` (en français, avant toute écriture ou création de dossier) si le
    dossier demandé est un dossier protégé du projet, un de ses descendants ou un ancêtre,
    ou s'il chevauche le chemin d'entrée. Renvoie le chemin résolu en cas de succès.

    ``allow_input_sibling=True`` (réservé à l'étape ``preprocess`` du pipeline principal)
    autorise ``input_path`` à être un fichier situé dans ``output_dir`` — typiquement
    ``<parquet_dir>/documents.parquet`` lu en lecture seule pendant que Spark écrit
    ``<parquet_dir>/processed_documents.parquet`` et les tables PMI dans ``<parquet_dir>``.
    Les protections contre l'écrasement des artefacts du projet restent intégralement actives.
    """
    if output_dir is None or not str(output_dir).strip():
        raise ValueError("Un dossier de sortie isolé (--output-dir / output_dir) est obligatoire en mode Spark.")

    out = Path(output_dir).expanduser().resolve()
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    prot_dirs = protected_directories(cfg=cfg, project_root=root)

    for prot in prot_dirs:
        if out == prot or _is_inside(out, prot):
            raise ValueError(
                f"Écriture Spark refusée : le dossier de sortie {out} est protégé (artefacts dev/projet "
                f"ou code) ; il coïncide avec ou se situe dans {prot}. Choisir un dossier isolé hors du projet "
                "(par exemple sous le dossier temporaire système, ou un chemin hors projet dans SEARCH_CONFIG)."
            )
    # Interdire aussi que output_dir soit un ancêtre d'un dossier protégé (ex. racine C:\ ou racine du projet).
    for prot in prot_dirs:
        if _is_inside(prot, out):
            raise ValueError(
                f"Écriture Spark refusée : le dossier de sortie {out} englobe le dossier protégé {prot} "
                "(écrasement/suppression de données protégées possible). Choisir un sous-dossier isolé dédié."
            )

    if input_path is not None:
        inp = Path(input_path).expanduser().resolve()
        if allow_input_sibling:
            # L'entrée peut résider dans out_dir (fichier frère des sorties), mais jamais être
            # out_dir elle-même ni contenir out_dir (ex. dossier Parquet d'entrée écrasé en place).
            overlap = (out == inp) or _is_inside(out, inp)
        else:
            overlap = (out == inp) or _is_inside(out, inp) or _is_inside(inp, out)
        if overlap:
            raise ValueError(
                f"Écriture Spark refusée : le dossier de sortie {out} chevauche l'entrée {inp} "
                "(risque d'écraser les données sources lues en lecture seule). Choisir un dossier distinct."
            )

    return out


class ProcessTreeMemorySampler:
    """Échantillonne le RSS total du processus courant + tous ses processus enfants (JVM, workers)."""

    def __init__(self, interval_sec: float = 0.25):
        self.interval_sec = interval_sec
        self.peak_rss_mb = 0.0
        self.peak_python_rss_mb = 0.0
        self.max_concurrent_python_procs = 0
        self.seen_python_pids: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            me = psutil.Process(os.getpid())
            procs = [me] + me.children(recursive=True)
        except psutil.NoSuchProcess:
            return
        total = 0
        py_total = 0
        py_count = 0
        for p in procs:
            try:
                rss = p.memory_info().rss
                total += rss
                if "python" in p.name().lower():
                    py_total += rss
                    py_count += 1
                    self.seen_python_pids.add(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.max_concurrent_python_procs = max(self.max_concurrent_python_procs, py_count)
        total_mb = total / (1024 * 1024)
        if total_mb > self.peak_rss_mb:
            self.peak_rss_mb = total_mb
            self.peak_python_rss_mb = py_total / (1024 * 1024)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "ProcessTreeMemorySampler":
        self._sample_once()
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()


def clean_and_tokenize_spark(sdf, cfg: Config):
    """Chaîne Spark UDF + SQL produisant les 15 colonnes de ``processed_documents`` (DataFrame Spark).

    - ``clean_dataframe`` : UDF ``clean_text`` (``clean_title``, ``clean_abstract``, ``clean_text``) ;
    - ``tokenize_dataframe`` (branche Spark) : UDF de tokenisation regex + retrait des stopwords ;
    - UDF ``lemmatize_token_list`` : lemmatisation WordNet dans les workers sur les jetons filtrés ;
    - SQL Spark : ``bigrams``, ``trigrams`` (sur les tokens lemmatisés), ``token_count`` (long),
      ``processed_text``.
    """
    from pyspark.sql import functions as F
    from pyspark.sql.types import ArrayType, StringType

    missing = [c for c in INPUT_REQUIRED_COLUMNS if c not in sdf.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le Parquet d'entrée : {missing} (reçu : {sdf.columns})")

    out = clean_dataframe(sdf, cfg)
    out = tokenize_dataframe(out, cfg, text_column="clean_text")

    lem_udf = F.udf(lemmatize_token_list, ArrayType(StringType()))
    out = (
        out.withColumn("tokens", lem_udf(F.col("tokens")))
        .withColumn("bigrams", ngram_string_expr("tokens", 2))
        .withColumn("trigrams", ngram_string_expr("tokens", 3))
        .withColumn("token_count", F.size(F.col("tokens")).cast("long"))
        .withColumn("processed_text", F.concat_ws(" ", F.col("tokens")))
    )
    return out.select(*PROCESSED_COLUMNS)


def default_isolated_output_dir(cfg: Config) -> Path:
    """Dossier isolé hors projet et hors OneDrive utilisé par défaut quand l'API Python ne précise pas output_dir."""
    return Path(tempfile.gettempdir()) / "semantic_search_spark_preprocessing" / str(cfg.mode)


def run_spark_text_pipeline(
    cfg: Config,
    output_dir: Path | str,
    input_path: Path | str | None = None,
    limit: int | None = None,
    top_k_tfidf: int = 5,
    skip_tfidf: bool = False,
    spark=None,
    spark_overrides: dict[str, Any] | None = None,
    allow_input_sibling: bool = False,
) -> dict[str, Any]:
    """Exécuter le pipeline textuel complet en PySpark et écrire tous les artefacts dans ``output_dir``.

    Ne renvoie que des métadonnées (compteurs, durées, schémas, mémoire) et ne collecte
    jamais le corpus vers pandas. Lève une exception en français en cas d'échec Spark
    (aucun repli vers pandas). ``skip_tfidf=True`` permet à l'étape ``preprocess`` du pipeline
    principal de laisser le calcul du TF-IDF Spark à l'étape ``textmining``.
    """
    merged_spark_cfg: dict[str, Any] = dict(cfg.get("preprocessing.spark", {}) or {})
    merged_spark_cfg.update(spark_overrides or {})
    merged_spark_cfg["enabled"] = True

    source_path = Path(input_path) if input_path is not None else (cfg.path("parquet_dir") / "documents.parquet")
    out_dir = ensure_safe_output_dir(
        output_dir,
        input_path=source_path,
        cfg=cfg,
        project_root=cfg.project_root,
        allow_input_sibling=allow_input_sibling,
    )
    if not source_path.exists():
        raise FileNotFoundError(f"Fichier d'entrée Parquet introuvable : {source_path}")
    if limit is not None and int(limit) < 0:
        raise ValueError(f"--limit doit être un entier positif ou nul, reçu : {limit}")

    # Garde-fou explicite anti-destruction de l'entrée : quelle que soit l'option
    # allow_input_sibling, source_path ne doit jamais coïncider avec une cible d'écriture Spark.
    target_names = [
        "processed_documents.parquet", "unigrams.parquet", "bigrams_pmi.parquet",
        "trigrams_pmi.parquet", "spark_run_report.json",
    ]
    if not skip_tfidf:
        target_names.extend(["tfidf_keywords.parquet", "tfidf_spark_model"])
    resolved_source = source_path.resolve()
    for name in target_names:
        if resolved_source == (out_dir / name).resolve():
            raise ValueError(
                f"Écriture Spark refusée : le fichier d'entrée {source_path} coïncide avec la sortie "
                f"prévue {out_dir / name} (risque d'écraser la source). Choisir un autre dossier ou nom d'entrée."
            )

    owns_session = False
    session = spark
    t_start = time.perf_counter()
    durations: dict[str, float] = {}

    try:
        with ProcessTreeMemorySampler() as sampler:
            if session is None:
                session, owns_session = get_spark_session(
                    spark_cfg=merged_spark_cfg,
                    project_root=cfg.project_root,
                    app_name="OGBN-Arxiv PySpark Text Mining",
                )
            logger.info("Dossier de sortie Spark validé : %s (entrée lue en lecture seule : %s)", out_dir, source_path)

            # 1. Lecture Parquet native Spark + parallélisation des UDF sur un nombre de partitions
            # adapté au parallélisme local (sous Windows chaque tâche Python charge NLTK/WordNet à froid).
            t0 = time.perf_counter()
            sdf_raw = session.read.parquet(str(source_path))
            input_partitions = int(merged_spark_cfg.get("input_partitions", 2))
            if limit is not None:
                # LIMIT SQL borné à `limit` lignes puis repartition pour répartir les UDF entre les workers.
                sdf_in = sdf_raw.limit(int(limit)).repartition(max(1, input_partitions))
            else:
                # Corpus complet : simple shuffle Spark distribué (aucune collecte driver).
                sdf_in = sdf_raw.repartition(max(1, input_partitions))
            durations["read_and_repartition_sec"] = round(time.perf_counter() - t0, 3)

            # 2. Nettoyage, tokenisation, stopwords, lemmatisation, n-grammes et écriture Parquet Spark.
            t0 = time.perf_counter()
            sdf_processed = clean_and_tokenize_spark(sdf_in, cfg)
            processed_out = out_dir / "processed_documents.parquet"
            sdf_processed.write.mode("overwrite").parquet(str(processed_out))
            durations["clean_tokenize_lemma_ngrams_write_parquet_sec"] = round(time.perf_counter() - t0, 3)
            logger.info("processed_documents.parquet écrit par Spark en %.2f s", durations["clean_tokenize_lemma_ngrams_write_parquet_sec"])

            # Relecture native Parquet (Java/Spark, sans re-exécuter les UDF Python ni mettre en cache en RAM).
            sdf_proc = session.read.parquet(str(processed_out))
            n_docs = int(sdf_proc.count())

            # 3. Collocations PMI/PPMI calculées en DataFrames Spark (session toujours active).
            t0 = time.perf_counter()
            pmi_tables = compute_collocations_spark(sdf_proc, cfg, tokens_column="tokens", spark=session)
            pmi_counts: dict[str, int] = {}
            for key, table_sdf in pmi_tables.items():
                target = out_dir / f"{key}.parquet"
                table_sdf.write.mode("overwrite").parquet(str(target))
                pmi_counts[key] = int(session.read.parquet(str(target)).count())
            durations["pmi_collocations_spark_sec"] = round(time.perf_counter() - t0, 3)
            logger.info("Tables PMI Spark écrites (%s) en %.2f s", pmi_counts, durations["pmi_collocations_spark_sec"])

            # 4. TF-IDF distribué Spark + mots-clés top-k par document.
            tfidf_stats: dict[str, Any] | None = None
            tfidf_rows: int | None = None
            if not skip_tfidf:
                t0 = time.perf_counter()
                tf_kw_sdf, query_model, tfidf_stats = build_tfidf_spark(
                    sdf_proc,
                    cfg,
                    text_column="processed_text",
                    id_column="node_id",
                    top_k=int(top_k_tfidf),
                )
                tfidf_out = out_dir / "tfidf_keywords.parquet"
                tf_kw_sdf.write.mode("overwrite").parquet(str(tfidf_out))
                tfidf_rows = int(session.read.parquet(str(tfidf_out)).count())
                query_model.save(out_dir / "tfidf_spark_model")
                durations["tfidf_spark_sec"] = round(time.perf_counter() - t0, 3)
                logger.info("TF-IDF Spark écrit (%d lignes, vocabulaire=%d) en %.2f s", tfidf_rows, tfidf_stats["vocab_size"], durations["tfidf_spark_sec"])

            # 5. Sonde d'environnement des workers (quelques scalaires uniquement, sur partitions réelles).
            from pyspark.sql import functions as F
            from pyspark.sql.types import BooleanType, StringType, StructField, StructType

            probe_schema = StructType(
                [
                    StructField("python_version", StringType(), False),
                    StructField("torch_loaded", BooleanType(), False),
                    StructField("pandas_loaded", BooleanType(), False),
                ]
            )
            probe_udf = F.udf(probe_worker_environment, probe_schema)
            probe_rows = (
                sdf_proc.select(probe_udf(F.col("node_id") * 0).alias("probe"))
                .select("probe.*")
                .distinct()
                .limit(8)
                .collect()
            )
            worker_envs = [
                {"python_version": r["python_version"], "torch_loaded": bool(r["torch_loaded"]), "pandas_loaded": bool(r["pandas_loaded"])}
                for r in probe_rows
            ]

            schema_info = [
                {"name": field.name, "type": field.dataType.simpleString()} for field in sdf_proc.schema.fields
            ]
            # Version réelle de Java utilisée par la JVM Spark démarrée et taille max du heap.
            java_props = session.sparkContext._jvm.java.lang.System.getProperties()
            java_runtime_version = str(java_props.getProperty("java.version"))
            jvm_max_heap_mb = round(session.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory() / (1024 * 1024), 1)

        durations["total_pipeline_sec"] = round(time.perf_counter() - t_start, 3)

        summary: dict[str, Any] = {
            "engine": "PySpark distribué (aucun repli pandas)",
            "spark_version": session.version,
            "spark_master": session.sparkContext.master,
            "java_version_jvm": java_runtime_version,
            "driver_max_heap_mb": jvm_max_heap_mb,
            "shuffle_partitions": int(merged_spark_cfg.get("shuffle_partitions", 8)),
            "input_path_lu_seulement": str(source_path.resolve()),
            "output_dir": str(out_dir),
            "limit": int(limit) if limit is not None else None,
            "processed_documents_rows": n_docs,
            "processed_documents_columns": [c["name"] for c in schema_info],
            "processed_documents_schema": schema_info,
            "collocations_rows": pmi_counts,
            "tfidf_keywords_rows": tfidf_rows,
            "tfidf": tfidf_stats,
            "workers_observed": worker_envs,
            "memory_process_tree_peak_rss_mb": round(sampler.peak_rss_mb, 1),
            "memory_python_processes_at_peak_mb": round(sampler.peak_python_rss_mb, 1),
            "max_concurrent_python_processes": sampler.max_concurrent_python_procs,
            "distinct_python_pids_seen": len(sampler.seen_python_pids),
            "durations_sec": durations,
            "parquet_outputs": {
                "processed_documents": str(out_dir / "processed_documents.parquet"),
                "unigrams": str(out_dir / "unigrams.parquet"),
                "bigrams_pmi": str(out_dir / "bigrams_pmi.parquet"),
                "trigrams_pmi": str(out_dir / "trigrams_pmi.parquet"),
            },
        }
        if not skip_tfidf:
            summary["parquet_outputs"]["tfidf_keywords"] = str(out_dir / "tfidf_keywords.parquet")
            summary["query_model_dir"] = str(out_dir / "tfidf_spark_model")

        # Rapport JSON de métadonnées écrit dans le dossier isolé (fichier simple, pas un dossier Spark).
        write_json(summary, out_dir / "spark_run_report.json")
        logger.info("Pipeline PySpark terminé en %.2f s : %s documents traités", durations["total_pipeline_sec"], n_docs)
        return summary
    finally:
        if owns_session and session is not None:
            logger.info("Arrêt de la SparkSession créée pour ce pipeline (jamais avant la fin de PMI/TF-IDF).")
            session.stop()
