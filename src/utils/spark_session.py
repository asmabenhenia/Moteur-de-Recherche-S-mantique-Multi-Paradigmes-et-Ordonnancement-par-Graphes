"""Démarrage strict et sécurisé d'une SparkSession locale pour le prétraitement textuel.

Principes (Step A) :
- Aucun repli silencieux vers pandas : toute impossibilité de démarrer PySpark lève
  :class:`SparkStartupError` (ou une erreur de la bibliothèque remontée explicitement).
- Java : Spark 3.5 exige Java 8, 11 ou 17. On interroge le binaire ``java`` de
  ``JAVA_HOME`` (et non le ``java`` du ``PATH``, qui peut pointer vers Java 26).
- Workers Python : ``PYSPARK_PYTHON`` et ``PYSPARK_DRIVER_PYTHON`` sont alignés sur
  ``sys.executable`` afin d'éviter le shim ``python3`` (Python 3.14 sur la station
  Windows cible, source de ``Connection reset`` et ``WinError 10038``).
- Mémoire : réglages prudents par défaut (``local[2]``, ``1g`` de heap JVM) adaptés à
  un PC Windows de 8 Go de RAM ; surchargeables via ``preprocessing.spark`` ou CLI
  (par exemple ``local[4]`` et ``4g`` sur Kaggle disposant de ~30 Go de RAM).
- Isolation disque : ``spark.local.dir`` et le répertoire entrepôt Spark sont placés
  dans le dossier temporaire système (hors OneDrive et hors du dépôt git).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

SUPPORTED_JAVA_MAJORS: tuple[int, ...] = (8, 11, 17)
_VERSION_RE = re.compile(r'version "([^"]+)"')


class SparkStartupError(RuntimeError):
    """Levée lorsque PySpark ne peut pas démarrer alors que le mode Spark est demandé."""


def _parse_java_major(text: str) -> int | None:
    """Extraire le numéro de version majeur Java (1.8 -> 8, 11.0.2 -> 11, 17 -> 17, 26.0.1 -> 26)."""
    match = _VERSION_RE.search(text)
    version_str = match.group(1) if match else text.strip().split()[0] if text.strip() else ""
    if not version_str:
        return None
    parts = version_str.split(".")
    try:
        if parts[0] == "1" and len(parts) >= 2:
            return int(parts[1])
        return int(parts[0])
    except ValueError:
        return None


def _java_executable(java_home: Path | str) -> Path:
    name = "java.exe" if os.name == "nt" else "java"
    candidate = Path(java_home) / "bin" / name
    if candidate.is_file():
        return candidate
    jre_candidate = Path(java_home) / "jre" / "bin" / name
    return jre_candidate


def probe_java(java_home: Path | str) -> tuple[int | None, str]:
    """Interroger réellement ``<JAVA_HOME>/bin/java -version`` et renvoyer (majeur, ligne de version)."""
    exe = _java_executable(java_home)
    if not exe.is_file():
        return None, f"exécutable java introuvable sous {java_home}"
    try:
        proc = subprocess.run(
            [str(exe), "-version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic précis à remonter
        return None, f"échec de l'appel à {exe} : {type(exc).__name__}: {exc}"
    output = (proc.stderr or "") + "\n" + (proc.stdout or "")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    first_line = lines[0] if lines else f"code retour {proc.returncode}"
    return _parse_java_major(output), first_line


def _java_version() -> str:
    """Version de Java qui sera effectivement utilisée par Spark (JAVA_HOME en priorité sur PATH)."""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        _, line = probe_java(java_home)
        return line
    try:
        proc = subprocess.run(["java", "-version"], capture_output=True, text=True, timeout=15, check=False)
        output = (proc.stderr or "") + "\n" + (proc.stdout or "")
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        return lines[0] if lines else "inconnue"
    except Exception:  # noqa: BLE001
        return "inconnue"


def _candidate_java_homes(spark_cfg: dict[str, Any]) -> list[Path]:
    candidates: list[Path] = []
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        candidates.append(Path(env_home))

    which_java = shutil.which("java")
    if which_java:
        try:
            # Remonter depuis .../bin/java(.exe) (ou javapath résolu) jusqu'à JAVA_HOME
            exe_real = Path(which_java).resolve()
            if exe_real.parent.name.lower() == "bin":
                candidates.append(exe_real.parent.parent)
        except OSError:
            pass

    glob_roots = [
        Path(r"C:\Program Files\Java"),
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\Microsoft"),
        Path(r"C:\Java"),
        Path("/usr/lib/jvm"),
    ]
    patterns = ("jdk-17*", "jdk-11*", "jdk-1.8*", "jre1.8*", "jdk1.8*", "java-17*", "java-11*", "java-1.8*", "java-8*")
    for root in glob_roots:
        if root.is_dir():
            for pattern in patterns:
                for found in sorted(root.glob(pattern), reverse=True):
                    candidates.append(found)

    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def resolve_java_home(spark_cfg: dict[str, Any] | None = None) -> tuple[Path, str]:
    """Trouver un Java 8/11/17 compatible avec Spark 3.5, sans jamais retomber sur Java 26.

    Si ``spark_cfg['java_home']`` (ou la variable ``SEARCH_SPARK_JAVA_HOME``) est
    explicitement fourni, ce chemin est imposé : toute valeur non compatible lève
    immédiatement :class:`SparkStartupError`.
    """
    spark_cfg = spark_cfg or {}
    explicit = spark_cfg.get("java_home") or os.environ.get("SEARCH_SPARK_JAVA_HOME")
    if explicit:
        major, line = probe_java(explicit)
        if major not in SUPPORTED_JAVA_MAJORS:
            raise SparkStartupError(
                f"Le chemin Java configuré dans preprocessing.spark.java_home ({explicit!r}) "
                f"ne fournit pas un Java 8/11/17 compatible avec Spark 3.5. Version détectée : {line}. "
                "Aucun repli vers un autre Java ni vers pandas n'a été effectué."
            )
        return Path(explicit).resolve(), line

    for candidate in _candidate_java_homes(spark_cfg):
        major, line = probe_java(candidate)
        if major in SUPPORTED_JAVA_MAJORS:
            return candidate.resolve(), line

    raise SparkStartupError(
        "Aucune installation Java 8, 11 ou 17 compatible avec Spark 3.5 n'a été trouvée "
        f"(JAVA_HOME={os.environ.get('JAVA_HOME')!r}). Installer un JDK/JRE 8, 11 ou 17 puis définir "
        "JAVA_HOME (ou preprocessing.spark.java_home) vers sa racine. Aucun logiciel n'est installé "
        "automatiquement et aucun repli silencieux vers pandas n'est effectué."
    )


def _hadoop_home_from_dir(path: Path) -> Path | None:
    if (path / "bin" / "winutils.exe").is_file():
        return path
    if path.name.lower() == "bin" and (path / "winutils.exe").is_file():
        return path.parent
    return None


def configure_hadoop_home(spark_cfg: dict[str, Any] | None = None) -> tuple[str | None, str]:
    """Sur Windows, pointer HADOOP_HOME (processus courant uniquement) vers un dossier contenant winutils.exe.

    ``HADOOP_HOME`` doit être la racine Hadoop (contenant ``bin\\winutils.exe``) et non ``...\\bin``.
    Ne modifie ni le registre ni les variables d'environnement système de Windows.
    """
    if os.name != "nt":
        return None, "HADOOP_HOME non requis sous Linux/macOS (Hadoop natif POSIX)."

    spark_cfg = spark_cfg or {}
    candidates: list[Path] = []
    if spark_cfg.get("hadoop_home"):
        candidates.append(Path(spark_cfg["hadoop_home"]))
    if os.environ.get("HADOOP_HOME"):
        candidates.append(Path(os.environ["HADOOP_HOME"]))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry.strip():
            candidates.append(Path(entry.strip()))

    for candidate in candidates:
        home = _hadoop_home_from_dir(candidate)
        if home is not None:
            os.environ["HADOOP_HOME"] = str(home)
            bin_dir = str(home / "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if bin_dir.lower() not in {p.lower() for p in path_entries}:
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            return str(home), f"winutils.exe trouvé via HADOOP_HOME={home}"

    # Aucun winutils.exe trouvé : utiliser un dossier local isolé valide pour éviter les erreurs de chemin.
    local_home = Path(tempfile.gettempdir()) / "semantic_search_hadoop_local"
    (local_home / "bin").mkdir(parents=True, exist_ok=True)
    os.environ["HADOOP_HOME"] = str(local_home)
    return str(local_home), (
        "winutils.exe introuvable sur cette machine : HADOOP_HOME temporaire isolé utilisé "
        f"({local_home}). L'écriture Parquet locale en Java NIO reste fonctionnelle (warning Hadoop possible)."
    )


def configure_spark_environment(
    spark_cfg: dict[str, Any] | None = None,
    project_root: Path | str | None = None,
) -> dict[str, Any]:
    """Positionner les variables d'environnement nécessaires avant tout démarrage de SparkContext."""
    spark_cfg = spark_cfg or {}
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]

    java_home, java_line = resolve_java_home(spark_cfg)
    os.environ["JAVA_HOME"] = str(java_home)

    python_exe = str(spark_cfg.get("python_executable") or sys.executable)
    if not Path(python_exe).is_file():
        raise SparkStartupError(f"Exécutable Python introuvable pour les workers Spark : {python_exe!r}")
    os.environ["PYSPARK_PYTHON"] = python_exe
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_exe

    import pyspark

    spark_home = str(Path(pyspark.__file__).resolve().parent)
    os.environ["SPARK_HOME"] = spark_home

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if root_str not in existing_pp:
        os.environ["PYTHONPATH"] = root_str + (os.pathsep + os.pathsep.join(existing_pp) if existing_pp else "")
    else:
        os.environ["PYTHONPATH"] = os.pathsep.join(existing_pp)

    hadoop_home, hadoop_note = configure_hadoop_home(spark_cfg)

    return {
        "java_home": str(java_home),
        "java_version": java_line,
        "hadoop_home": hadoop_home,
        "hadoop_note": hadoop_note,
        "python_executable": python_exe,
        "spark_home": spark_home,
        "project_root": root_str,
    }


def start_spark_session(
    spark_cfg: dict[str, Any] | None = None,
    project_root: Path | str | None = None,
    app_name: str = "OGBN-Arxiv PySpark Text Mining",
):
    """Démarrer (ou réutiliser) une SparkSession configurée pour un poste limité en RAM.

    Aucune exception n'est masquée : en cas d'échec, :class:`SparkStartupError` est levée
    avec la cause technique complète. L'appelant vérifie s'il est propriétaire de la session
    via :func:`get_spark_session` s'il souhaite éviter d'arrêter une session partagée.
    """
    spark_cfg = spark_cfg or {}
    info = configure_spark_environment(spark_cfg, project_root=project_root)
    python_exe = info["python_executable"]
    root_str = info["project_root"]

    temp_base = Path(spark_cfg.get("temp_dir") or Path(tempfile.gettempdir()) / "semantic_search_spark").resolve()
    local_dir = temp_base / "local"
    warehouse_dir = temp_base / "warehouse"
    local_dir.mkdir(parents=True, exist_ok=True)
    warehouse_dir.mkdir(parents=True, exist_ok=True)

    master = str(spark_cfg.get("master", "local[2]"))
    driver_memory = str(spark_cfg.get("driver_memory", "1g"))
    executor_memory = str(spark_cfg.get("executor_memory", "1g"))
    shuffle_partitions = str(int(spark_cfg.get("shuffle_partitions", 8)))
    max_result_size = str(spark_cfg.get("max_result_size", "512m"))

    extra_jars = [str(Path(j).resolve()) for j in (spark_cfg.get("extra_jars") or [])]
    if extra_jars:
        missing_jars = [j for j in extra_jars if not Path(j).is_file()]
        if missing_jars:
            raise SparkStartupError(f"Jars supplémentaires demandés introuvables sur disque : {missing_jars}")

    from pyspark.sql import SparkSession

    try:
        builder = (
            SparkSession.builder.master(master)
            .appName(app_name)
            .config("spark.driver.memory", driver_memory)
            .config("spark.executor.memory", executor_memory)
            .config("spark.sql.shuffle.partitions", shuffle_partitions)
            .config("spark.driver.maxResultSize", max_result_size)
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.driver.host", str(spark_cfg.get("driver_host", "127.0.0.1")))
            .config("spark.driver.bindAddress", str(spark_cfg.get("driver_bind_address", "127.0.0.1")))
            .config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .config("spark.progress.bar.enabled", "false")
            .config("spark.local.dir", str(local_dir).replace("\\", "/"))
            .config("spark.sql.warehouse.dir", str(warehouse_dir).replace("\\", "/"))
            # Catalogue « in-memory » : aucune base Derby / metastore_db / derby.log créée sur disque.
            .config("spark.sql.catalogImplementation", "in-memory")
            .config("spark.sql.autoBroadcastJoinThreshold", str(spark_cfg.get("auto_broadcast_threshold", "10m")))
            .config("spark.pyspark.python", python_exe)
            .config("spark.pyspark.driver.python", python_exe)
            .config("spark.executorEnv.PYTHONPATH", os.environ.get("PYTHONPATH", root_str))
        )
        if not spark_cfg.get("preload_torch_in_workers", False):
            builder = builder.config("spark.executorEnv.SEARCH_PYSPARK_TEXT_WORKER", "1")
        if extra_jars:
            jars_csv = ",".join(j.replace("\\", "/") for j in extra_jars)
            classpath = os.pathsep.join(extra_jars)
            builder = (
                builder.config("spark.jars", jars_csv)
                .config("spark.driver.extraClassPath", classpath)
                .config("spark.executor.extraClassPath", classpath)
            )

        spark = builder.getOrCreate()
    except Exception as exc:  # noqa: BLE001 - envelopper sans jamais retomber sur pandas
        raise SparkStartupError(
            "Échec du démarrage de PySpark alors que le mode Spark est demandé. "
            "Aucun repli vers pandas n'est effectué. "
            f"Cause : {type(exc).__name__}: {exc}"
        ) from exc

    spark.sparkContext.setLogLevel(str(spark_cfg.get("log_level", "WARN")))
    logger.info(
        "Session PySpark %s active : master=%s, driver_memory=%s, shuffle_partitions=%s, %s",
        spark.version, master, driver_memory, shuffle_partitions, info["java_version"],
    )
    logger.info("Workers Python : %s | Hadoop : %s", python_exe, info["hadoop_note"])
    return spark


def get_spark_session(
    spark_cfg: dict[str, Any] | None = None,
    project_root: Path | str | None = None,
    app_name: str = "OGBN-Arxiv PySpark Text Mining",
) -> tuple[Any, bool]:
    """Renvoyer ``(session, est_proprietaire)`` afin de ne pas arrêter une session fournie/partagée."""
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        try:
            # Vérifier que le contexte n'est pas déjà arrêté
            _ = active.sparkContext.appName
            if not active.sparkContext._jsc.sc().isStopped():
                logger.info("Réutilisation de la SparkSession déjà active (%s).", active.sparkContext.appName)
                return active, False
        except Exception:  # noqa: BLE001 - session morte : en recréer une proprement
            logger.warning("La SparkSession active est arrêtée ou invalide ; création d'une nouvelle session.")

    spark = start_spark_session(spark_cfg=spark_cfg, project_root=project_root, app_name=app_name)
    return spark, True
