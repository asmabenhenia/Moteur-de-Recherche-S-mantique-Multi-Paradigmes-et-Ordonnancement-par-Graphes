"""Exécuteur reproductible du pipeline, étape par étape.

Exemples :
    python scripts/run_pipeline.py --mode dev --stage download
    python scripts/run_pipeline.py --mode dev --stage integrate
    python scripts/run_pipeline.py --mode dev --stage preprocess
    python scripts/run_pipeline.py --mode dev --stage textmining
    python scripts/run_pipeline.py --mode dev --stage embeddings
    python scripts/run_pipeline.py --mode dev --stage graph
    python scripts/run_pipeline.py --mode dev --stage search
    python scripts/run_pipeline.py --mode full --stage all

Mode Spark (``preprocessing.spark.enabled: true``) :
- ``preprocess`` exécute nettoyage, tokenisation, lemmatisation, n-grammes et PMI/PPMI en
  PySpark et écrit ``processed_documents.parquet`` et les tables PMI dans ``parquet_dir`` ;
- ``textmining`` lit ce Parquet Spark via Spark, calcule le TF-IDF avec
  :func:`src.text_mining.spark_tfidf.build_tfidf_spark` (jamais ``build_tfidf`` sklearn),
  écrit ``tfidf_keywords.parquet`` en Parquet Spark et sauvegarde le pont de requête
  ``SparkTfidfQueryModel`` dans ``models_dir/tfidf_spark`` ; BM25 et TextRank sont ensuite
  ajustés localement sur ces sorties Spark (TextRank exploite les tables PMI Spark) ;
- ``embeddings``, ``graph``, ``search`` et ``run_experiments.py`` lisent ces sorties dans les
  dossiers définis par ``SEARCH_CONFIG`` ;
- ``graphframes`` (étape optionnelle, hors ``all``) exécute PageRank distribué avec GraphFrames
  (jar fourni explicitement via ``graph.graphframes_jar`` ou ``SEARCH_GRAPHFRAMES_JAR``), compare
  au from-scratch conservé et écrit uniquement dans ``processed_dir`` (aucun repli si jar absent) ;
- les chemins de sortie sont vérifiés avant toute création de dossier : aucun dossier protégé
  du dépôt (``data/parquet``, ``models``, ``results``...) ne peut être écrasé, les journaux vont
  dans ``logs_dir`` et toute erreur Java/Spark renvoie un code retour non nul (aucun repli pandas).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Iterable

import torch  # noqa: F401 - charger torch avant sklearn/nltk/OGB sous Windows (WinError 1114)
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config, load_config
from src.data_ingestion.download_dataset import download_all
from src.data_ingestion.integrate_dataset import run_integration
from src.preprocessing.pipeline import preprocess_corpus
from src.preprocessing.spark_pipeline import (
    ProcessTreeMemorySampler,
    ensure_safe_output_dir,
)
from src.text_mining.bm25 import build_bm25
from src.text_mining.spark_tfidf import MODEL_FILENAME, SparkTfidfQueryModel, build_tfidf_spark
from src.text_mining.textrank import extract_textrank_keywords
from src.text_mining.tfidf import build_tfidf
from src.utils.file_utils import read_parquet, write_json
from src.utils.logging_config import configure_script_logging
from src.utils.spark_session import SparkStartupError, get_spark_session, resolve_java_home

# Logger sans fichier à l'import : le handler fichier n'est posé que dans main() après
# chargement de SEARCH_CONFIG, afin de ne jamais écrire results/logs/pipeline.log du dépôt.
logger = logging.getLogger("pipeline")

ALL_STAGES = ("download", "integrate", "preprocess", "textmining", "embeddings", "graph")
STAGES = ALL_STAGES + ("graphframes", "search", "all")

# Clés de dossiers (dans cfg.paths) recevant des fichiers produits par chaque étape.
_STAGE_OUTPUT_PATH_KEYS: dict[str, tuple[str, ...]] = {
    "download": ("raw_dir",),
    "integrate": ("raw_dir", "parquet_dir", "processed_dir"),
    "preprocess": ("parquet_dir",),
    "textmining": ("parquet_dir", "models_dir"),
    "embeddings": ("models_dir", "indexes_dir", "results_dir"),
    "graph": ("processed_dir",),
    "graphframes": ("processed_dir",),
    "search": ("results_dir", "processed_dir"),
}


def spark_is_enabled(cfg: Config) -> bool:
    """Indiquer si ``preprocessing.spark.enabled`` est activé dans la configuration active."""
    return bool(cfg.get("preprocessing.spark.enabled", False))


def ensure_spark_stage_paths_safe(cfg: Config, stages: Iterable[str]) -> None:
    """Refuser avant tout Spark/écriture tout chemin de sortie pointant vers un dossier protégé du projet.

    S'applique lorsque ``preprocessing.spark.enabled`` est vrai : même si un ``SEARCH_CONFIG``
    désignait par erreur ``data/parquet``, ``models`` ou ``results`` du dépôt, la commande
    échouerait avec ``ValueError`` (« protégé ») avant d'ouvrir un journal ou une session Spark.
    """
    keys: list[str] = ["logs_dir"]
    for stage in stages:
        for key in _STAGE_OUTPUT_PATH_KEYS.get(stage, ()):
            if key not in keys:
                keys.append(key)
    for key in keys:
        ensure_safe_output_dir(cfg.path(key), input_path=None, cfg=cfg, project_root=cfg.project_root)


def embed_stats_dict(cfg: Config, method: str, model, embeddings) -> dict:
    from src.embeddings.vector_index import FaissIndex

    index = FaissIndex(cfg)
    index.build(embeddings, read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet", columns=["node_id"])["node_id"])
    index_dir = cfg.path("indexes_dir") / method
    index.save(index_dir)
    stats = {
        "method": method,
        "embedding_dim": int(embeddings.shape[1]),
        "num_documents": int(embeddings.shape[0]),
        "training_sec": round(float(getattr(model, "training_sec", 0.0)), 3),
        "encoding_sec": round(float(getattr(model, "encoding_sec", 0.0)), 3),
        "embedding_bytes": int(embeddings.nbytes),
        "index_bytes": int(index.size_bytes(index_dir)),
        "index_type": index.index_type,
        "model_name": getattr(model, "model_name", method),
        "documents_source": str((cfg.path("parquet_dir") / "processed_documents.parquet").resolve()),
    }
    write_json(stats, cfg.path("results_dir") / "tables" / f"embedding_stats_{method}.json")
    return stats


def stage_preprocess(cfg: Config) -> dict:
    """Étape ``preprocess`` : PySpark si ``preprocessing.spark.enabled: true``, sinon pandas local."""
    if spark_is_enabled(cfg):
        summary = preprocess_corpus(
            cfg,
            use_spark=True,
            output_dir=cfg.path("parquet_dir"),
            include_tfidf=False,
            return_dataframe=False,
            allow_input_sibling=True,
        )
        return {
            "engine": "PySpark",
            "preprocessing_engine": "pyspark",
            "tfidf_computed_at_this_stage": False,
            "tfidf_delegated_to": "textmining (build_tfidf_spark)",
            "processed_documents": summary["processed_documents_rows"],
            "collocations_rows": summary["collocations_rows"],
            "output_dir": summary["output_dir"],
            "input_read_only": summary["input_path_lu_seulement"],
            "parquet_outputs": summary["parquet_outputs"],
            "spark_version": summary["spark_version"],
            "java_version_jvm": summary["java_version_jvm"],
            "memory_process_tree_peak_rss_mb": summary["memory_process_tree_peak_rss_mb"],
            "durations_sec": summary["durations_sec"],
        }
    df = preprocess_corpus(cfg, use_spark=False)
    return {"engine": "pandas", "processed_documents": len(df)}


def stage_textmining_local(cfg: Config) -> dict:
    """Chemin local historique (scikit-learn TF-IDF + BM25 + TextRank) lorsque Spark est désactivé."""
    from src.utils.file_utils import write_parquet

    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    tfidf = build_tfidf(cfg, docs["processed_text"].tolist())
    kw = tfidf.keywords_for_corpus(docs["processed_text"].tolist(), docs["node_id"].tolist(), top_k=5)
    write_parquet(kw, cfg.path("parquet_dir") / "tfidf_keywords.parquet")
    bm25 = build_bm25(cfg, docs["tokens"].tolist(), docs["node_id"].tolist())
    tr = extract_textrank_keywords(cfg, docs)
    return {
        "engine": "local (scikit-learn/pandas)",
        "tfidf_engine": "sklearn",
        "tfidf_vocab": len(tfidf.vocabulary),
        "bm25_vocab": len(bm25.vocab),
        "textrank_documents": len(tr),
    }


def stage_textmining_spark(cfg: Config) -> dict:
    """Étape ``textmining`` en PySpark strict (aucun appel au TF-IDF scikit-learn, aucun repli pandas).

    - Lit ``<parquet_dir>/processed_documents.parquet`` nativement avec ``spark.read.parquet`` ;
    - calcule vocabulaire, IDF, poids L2 et top-5 par document avec ``build_tfidf_spark`` ;
    - écrit ``tfidf_keywords.parquet`` par Spark (dossier Parquet Spark natif) ;
    - sauvegarde ``SparkTfidfQueryModel`` dans ``models_dir/tfidf_spark`` (sans matrice corpus) ;
    - arrête la session Spark dont elle est propriétaire AVANT d'ajuster BM25 et TextRank
      localement sur les sorties Spark afin de libérer la mémoire de la JVM.
    """
    ensure_spark_stage_paths_safe(cfg, ("textmining",))
    parquet_dir = cfg.path("parquet_dir")
    processed_path = parquet_dir / "processed_documents.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Entrée Spark introuvable : {processed_path}. Exécuter d'abord l'étape preprocess "
            "avec preprocessing.spark.enabled: true. Aucun repli sur documents.parquet ni pandas."
        )

    merged_spark_cfg = dict(cfg.get("preprocessing.spark", {}) or {})
    merged_spark_cfg["enabled"] = True
    durations: dict[str, float] = {}
    t_start = time.perf_counter()
    sampler = ProcessTreeMemorySampler()
    session = None
    owns_session = False

    try:
        session, owns_session = get_spark_session(
            spark_cfg=merged_spark_cfg,
            project_root=cfg.project_root,
            app_name="OGBN-Arxiv PySpark Text Mining - textmining",
        )
        with sampler:
            t0 = time.perf_counter()
            sdf_proc = session.read.parquet(str(processed_path))
            required = ["node_id", "processed_text", "tokens"]
            missing = [c for c in required if c not in sdf_proc.columns]
            if missing:
                raise ValueError(
                    f"Colonnes manquantes dans {processed_path} : {missing} (reçu : {sdf_proc.columns}). "
                    "Aucun repli pandas effectué."
                )
            logger.info("TF-IDF Spark : lecture native de %s", processed_path)

            t0 = time.perf_counter()
            tf_kw_sdf, query_model, tfidf_stats = build_tfidf_spark(
                sdf_proc,
                cfg,
                text_column="processed_text",
                id_column="node_id",
                top_k=5,
            )
            tfidf_out = parquet_dir / "tfidf_keywords.parquet"
            tf_kw_sdf.write.mode("overwrite").parquet(str(tfidf_out))
            tfidf_rows = int(session.read.parquet(str(tfidf_out)).count())
            n_docs = int(tfidf_stats["n_documents"])
            if tfidf_rows != n_docs:
                raise RuntimeError(
                    f"Incohérence TF-IDF Spark : {tfidf_rows} lignes écrites dans {tfidf_out} pour "
                    f"{n_docs} documents d'entrée. Aucun repli pandas effectué."
                )
            durations["spark_tfidf_build_write_readback_sec"] = round(time.perf_counter() - t0, 3)

            tfidf_model_dir = cfg.path("models_dir") / "tfidf_spark"
            query_model.save(tfidf_model_dir)

            java_props = session.sparkContext._jvm.java.lang.System.getProperties()
            java_version_jvm = str(java_props.getProperty("java.version"))
            spark_version = str(session.version)
            spark_master = str(session.sparkContext.master)
            logger.info(
                "TF-IDF Spark écrit par Spark dans %s (%d lignes, vocab=%d) en %.2f s",
                tfidf_out, tfidf_rows, tfidf_stats["vocab_size"],
                durations["spark_tfidf_build_write_readback_sec"],
            )
    finally:
        if owns_session and session is not None:
            logger.info("Arrêt de la SparkSession de textmining avant BM25/TextRank locaux (libération RAM JVM).")
            session.stop()

    # Vérification post-écriture et calculs locaux (BM25, TextRank) sur les seules sorties Spark.
    t_local = time.perf_counter()
    docs = read_parquet(processed_path, columns=["node_id", "processed_text", "tokens"])
    tfidf_df = read_parquet(tfidf_out)
    if len(docs) != n_docs or len(tfidf_df) != n_docs:
        raise RuntimeError(
            f"Relecture Parquet incohérente : processed_documents={len(docs)}, "
            f"tfidf_keywords={len(tfidf_df)}, attendu={n_docs}."
        )

    # Contrôle de concordance entre la table Spark relue et le pont SparkTfidfQueryModel (sans JVM).
    tfidf_series = tfidf_df.set_index("node_id")["tfidf_keywords"]
    n_checked = min(200, len(docs))
    positions = np.linspace(0, len(docs) - 1, num=n_checked, dtype=int)
    exact_matches = 0
    jaccards: list[float] = []
    for pos in positions:
        nid = int(docs["node_id"].iloc[pos])
        text = docs["processed_text"].iloc[pos]
        expected = list(tfidf_series.loc[nid])
        predicted = [term for term, _ in query_model.top_keywords(text, top_k=5)]
        if predicted == expected:
            exact_matches += 1
        union = set(predicted) | set(expected)
        jaccards.append(1.0 if not union else len(set(predicted) & set(expected)) / len(union))
    mean_jaccard = float(np.mean(jaccards)) if jaccards else 1.0
    if exact_matches < max(1, int(0.95 * n_checked)):
        raise RuntimeError(
            f"Écart inattendu entre la table Spark tfidf_keywords.parquet et SparkTfidfQueryModel : "
            f"{exact_matches}/{n_checked} top-5 identiques. Aucun repli sklearn effectué."
        )
    durations["query_model_parity_check_sec"] = round(time.perf_counter() - t_local, 3)

    t0 = time.perf_counter()
    bm25 = build_bm25(cfg, docs["tokens"].tolist(), docs["node_id"].tolist())
    durations["bm25_local_on_spark_outputs_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    tr = extract_textrank_keywords(cfg, docs)
    durations["textrank_local_on_spark_pmi_sec"] = round(time.perf_counter() - t0, 3)
    if len(tr) != n_docs:
        raise RuntimeError(f"TextRank a produit {len(tr)} lignes au lieu de {n_docs}.")

    durations["total_textmining_spark_sec"] = round(time.perf_counter() - t_start, 3)
    report = {
        "engine": "PySpark",
        "tfidf_engine": "spark",
        "tfidf_builder": "src.text_mining.spark_tfidf.build_tfidf_spark",
        "sklearn_build_tfidf_used": False,
        "parquet_dir": str(parquet_dir.resolve()),
        "processed_documents_source": str(processed_path.resolve()),
        "tfidf_keywords_output": str(tfidf_out.resolve()),
        "tfidf_keywords_is_spark_directory": tfidf_out.is_dir(),
        "tfidf_model_dir": str(tfidf_model_dir.resolve()),
        "tfidf_model_file": str((tfidf_model_dir / MODEL_FILENAME).resolve()),
        "tfidf_vocab": int(tfidf_stats["vocab_size"]),
        "tfidf_keywords_rows": tfidf_rows,
        "documents_count": n_docs,
        "bm25_vocab": len(bm25.vocab),
        "textrank_documents": len(tr),
        "query_model_verification": {
            "checked": n_checked,
            "exact_top5_order_matches": exact_matches,
            "mean_jaccard_top5": round(mean_jaccard, 6),
        },
        "textrank_pmi_sources": {
            "bigrams_pmi": str((parquet_dir / "bigrams_pmi.parquet").resolve()),
            "trigrams_pmi": str((parquet_dir / "trigrams_pmi.parquet").resolve()),
        },
        "spark_version": spark_version,
        "spark_master": spark_master,
        "java_version_jvm": java_version_jvm,
        "memory_process_tree_peak_rss_mb": round(sampler.peak_rss_mb, 1),
        "durations_sec": durations,
    }
    write_json(report, tfidf_model_dir / "textmining_spark_report.json")
    logger.info(
        "Étape textmining Spark terminée en %.2f s : %d docs, vocab TF-IDF=%d, BM25 vocab=%d",
        durations["total_textmining_spark_sec"], n_docs, report["tfidf_vocab"], report["bm25_vocab"],
    )
    return report


def stage_textmining(cfg: Config) -> dict:
    """Étape ``textmining`` : TF-IDF Spark si ``preprocessing.spark.enabled: true``, sinon sklearn."""
    if spark_is_enabled(cfg):
        return stage_textmining_spark(cfg)
    return stage_textmining_local(cfg)


def stage_embeddings(cfg: Config, methods: list[str]) -> dict:
    from src.embeddings.fasttext_embeddings import build_fasttext
    from src.embeddings.lsa import build_lsa
    from src.embeddings.transformer_embeddings import build_transformer

    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    texts = docs["processed_text"].tolist()
    raw_titles_abstracts = (docs["title"].fillna("") + ". " + docs["abstract"].fillna("")).tolist()
    tokens = docs["tokens"].tolist()
    results = {}
    for method in methods:
        logger.info("Construction des plongements pour la méthode=%s (%d documents lus depuis %s)", method, len(docs), cfg.path("parquet_dir"))
        if method == "lsa":
            model, emb = build_lsa(cfg, texts)
        elif method == "fasttext":
            model, emb = build_fasttext(cfg, tokens)
        elif method == "transformer":
            model, emb = build_transformer(cfg, raw_titles_abstracts)
        else:
            raise ValueError(f"Méthode inconnue : {method}")
        results[method] = embed_stats_dict(cfg, method, model, emb)
        logger.info("Statistiques %s : %s", method, results[method])
    return results


def stage_graph(cfg: Config, with_library: bool = True) -> dict:
    from src.graph.graph_builder import build_citation_graph
    from src.graph.pagerank_library import compare_pagerank, pagerank_networkx
    from src.graph.pagerank_scratch import global_pagerank

    graph = build_citation_graph(cfg)
    pr = global_pagerank(graph.adj, cfg)
    np_path = cfg.path("processed_dir") / "global_pagerank.npy"
    np.save(np_path, pr.ranks)
    write_json(
        {
            "alpha": pr.alpha,
            "iterations": pr.iterations,
            "converged": pr.converged,
            "l1_error": pr.final_l1_error,
            "elapsed_sec": pr.elapsed_sec,
            "dangling_nodes": pr.dangling_nodes,
            "sum": float(pr.ranks.sum()),
            "min": float(pr.ranks.min()),
            "max": float(pr.ranks.max()),
        },
        cfg.path("processed_dir") / "global_pagerank_report.json",
    )
    out = {
        "num_nodes": int(graph.num_nodes),
        "num_edges": int(graph.num_edges),
        "edges_source": str((cfg.path("parquet_dir") / "edges.parquet").resolve()),
        "pagerank_output": str(np_path.resolve()),
        "iterations": pr.iterations,
        "converged": pr.converged,
        "l1_error": pr.final_l1_error,
        "sec": pr.elapsed_sec,
    }
    if with_library:
        lib = pagerank_networkx(graph.src, graph.dst, graph.num_nodes, alpha=cfg.get("graph.alpha", 0.85))
        comp = compare_pagerank(pr.ranks, lib, pr.elapsed_sec)
        write_json(comp.__dict__, cfg.path("processed_dir") / "pagerank_comparison.json")
        out["library_comparison"] = comp.__dict__
    return out


def stage_graph_graphframes(cfg: Config, with_library: bool = True) -> dict:
    """Étape optionnelle ``graphframes`` : PageRank distribué GraphFrames comparé au from-scratch.

    Conserve ``pagerank_power_iteration`` et l'étape ``graph`` historiques sans y toucher ;
    lit ``edges.parquet`` de la configuration active et n'écrit que dans son ``processed_dir``.
    """
    from src.graph.pagerank_graphframes import run_graphframes_comparison

    return run_graphframes_comparison(cfg, with_networkx=with_library)


def _spark_tfidf_query_terms(query_model: SparkTfidfQueryModel, query: str, top_k: int = 5) -> list[str]:
    """Top termes TF-IDF Spark d'une requête brute via le modèle sauvegardé (aucune JVM)."""
    vec = query_model.vectorize_query(query)
    inverse = {idx: term for term, idx in query_model.vocabulary.items()}
    ordered = sorted(
        zip(vec.indices.tolist(), vec.data.tolist()),
        key=lambda pair: (-float(pair[1]), inverse[int(pair[0])]),
    )
    return [inverse[int(idx)] for idx, _ in ordered[:top_k]]


def stage_search(
    cfg: Config,
    method: str = "transformer",
    top_k: int = 10,
    max_queries: int | None = None,
) -> dict:
    """Exécuter une recherche hybride réelle sur les artefacts produits par le pipeline actif.

    Lit ``processed_documents.parquet``, ``textrank_keywords.parquet``, BM25, le graphe,
    PageRank et les plongements/index FAISS depuis les dossiers de ``cfg`` (``SEARCH_CONFIG``).
    En mode Spark, utilise également ``SparkTfidfQueryModel`` pour afficher les mots-clés
    TF-IDF Spark de chaque requête dans le fichier de résultats.
    """
    from src.ranking.search_engine import SearchEngine

    engine = SearchEngine(cfg)
    docs = engine.load_documents()
    tfidf_qm: SparkTfidfQueryModel | None = None
    tfidf_model_dir = cfg.path("models_dir") / "tfidf_spark"
    if spark_is_enabled(cfg):
        if not (tfidf_model_dir / MODEL_FILENAME).is_file():
            raise FileNotFoundError(
                f"Modèle TF-IDF Spark introuvable dans {tfidf_model_dir} : exécuter l'étape textmining "
                "en mode Spark avant search. Aucun repli sur un TF-IDF sklearn."
            )
        tfidf_qm = SparkTfidfQueryModel.from_directory(tfidf_model_dir, cfg=cfg)

    queries = cfg.load_queries()
    if max_queries is not None:
        queries = queries[: max(0, int(max_queries))]

    records = []
    flat_rows = []
    top1: dict[str, dict] = {}
    for q in queries:
        t0 = time.perf_counter()
        res = engine.hybrid_search(q["query"], method=method, rank_mode="global", top_k=top_k)
        elapsed_ms = round(1000.0 * (time.perf_counter() - t0), 3)
        top_rows = []
        for rank_idx, row in enumerate(res.to_dict("records"), start=1):
            item = {
                "rank": rank_idx,
                "node_id": int(row["node_id"]),
                "paper_id": str(row["paper_id"]),
                "title": str(row["title"]),
                "year": int(row["year"]),
                "final_score": round(float(row["final_score"]), 6),
                "semantic_similarity": round(float(row["semantic_similarity"]), 6),
                "bm25_score": round(float(row["bm25_score"]), 6),
                "pagerank_score": float(row["pagerank_score"]),
            }
            top_rows.append(item)
            flat_rows.append({"query_id": q["id"], "query": q["query"], **item})
        entry = {
            "query_id": q["id"],
            "query": q["query"],
            "category": q.get("category", ""),
            "latency_ms_first_run": elapsed_ms,
            "results": top_rows,
        }
        if tfidf_qm is not None:
            entry["tfidf_spark_keywords"] = _spark_tfidf_query_terms(tfidf_qm, q["query"], top_k=5)
        records.append(entry)
        if top_rows:
            top1[q["id"]] = {"node_id": top_rows[0]["node_id"], "title": top_rows[0]["title"]}

    out_dir = cfg.path("results_dir") / "tables"
    out_json = out_dir / f"search_results_{method}.json"
    write_json(
        {
            "method": method,
            "mode": cfg.mode,
            "spark_enabled": spark_is_enabled(cfg),
            "documents_source": str((cfg.path("parquet_dir") / "processed_documents.parquet").resolve()),
            "tfidf_spark_model_dir": str(tfidf_model_dir.resolve()) if tfidf_qm is not None else None,
            "queries": records,
        },
        out_json,
    )
    csv_path = out_dir / f"search_results_{method}.csv"
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
    logger.info("Recherche terminée : %d requêtes, méthode=%s, %d documents lus", len(queries), method, len(docs))
    return {
        "method": method,
        "queries_run": len(queries),
        "documents_loaded": int(len(docs)),
        "bm25_documents": int(engine.load_bm25().num_docs),
        "textrank_keywords_documents": int(len(engine.keywords)) if engine.keywords is not None else 0,
        "graph_num_nodes": int(engine.load_graph().num_nodes),
        "global_pagerank_length": int(len(engine.load_global_pagerank())),
        "tfidf_spark_model_used_for_query_keywords": tfidf_qm is not None,
        "results_json": str(out_json.resolve()),
        "results_csv": str(csv_path.resolve()),
        "top1_per_query": top1,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Exécuter les étapes du pipeline OGBN-Arxiv")
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--methods", nargs="+", default=["lsa", "fasttext", "transformer"])
    parser.add_argument("--no-library-pr", action="store_true", help="Ignorer la vérification croisée avec NetworkX (plus rapide)")
    parser.add_argument("--search-method", default="transformer", help="Plongement utilisé par l'étape search")
    parser.add_argument("--search-top-k", type=int, default=10, help="Nombre de résultats par requête pour search")
    parser.add_argument("--search-max-queries", type=int, default=None, help="Limiter le nombre de requêtes de search")
    args = parser.parse_args(argv)

    cfg = load_config(mode=args.mode)
    stages = list(ALL_STAGES) if args.stage == "all" else [args.stage]
    spark_enabled = spark_is_enabled(cfg)

    if spark_enabled:
        # Vérifications bloquantes AVANT cfg.ensure_dirs() et avant toute ouverture de fichier journal.
        try:
            ensure_spark_stage_paths_safe(cfg, stages)
            if set(stages) & {"preprocess", "textmining", "graphframes"}:
                java_home, java_line = resolve_java_home(dict(cfg.get("preprocessing.spark", {}) or {}))
                print(f"Java vérifié pour PySpark : {java_line} ({java_home})", flush=True)
        except (ValueError, SparkStartupError) as exc:
            print(f"ERREUR (aucun repli pandas effectué, aucun artefact dev modifié) : {exc}", file=sys.stderr, flush=True)
            return 1

    cfg.ensure_dirs()
    active_logger = configure_script_logging(cfg.path("logs_dir"), name="pipeline")
    active_logger.info("Configuration chargée : %s (mode=%s, spark=%s, SEARCH_CONFIG=%s)", cfg.config_path, cfg.mode, spark_enabled, cfg.path("parquet_dir"))

    current_stage = ""
    try:
        for stage in stages:
            current_stage = stage
            active_logger.info("=== ÉTAPE %s (mode=%s) ===", stage, cfg.mode)
            t0 = time.perf_counter()
            if stage == "download":
                paths = download_all(cfg)
                result = {k: str(v) for k, v in paths.items()}
            elif stage == "integrate":
                result = run_integration(cfg)
            elif stage == "preprocess":
                result = stage_preprocess(cfg)
            elif stage == "textmining":
                result = stage_textmining(cfg)
            elif stage == "embeddings":
                result = stage_embeddings(cfg, args.methods)
            elif stage == "graph":
                result = stage_graph(cfg, with_library=not args.no_library_pr)
            elif stage == "graphframes":
                result = stage_graph_graphframes(cfg, with_library=not args.no_library_pr)
            elif stage == "search":
                result = stage_search(
                    cfg,
                    method=args.search_method,
                    top_k=args.search_top_k,
                    max_queries=args.search_max_queries,
                )
            else:
                raise ValueError(f"Étape inconnue : {stage}")
            wall_sec = round(time.perf_counter() - t0, 3)
            active_logger.info("=== ÉTAPE %s TERMINÉE en %.3f s ===", stage, wall_sec)
            print(
                json.dumps(
                    {"stage": stage, "mode": cfg.mode, "spark_enabled": spark_enabled, "stage_wall_sec": wall_sec, "result": result},
                    indent=2,
                    default=str,
                    ensure_ascii=False,
                ),
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - remonter en code retour non nul, jamais de repli pandas
        active_logger.error("ÉCHEC de l'étape %s : %s: %s", current_stage, type(exc).__name__, exc)
        traceback.print_exc(file=sys.stderr)
        if spark_enabled:
            print(
                f"ERREUR : l'étape Spark « {current_stage} » a échoué ({type(exc).__name__} : {exc}). "
                "Aucun repli vers pandas n'a été effectué et aucun artefact dev du projet n'a été modifié.",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(f"ERREUR : échec de l'étape « {current_stage} » ({type(exc).__name__} : {exc}).", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
