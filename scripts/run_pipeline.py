"""Exécuteur reproductible du pipeline, étape par étape.

Exemples :
    python scripts/run_pipeline.py --mode dev --stage download
    python scripts/run_pipeline.py --mode dev --stage integrate
    python scripts/run_pipeline.py --mode dev --stage preprocess
    python scripts/run_pipeline.py --mode dev --stage textmining
    python scripts/run_pipeline.py --mode dev --stage embeddings
    python scripts/run_pipeline.py --mode dev --stage graph
    python scripts/run_pipeline.py --mode full --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch  # noqa: F401 - charger torch avant sklearn/nltk/OGB sous Windows (WinError 1114)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config, load_config
from src.data_ingestion.download_dataset import download_all
from src.data_ingestion.integrate_dataset import run_integration
from src.embeddings.fasttext_embeddings import build_fasttext
from src.embeddings.lsa import build_lsa
from src.embeddings.transformer_embeddings import build_transformer
from src.embeddings.vector_index import FaissIndex
from src.graph.graph_builder import build_citation_graph
from src.graph.pagerank_library import compare_pagerank, pagerank_networkx
from src.graph.pagerank_scratch import global_pagerank
from src.preprocessing.pipeline import preprocess_corpus
from src.text_mining.bm25 import build_bm25
from src.text_mining.textrank import extract_textrank_keywords
from src.text_mining.tfidf import build_tfidf
from src.utils.file_utils import read_parquet, write_json
from src.utils.logging_config import setup_logging

logger = setup_logging("pipeline", log_dir=PROJECT_ROOT / "results" / "logs")

STAGES = ("download", "integrate", "preprocess", "textmining", "embeddings", "graph", "all")


def embed_stats_dict(cfg: Config, method: str, model, embeddings) -> dict:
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
    }
    write_json(stats, cfg.path("results_dir") / "tables" / f"embedding_stats_{method}.json")
    return stats


def stage_textmining(cfg: Config) -> dict:
    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    tfidf = build_tfidf(cfg, docs["processed_text"].tolist())
    kw = tfidf.keywords_for_corpus(docs["processed_text"].tolist(), docs["node_id"].tolist(), top_k=5)
    from src.utils.file_utils import write_parquet
    write_parquet(kw, cfg.path("parquet_dir") / "tfidf_keywords.parquet")
    bm25 = build_bm25(cfg, docs["tokens"].tolist(), docs["node_id"].tolist())
    tr = extract_textrank_keywords(cfg, docs)
    return {
        "tfidf_vocab": len(tfidf.vocabulary),
        "bm25_vocab": len(bm25.vocab),
        "textrank_documents": len(tr),
    }


def stage_embeddings(cfg: Config, methods: list[str]) -> dict:
    docs = read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    texts = docs["processed_text"].tolist()
    raw_titles_abstracts = (docs["title"].fillna("") + ". " + docs["abstract"].fillna("")).tolist()
    tokens = docs["tokens"].tolist()
    results = {}
    for method in methods:
        logger.info("Construction des plongements pour la méthode=%s", method)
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
    graph = build_citation_graph(cfg)
    pr = global_pagerank(graph.adj, cfg)
    np_path = cfg.path("processed_dir") / "global_pagerank.npy"
    import numpy as np
    np.save(np_path, pr.ranks)
    from src.utils.file_utils import write_json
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
    out = {"iterations": pr.iterations, "converged": pr.converged, "l1_error": pr.final_l1_error, "sec": pr.elapsed_sec}
    if with_library:
        lib = pagerank_networkx(graph.src, graph.dst, graph.num_nodes, alpha=cfg.get("graph.alpha", 0.85))
        comp = compare_pagerank(pr.ranks, lib, pr.elapsed_sec)
        write_json(comp.__dict__, cfg.path("processed_dir") / "pagerank_comparison.json")
        out["library_comparison"] = comp.__dict__
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Exécuter les étapes du pipeline OGBN-Arxiv")
    parser.add_argument("--mode", choices=["dev", "full"], default=None)
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--methods", nargs="+", default=["lsa", "fasttext", "transformer"])
    parser.add_argument("--no-library-pr", action="store_true", help="Ignorer la vérification croisée avec NetworkX (plus rapide)")
    args = parser.parse_args()
    cfg = load_config(mode=args.mode)
    cfg.ensure_dirs()
    stages = STAGES[:-1] if args.stage == "all" else (args.stage,)
    for stage in stages:
        logger.info("=== ÉTAPE %s (mode=%s) ===", stage, cfg.mode)
        if stage == "download":
            paths = download_all(cfg)
            result = {k: str(v) for k, v in paths.items()}
        elif stage == "integrate":
            result = run_integration(cfg)
        elif stage == "preprocess":
            df = preprocess_corpus(cfg)
            result = {"processed_documents": len(df)}
        elif stage == "textmining":
            result = stage_textmining(cfg)
        elif stage == "embeddings":
            result = stage_embeddings(cfg, args.methods)
        elif stage == "graph":
            result = stage_graph(cfg, with_library=not args.no_library_pr)
        else:
            raise ValueError(stage)
        print(json.dumps({"stage": stage, "mode": cfg.mode, "result": result}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
