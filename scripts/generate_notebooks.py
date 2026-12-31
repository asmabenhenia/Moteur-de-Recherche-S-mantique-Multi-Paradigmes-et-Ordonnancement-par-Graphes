"""Génération des cinq carnets Jupyter académiques (code seul, sans sorties fictives)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def new_notebook(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": platform.python_version(),
    }
    bootstrap = (
        "import sys\n"
        "# Correctif Windows : charger torch AVANT sklearn/nltk/OGB pour éviter WinError 1114 (c10.dll).\n"
        "# Aucun masquage d'erreur : si torch ne charge pas, l'exception remonte immédiatement.\n"
        "import torch  # noqa: F401\n"
        "from pathlib import Path\n"
        "ROOT = Path.cwd()\n"
        "if ROOT.name == 'notebooks':\n"
        "    ROOT = ROOT.parent\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n"
        "\n"
        "from src.config import load_config\n"
        "cfg = load_config()\n"
        "print('Mode actif :', cfg.mode)"
    )
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}"), nbf.v4.new_code_cell(bootstrap)]
    for kind, source in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source))
    return nb


NOTEBOOKS = {
    "01_dataset_exploration.ipynb": (
        "01 — Exploration du jeu de données OGBN-Arxiv",
        "Examen du graphe officiel, du fichier TSV titres/résumés, de la correspondance explicite "
        "`paper_id → node_id` et du rapport d'intégrité des données.",
        [
            ("md", "## 1. Rapport d'intégrité et correspondance des identifiants"),
            ("code", "from src.utils.file_utils import read_json, read_parquet\nreport = read_json(cfg.path('dataset_report'))\nprint({k: v for k, v in report.items() if k not in {'dataset_file_sizes', 'notes'}})\nprint('\\n'.join(report['notes']))\nmapping = read_parquet(cfg.path('parquet_dir') / 'node_mapping.parquet')\nprint(mapping.head())"),
            ("md", "## 2. Corpus documentaire et années de publication"),
            ("code", "docs = read_parquet(cfg.path('parquet_dir') / 'documents.parquet')\nprint(docs.shape)\nprint(docs[['node_id', 'paper_id', 'title', 'year', 'split']].head())\nprint(docs['year'].describe())\nprint('Titres manquants :', (docs['title'].str.strip() == '').sum(), 'Résumés manquants :', (docs['abstract'].str.strip() == '').sum())"),
            ("md", "## 3. Statistiques du graphe de citations et vérification de l'orientation des arêtes"),
            ("code", "import numpy as np\nfrom src.utils.file_utils import read_json\nedges = read_parquet(cfg.path('parquet_dir') / 'edges.parquet')\nyears = np.load(cfg.path('processed_dir') / 'node_years.npy')\nsrc_year, dst_year = years[edges['src']], years[edges['dst']]\nprint('Proportion année(src) >= année(dst) :', (src_year >= dst_year).mean())\nprint(read_json(cfg.path('processed_dir') / 'graph_stats.json'))"),
        ],
    ),
    "02_text_mining.ipynb": (
        "02 — Text Mining : PMI, TF-IDF, BM25 et TextRank",
        "Exécution du prétraitement, examen des collocations PMI et comparaison des mots-clés "
        "extraits par TF-IDF et TextRank.",
        [
            ("md", "## 1. Chaîne de prétraitement (nettoyage, tokenisation, lemmatisation, n-grammes, PMI)"),
            ("code", "from src.preprocessing.pipeline import preprocess_corpus\nprocessed = preprocess_corpus(cfg)\nprint(processed[['node_id', 'title', 'processed_text', 'token_count']].head())"),
            ("md", "## 2. Collocations au PMI le plus élevé"),
            ("code", "from src.utils.file_utils import read_parquet\nprint(read_parquet(cfg.path('parquet_dir') / 'bigrams_pmi.parquet').head(15))\nprint(read_parquet(cfg.path('parquet_dir') / 'trigrams_pmi.parquet').head(10))"),
            ("md", "## 3. Recherche BM25"),
            ("code", "from src.text_mining.bm25 import BM25\nbm25 = BM25(k1=cfg.get('bm25.k1'), b=cfg.get('bm25.b')).fit(processed['tokens'].tolist(), processed['node_id'].tolist())\nq = 'graph neural network message passing'\nprint(bm25.search(q, top_k=10))"),
            ("md", "## 4. Comparaison des mots-clés : TextRank contre TF-IDF"),
            ("code", "from src.text_mining.textrank import TextRank\nfrom src.text_mining.tfidf import TfidfModel\ntfidf_model = TfidfModel(cfg)\ntfidf_model.fit_transform(processed['processed_text'].tolist())\nranker = TextRank(window_size=cfg.get('preprocessing.window_size'))\nfor i in range(3):\n    toks = processed['tokens'].iloc[i]\n    print('Titre :', processed['title'].iloc[i])\n    print('  TF-IDF :', tfidf_model.top_keywords(processed['processed_text'].iloc[i], 5))\n    print('  TextRank :', ranker.keywords(toks, 5))"),
        ],
    ),
    "03_embedding_comparison.ipynb": (
        "03 — Comparaison des plongements multi-paradigmes",
        "Encodage du même corpus avec LSA, FastText et Sentence Transformers, puis comparaison "
        "des résultats de recherche obtenus avec FAISS.",
        [
            ("md", "## 1. Chargement des plongements et statistiques d'exécution"),
            ("code", "import numpy as np\nfrom src.utils.file_utils import read_json\nfor method in ('lsa', 'fasttext', 'transformer'):\n    path = cfg.path('models_dir') / method / f'{method}_embeddings.npy'\n    if path.exists():\n        emb = np.load(path, mmap_mode='r')\n        print(method, emb.shape, read_json(cfg.path('results_dir') / 'tables' / f'embedding_stats_{method}.json'))\n    else:\n        print(method, 'non construit -> exécuter scripts/run_pipeline.py --stage embeddings')"),
            ("md", "## 2. Interrogation des trois index FAISS avec les dix requêtes de référence"),
            ("code", "from src.ranking.search_engine import SearchEngine\nengine = SearchEngine(cfg)\nqueries = cfg.load_queries()\nfor method in ('lsa', 'fasttext', 'transformer'):\n    try:\n        ids, sims = engine.semantic_candidates(queries[0]['query'], method, top_k=5)\n        print(method, queries[0]['query'], list(zip(ids.tolist(), np.round(sims, 4).tolist())))\n    except FileNotFoundError as exc:\n        print(method, 'indisponible :', exc)"),
            ("md", "## 3. Tableaux et graphiques du benchmark (si les expériences ont été exécutées)"),
            ("code", "import pandas as pd\npath = cfg.path('tables_dir') / 'exp1_embedding_comparison.csv'\nprint(pd.read_csv(path) if path.exists() else \"L'expérience 1 n'a pas encore été exécutée.\")"),
        ],
    ),
    "04_graph_pagerank.ipynb": (
        "04 — Graphe de citations, PageRank et PageRank personnalisé",
        "Itérations de puissance creuses depuis zéro, comparaison indépendante avec NetworkX "
        "et PageRank personnalisé dépendant de la requête.",
        [
            ("md", "## 1. Construction du graphe de citations dirigé creux"),
            ("code", "from src.graph.graph_builder import build_citation_graph\ngraph = build_citation_graph(cfg)\nprint('nœuds :', graph.num_nodes, 'arêtes :', graph.num_edges, 'nœuds pendants :', (graph.out_degrees == 0).sum())"),
            ("md", "## 2. PageRank global depuis zéro contre NetworkX"),
            ("code", "from src.graph.pagerank_scratch import global_pagerank\nfrom src.graph.pagerank_library import pagerank_networkx, compare_pagerank\npr = global_pagerank(graph.adj, cfg)\nlib = pagerank_networkx(graph.src, graph.dst, graph.num_nodes)\ncomp = compare_pagerank(pr.ranks, lib, pr.elapsed_sec)\nprint('somme :', pr.ranks.sum(), 'itérations :', pr.iterations, 'erreur L1 :', pr.final_l1_error)\nprint(comp)"),
            ("md", "## 3. Courbes de convergence selon le facteur d'amortissement"),
            ("code", "from src.evaluation.convergence_analysis import run_convergence_analysis\nconv = run_convergence_analysis(cfg)\nprint(conv['summary'])"),
            ("md", "## 4. PageRank personnalisé à partir du Top-K sémantique"),
            ("code", "from src.ranking.search_engine import SearchEngine\nengine = SearchEngine(cfg)\nq = 'graph neural networks'\nseeds, sims = engine.semantic_candidates(q, 'transformer', top_k=20)\nfrom src.graph.personalized_pagerank import personalized_pagerank\nppr = personalized_pagerank(graph.adj, seeds.tolist(), global_ranks=pr.ranks)\nprint('graines :', seeds[:5].tolist(), 'Spearman vs global :', ppr.global_spearman)"),
        ],
    ),
    "05_experimental_results.ipynb": (
        "05 — Résultats des expériences obligatoires",
        "Affiche uniquement les résultats réels produits par `scripts/run_experiments.py`.",
        [
            ("md", "## 1. Expérience 1 — Comparaison des plongements"),
            ("code", "import pandas as pd\ntables = cfg.path('tables_dir')\nfor name in ['exp1_embedding_comparison.csv', 'exp1_top10_overlap.csv', 'exp2_summary.csv', 'exp3_textrank_vs_tfidf.csv', 'exp4_convergence_summary.csv', 'exp4_l1_history.csv']:\n    p = tables / name\n    print('\\n===', name, '===')\n    print(pd.read_csv(p).head(20) if p.exists() else 'NON EXÉCUTÉ : lancer scripts/run_experiments.py')"),
            ("md", "## 2. Figures générées à partir d'exécutions réelles"),
            ("code", "from IPython.display import display\nfrom PIL import Image\nfor name in ['exp1_training_time.png', 'exp1_query_latency.png', 'exp1_index_size.png', 'exp2_authority_impact.png', 'exp3_multiword_comparison.png', 'exp4_convergence_curves.png']:\n    p = cfg.path('figures_dir') / name\n    if p.exists():\n        print(name)\n        display(Image.open(p))\n    else:\n        print(name, 'NON EXÉCUTÉ')"),
        ],
    ),
}


def main() -> None:
    out_dir = ROOT / "notebooks"
    out_dir.mkdir(exist_ok=True)
    for name, (title, intro, cells) in NOTEBOOKS.items():
        nb = new_notebook(title, intro, cells)
        nbf.write(nb, out_dir / name)
        print("Carnet écrit :", out_dir / name)


if __name__ == "__main__":
    main()
