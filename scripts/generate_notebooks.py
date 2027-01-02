"""Génération des cinq carnets Jupyter académiques (code seul, sans sorties fictives).

Par défaut, ``python scripts/generate_notebooks.py`` régénère les cinq carnets.
On peut restreindre l'écriture à certains carnets en passant leurs noms de fichiers :
``python scripts/generate_notebooks.py 04_graph_pagerank.ipynb 05_experimental_results.ipynb``.
"""

from __future__ import annotations

import platform
import sys
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _md(source: str) -> tuple[str, str]:
    return ("md", textwrap.dedent(source).strip())


def _code(source: str) -> tuple[str, str]:
    return ("code", textwrap.dedent(source).strip() + "\n")


FULL_READONLY_BOOTSTRAP = '''import json
import sys
from pathlib import Path

# Correctif Windows : charger torch AVANT sklearn/nltk/OGB pour éviter WinError 1114 (c10.dll).
# Aucun masquage d'erreur : si torch ne charge pas, l'exception remonte immédiatement.
import torch  # noqa: F401

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Lecture exclusive des résultats réels du run `full` versionnés dans results/full/.
# On ne passe jamais par load_config() sur full.yaml : ses chemins pointent vers
# /kaggle/working/... (machine Kaggle Linux) et on ne veut ni lire ni créer de dossiers locaux.
FULL_ROOT = ROOT / "results" / "full"
TABLES_DIR = FULL_ROOT / "out" / "results" / "tables"
FIGURES_DIR = FULL_ROOT / "out" / "results" / "figures"
LOGS_DIR = FULL_ROOT / "out" / "results" / "logs"
PROCESSED_DIR = FULL_ROOT / "out" / "processed"

assert (FULL_ROOT / "full.yaml").is_file(), f"full.yaml introuvable dans {FULL_ROOT}"
assert TABLES_DIR.is_dir() and FIGURES_DIR.is_dir() and PROCESSED_DIR.is_dir(), (
    f"Résultats full incomplets sous {FULL_ROOT} : extraire results_full.zip puis graphframes_results.zip."
)


def read_json_file(path: Path):
    """Lire un JSON en UTF-8 depuis results/full (lecture seule)."""
    return json.loads(path.read_text(encoding="utf-8"))


print("Racine du projet :", ROOT)
print("Dossier lu en lecture seule :", FULL_ROOT)
'''


def new_notebook(
    title: str,
    intro: str,
    cells: list[tuple[str, str]],
    *,
    bootstrap_kind: str = "local",
) -> nbf.NotebookNode:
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
    if bootstrap_kind == "full_readonly":
        bootstrap = FULL_READONLY_BOOTSTRAP.strip()
    elif bootstrap_kind == "local":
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
    else:
        raise ValueError(f"Type de bootstrap inconnu : {bootstrap_kind!r}")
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
        "04 — Graphe de citations, PageRank from-scratch et GraphFrames (run full)",
        "Ce carnet présente les résultats réels du run **`full`** exécuté sur Kaggle sur le graphe officiel "
        "**OGBN-Arxiv** : **169 343 nœuds** et **1 166 243 arêtes de citation** (convention : l'arête "
        "`(src, dst)` signifie que `src` cite `dst`, le rang circulant de `src` vers `dst`).\n\n"
        "Toutes les lectures proviennent de **`results/full/` en lecture seule** (`out/processed/` pour les "
        "rapports du graphe, de PageRank et de GraphFrames ; `out/results/tables` et `out/results/figures` "
        "pour les expériences). Le paramétrage de `results/full/full.yaml` est lu par `yaml.safe_load` "
        "uniquement (ses chemins `/kaggle/working/...` ne sont jamais résolus ni créés localement).\n\n"
        "**Aucun recalcul local et aucune écriture** : on ne reconstruit ni le graphe CSR, ni les embeddings, "
        "ni l'indice FAISS, ni le PageRank personnalisé en direct. En effet, `results/full/` ne versionne ni "
        "`global_pagerank.npy`, ni les matrices d'embedding `.npy`, ni les index FAISS `full` (seuls les rapports "
        "JSON, CSV et PNG sont archivés). L'impact de PageRank sur le classement est donc illustré par les "
        "mesures réelles de l'expérience 2 en `full` ; pour un PageRank personnalisé interactif, voir la page "
        "4 de Streamlit (explicitement exécutée sur les artefacts `dev` locaux de 20 000 documents). "
        "Les artefacts `dev` locaux (`data/`, `models/`, `indexes/`, `results/tables`) ne sont ni lus ni modifiés.",
        [
            _md(r'''
            ## 1. Paramètres du run `full` et intégrité du graphe de citations

            On vérifie la configuration enregistrée lors de l'exécution `full` (Spark, graphe, index FAISS),
            le rapport d'intégrité des données (`dataset_report.json`) et les statistiques structurelles
            du graphe (`graph_stats.json`).
            '''),
            _code(r'''
            full_yaml = yaml.safe_load((FULL_ROOT / "full.yaml").read_text(encoding="utf-8"))
            spark_cfg = full_yaml["preprocessing"]["spark"]
            graph_cfg = full_yaml["graph"]
            faiss_cfg = full_yaml["faiss"]

            config_rows = [
                ("mode (full.yaml)", full_yaml.get("mode")),
                ("Spark activé", spark_cfg.get("enabled")),
                ("Spark master / partitions en entrée", f"{spark_cfg.get('master')} / {spark_cfg.get('input_partitions')}"),
                ("Spark driver_memory / max_result_size / shuffle_partitions", f"{spark_cfg.get('driver_memory')} / {spark_cfg.get('max_result_size')} / {spark_cfg.get('shuffle_partitions')}"),
                ("PageRank alpha / tol / max_iter", f"{graph_cfg.get('alpha')} / {graph_cfg.get('tol')} / {graph_cfg.get('max_iter')}"),
                ("Index FAISS en mode full", faiss_cfg.get("full_index_type")),
            ]
            display(pd.DataFrame(config_rows, columns=["Paramètre", "Valeur"]))

            ds_report = read_json_file(PROCESSED_DIR / "dataset_report.json")
            g_stats = read_json_file(PROCESSED_DIR / "graph_stats.json")

            integrity_rows = [
                ("Nœuds du graphe (num_nodes)", g_stats["num_nodes"]),
                ("Arêtes de citation (num_edges)", g_stats["num_edges"]),
                ("Nœuds pendants (degré sortant nul)", f"{g_stats['dangling_nodes']} ({g_stats['dangling_nodes'] / g_stats['num_nodes']:.2%})"),
                ("Degré entrant moyen (mean_in_degree)", round(g_stats["mean_in_degree"], 4)),
                ("Degré sortant moyen (mean_out_degree)", round(g_stats["mean_out_degree"], 4)),
                ("Degré entrant max / sortant max", f"{g_stats['max_in_degree']} / {g_stats['max_out_degree']}"),
                ("Boucles sur soi (self_loops)", g_stats["self_loops"]),
                ("Références invalides supprimées", g_stats["invalid_references_removed"]),
                ("Mémoire de la matrice CSR (Mo)", g_stats["csr_memory_mb"]),
                ("Documents appariés (dataset_report)", f"{ds_report['num_documents']} (mode {ds_report['mode']})"),
                ("Arêtes sélectionnées (selected_edge_count)", ds_report["selected_edge_count"]),
                ("paper_id textuels sans correspondance officielle (exclus)", ds_report["unmatched_text_paper_ids"]),
                ("Plage d'années de publication", ds_report["year_range"]),
            ]
            display(pd.DataFrame(integrity_rows, columns=["Indicateur", "Valeur (run full)"]))
            '''),
            _md(r'''
            ## 2. PageRank global from-scratch et comparaison indépendante avec NetworkX

            - `global_pagerank_report.json` : itérations de puissance creuses implémentées depuis zéro
              (`alpha = 0,85`, redistribution uniforme de la masse des nœuds pendants, critère d'arrêt
              sur la variation L1 `tol = 1e-6`).
            - `pagerank_comparison.json` : comparaison à `networkx.pagerank` produite par l'étape `graph`.
              Dans `stage_graph`, l'appel à `pagerank_networkx` utilise sa tolérance par défaut `tol = 1e-9`.
              Comme NetworkX 3.4.2 n'expose pas `pagerank_scipy`, `pagerank_networkx` retombe sur
              `nx.pagerank`, dont le critère d'arrêt est `erreur L1 par itération < N × tol` (soit
              `169 343 × 1e-9 ≈ 1,69·10⁻⁴` ici), et non `tol` seul.
            '''),
            _code(r'''
            pr_report = read_json_file(PROCESSED_DIR / "global_pagerank_report.json")
            pr_comp = read_json_file(PROCESSED_DIR / "pagerank_comparison.json")

            display(pd.DataFrame([
                ("alpha", pr_report["alpha"]),
                ("Itérations jusqu'à convergence", pr_report["iterations"]),
                ("Convergé (from-scratch)", pr_report["converged"]),
                ("Erreur L1 finale (variation d'itération)", pr_report["l1_error"]),
                ("Temps de calcul from-scratch (s)", round(pr_report["elapsed_sec"], 4)),
                ("Somme des rangs", pr_report["sum"]),
                ("Rang minimum / maximum", f"{pr_report['min']:.6e} / {pr_report['max']:.6e}"),
            ], columns=["Indicateur PageRank scratch", "Valeur"]))

            display(pd.DataFrame([{
                "Méthode bibliothèque": pr_comp["library_method"],
                "Écart L1 vs scratch": pr_comp["l1_difference"],
                "Écart L2": pr_comp["l2_difference"],
                "Écart max absolu": pr_comp["max_absolute_difference"],
                "Corrélation de Spearman": pr_comp["spearman_correlation"],
                "Top-10 commun": f"{pr_comp['top10_overlap']}/10",
                "Temps scratch (s)": round(pr_comp["scratch_time_sec"], 4),
                "Temps NetworkX (s)": round(pr_comp["library_time_sec"], 4),
            }]))
            display(Markdown("**Interprétation fournie par le rapport :** " + pr_comp["explanation"]))
            '''),
            _md(r'''
            ## 3. Courbes de convergence de PageRank selon α (expérience 4, run `full`)

            L'expérience 4 mesure la contraction de l'erreur L1 pour `α ∈ {0,5 ; 0,85 ; 0,95}` sur les
            169 343 nœuds et 1 166 243 arêtes (`tol = 1e-6`, `max_iter = 250`). Nous affichons le tableau
            récapitulatif CSV, un tracé direct des courbes L1 en échelle logarithmique depuis
            `exp4_l1_history.csv` (244 lignes), la figure officielle versionnée et l'analyse enregistrée.
            '''),
            _code(r'''
            exp4_summary = pd.read_csv(TABLES_DIR / "exp4_convergence_summary.csv")
            exp4_hist = pd.read_csv(TABLES_DIR / "exp4_l1_history.csv")
            exp4_json = read_json_file(TABLES_DIR / "exp4_convergence.json")

            print(f"exp4_l1_history.csv : {len(exp4_hist)} lignes, colonnes {list(exp4_hist.columns)}, tol = {exp4_json['tol']}, max_iter = {exp4_json['max_iter']}")
            display(exp4_summary)
            display(exp4_hist.groupby("alpha").tail(2).sort_values(["alpha", "iteration"]).reset_index(drop=True))

            fig, ax = plt.subplots(figsize=(8, 4.5))
            for alpha_val, group in exp4_hist.groupby("alpha"):
                ax.semilogy(group["iteration"], group["l1_error"], label=f"α = {alpha_val}", linewidth=1.8)
            ax.set_xlabel("Itération")
            ax.set_ylabel("Erreur L1 (variation entre deux itérations)")
            ax.set_title("Convergence de PageRank from-scratch — run full (169 343 nœuds, 1 166 243 arêtes)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            plt.show()

            display(Markdown("**Analyse enregistrée (`exp4_convergence.json`) :** " + exp4_json["analysis"]))
            display(Image(filename=str(FIGURES_DIR / "exp4_convergence_curves.png")))
            '''),
            _md(r'''
            ## 4. PageRank distribué GraphFrames natif (`GraphFrame.pageRank` → GraphX) sur `full`

            Les résultats GraphFrames proviennent du notebook Kaggle séparé `notebooks/kaggle_graphframes.ipynb`
            (étape optionnelle `--stage graphframes` sur Spark `local[4]`, hors pipeline `all`), puis ont été
            fusionnés dans `results/full/out/processed/`. On utilise ici l'implémentation officielle
            `GraphFrame.pageRank` d'GraphFrames `0.9.0-spark3.5`, qui délègue à GraphX
            (`org.apache.spark.graphx.lib.PageRank`).

            Points méthodologiques essentiels pour lire ces chiffres sans ambiguïté :
            - **`resetProbability = 1 - alpha = 0,15`** dans l'API GraphFrames (probabilité de retour / téléportation).
            - **Mode `max_iter`** : GraphX exécute exactement `maxIter = 100` pas et **ne renvoie aucun booléen
              de convergence** (`converged_reported_by_graphx = None`, `null` en JSON — aucune valeur inventée).
              Pour mesurer la qualité du vecteur obtenu, le pipeline calcule *après exécution* le résidu L1 de
              Google (`residual_l1_google_post_run`), comparé ici à `tol = 1e-6`.
            - **Somme brute = N** : `normalizeRankSum` (SPARK-18847) met la somme brute à `N = 169 343`
              avant la normalisation finale à 1 effectuée par le code du projet.
            '''),
            _code(r'''
            gf_report = read_json_file(PROCESSED_DIR / "graphframes_pagerank_report.json")
            gf_comp = read_json_file(PROCESSED_DIR / "graphframes_vs_scratch_pagerank.json")

            gf_info_rows = [
                ("Moteur", gf_report["engine"]),
                ("Version GraphFrames / artefact Maven", f"{gf_report['graphframes_version']} · {gf_report['graphframes_maven_artifact']}"),
                ("SHA-1 du jar / conformité Maven officielle", f"{gf_report['graphframes_jar_sha1']} / {gf_comp['graphframes_jar_sha1_matches_maven_official']}"),
                ("Version Spark", gf_report["spark_version"]),
                ("Mode GraphX / alpha / resetProbability", f"{gf_report['mode']} / {gf_report['alpha']} / {gf_report['reset_probability']:.2f}"),
                ("Itérations exécutées (max_iter)", f"{gf_report['iterations_executed']} (max_iter = {gf_report['max_iter']})"),
                ("converged_reported_by_graphx", gf_report["converged_reported_by_graphx"]),
                ("Résidu L1 Google post-run (< tol = 1e-6 ?)", f"{gf_report['residual_l1_google_post_run']:.6e} ({gf_report['residual_l1_lt_tol']})"),
                ("Somme brute avant normalisation", round(gf_report["raw_ranks_sum_before_normalization"], 3)),
                ("Somme après normalisation", gf_report["sum_after_normalization"]),
                ("Rang min / max (normalisés)", f"{gf_report['min']:.6e} / {gf_report['max']:.6e}"),
                ("Temps appel pageRank GraphFrames (s)", round(gf_report["elapsed_pagerank_call_sec"], 3)),
                ("Temps collecte + statistiques (s)", round(gf_report["elapsed_collect_and_stats_sec"], 3)),
                ("Temps total GraphFrames (s)", round(gf_report["elapsed_total_graphframes_sec"], 3)),
                ("global_pagerank.npy existant modifié ?", gf_report["global_pagerank_npy_modified"]),
            ]
            display(pd.DataFrame(gf_info_rows, columns=["Champ", "Valeur (run full)"]))

            display(pd.DataFrame([
                {
                    "Comparaison directe": "GraphFrames (100 iters) vs from-scratch config (57 iters, tol = 1e-6)",
                    "Écart L1": gf_comp["l1_difference"],
                    "Écart L2": gf_comp["l2_difference"],
                    "Écart max absolu": gf_comp["max_absolute_difference"],
                    "Corrélation de Spearman": gf_comp["spearman_correlation"],
                    "Top-10 commun": f"{gf_comp['top10_overlap']}/10",
                    "Top-100 commun": f"{gf_comp['top100_overlap']}/100",
                }
            ]))
            display(pd.DataFrame([
                ("Itérations from-scratch (configuration)", gf_comp["scratch_iterations"]),
                ("Convergence from-scratch déclarée", gf_comp["scratch_converged"]),
                ("Erreur L1 finale du from-scratch config", gf_comp["scratch_final_l1_error"]),
                ("Temps from-scratch config dans cette comparaison (s)", round(gf_comp["scratch_elapsed_sec"], 4)),
            ], columns=["Référence from-scratch (même session Spark/CPU)", "Valeur"]))
            '''),
            _md(r'''
            ### 4.1 Point fixe quasi-exact et traitement des nœuds pendants

            Pour distinguer l'erreur d'arrêt à `tol = 1e-6` du scratch de l'erreur propre aux 100 itérations
            GraphX, la comparaison calcule aussi une référence from-scratch quasi-exacte (`tol = 1e-10`,
            ici convergée en 113 itérations). Les nœuds pendants (10,30 % du graphe, aucune arête sortante)
            sont traités différemment *pendant* les itérations : le scratch redistribue leur masse uniformément
            (`s(t)·v`), tandis que GraphX ne leur fait émettre aucun message et ajoute à tous les sommets une
            téléportation constante `resetProbability = 0,15`.
            '''),
            _code(r'''
            quasi = gf_comp["vs_scratch_quasi_exact"]
            sc_vs_quasi = gf_comp["scratch_config_vs_scratch_quasi_exact"]

            display(pd.DataFrame([
                {
                    "Vecteur comparé à la référence quasi-exacte": f"GraphFrames (100 iters) → vs scratch tol = {quasi['reference_tol']}",
                    "Écart L1": quasi["l1_difference"],
                    "Écart L2": quasi["l2_difference"],
                    "Écart max absolu": quasi["max_absolute_difference"],
                    "Spearman": quasi["spearman_correlation"],
                },
                {
                    "Vecteur comparé à la référence quasi-exacte": f"From-scratch config (tol = 1e-6, {gf_comp['scratch_iterations']} iters) → même référence",
                    "Écart L1": sc_vs_quasi["l1_difference"],
                    "Écart L2": sc_vs_quasi["l2_difference"],
                    "Écart max absolu": sc_vs_quasi["max_absolute_difference"],
                    "Spearman": sc_vs_quasi["spearman_correlation"],
                },
            ]))

            print(f"Référence quasi-exacte : tol = {quasi['reference_tol']}, {quasi['reference_iterations']} itérations, convergée = {quasi['reference_converged']}, erreur L1 finale = {quasi['reference_final_l1_error']:.3e}")

            dead = gf_comp["dead_end_analysis"]
            display(pd.DataFrame([
                ("Nœuds pendants / fraction", f"{dead['dangling_nodes']} ({dead['dangling_fraction']:.4%})"),
                ("Masse cumulée des pendants (normalisée) — GraphFrames", dead["graphframes_dangling_mass_normalized"]),
                ("Masse cumulée des pendants (normalisée) — from-scratch", dead["scratch_dangling_mass_normalized"]),
                ("Masse cumulée non-pendants — GraphFrames", dead["graphframes_non_dangling_mass_normalized"]),
                ("Masse cumulée non-pendants — from-scratch", dead["scratch_non_dangling_mass_normalized"]),
                ("Rang moyen d'un nœud pendant — GraphFrames / scratch", f"{dead['graphframes_dangling_mean_rank']:.6e} / {dead['scratch_dangling_mean_rank']:.6e}"),
            ], columns=["Analyse des nœuds pendants", "Valeur"]))

            display(Markdown("**Note GraphX sur la convergence :** " + gf_comp["graphframes_converged_report_note"]))
            display(Markdown("**Gestion détaillée des nœuds pendants et téléportation :**\n\n" + gf_comp["dead_end_handling_explanation"]))
            '''),
            _md(r'''
            ### 4.2 Validation croisée NetworkX dans le run GraphFrames : pourquoi L1 ≈ 0,106 ici contre 6,52·10⁻⁴ à l'étape `graph` ?

            Les deux nombres sont exacts et ne se contredisent pas : **ils proviennent d'appels NetworkX avec
            des tolérances différentes** :
            - Dans `run_graphframes_comparison` (ci-dessous), NetworkX est appelé avec `tol = tol_val = 1e-6`
              et `max_iter = 100`. Or `nx.pagerank` s'arrête dès que la norme L1 de l'incrément d'une itération
              descend sous **`N × tol` = 169 343 × 10⁻⁶ ≈ 0,169** : ce seuil par pas est atteint très tôt, bien
              avant que le vecteur soit proche du point fixe à 10⁻⁶ près. Résultat : le vecteur NetworkX s'arrête
              à une distance L1 d'environ **0,106** à la fois de GraphFrames et du from-scratch (alors que ces
              deux derniers ne diffèrent que de `4,15·10⁻⁶`), avec une corrélation de Spearman élevée.
            - Dans l'étape `graph` (`pagerank_comparison.json`, section 2), `pagerank_networkx` est appelé avec
              son `tol` par défaut `1e-9` : le seuil d'arrêt devient `N × tol ≈ 1,69·10⁻⁴`, et l'écart L1 final
              est de `6,52·10⁻⁴`.
            '''),
            _code(r'''
            nx_cross = gf_comp["networkx_crosscheck"]
            display(pd.DataFrame([
                ("Méthode NetworkX utilisée", nx_cross["method"]),
                ("GraphFrames vs NetworkX : écart L1 / max absolu", f"{nx_cross['graphframes_vs_networkx_l1']:.6f} / {nx_cross['graphframes_vs_networkx_max_abs']:.6e}"),
                ("From-scratch vs NetworkX : écart L1 / max absolu", f"{nx_cross['scratch_vs_networkx_l1']:.6f} / {nx_cross['scratch_vs_networkx_max_abs']:.6e}"),
                ("GraphFrames vs NetworkX : Spearman", nx_cross["graphframes_vs_networkx_spearman"]),
                ("Temps NetworkX (s)", round(nx_cross["networkx_time_sec"], 3)),
                ("Seuil d'arrêt N × tol ici (tol = 1e-6)", f"{gf_report['num_nodes'] * gf_report['tol']:.6f}"),
                ("Seuil d'arrêt N × tol à l'étape graph (tol = 1e-9)", f"{gf_report['num_nodes'] * 1e-9:.6e} (L1 obtenu = {pr_comp['l1_difference']:.6e})"),
            ], columns=["Contrôle croisé NetworkX", "Valeur"]))
            '''),
            _md(r'''
            ## 5. Impact du PageRank sur le classement hybride (expérience 2 mesurée en `full`)

            Plutôt que de recalculer localement un PageRank personnalisé sur un sous-graphe `dev` (ce qui
            mélangerait les échelles), nous rapportons ici l'effet mesuré du PageRank global et personnalisé
            sur le classement complet `full` (méthode d'embedding `transformer`, 10 requêtes de référence) :
            - `A_semantic_only` : similarité sémantique seule ;
            - `B0_hybrid_no_pagerank` : sémantique + BM25 (`λ₃ = 0`) ;
            - `B_hybrid_global` : ajout du PageRank global ;
            - `C_hybrid_personalized` : ajout du PageRank personnalisé orienté par les germes sémantiques
              de la requête (son échelle absolue de PageRank n'est pas comparable directement à A/B).
            '''),
            _code(r'''
            exp2_df = pd.read_csv(TABLES_DIR / "exp2_summary.csv")
            exp2_json = read_json_file(TABLES_DIR / "exp2_pagerank_impact.json")

            display(exp2_df)
            display(pd.DataFrame([
                ("Méthode d'embedding / mode", f"{exp2_json['method']} / {exp2_json['mode']}"),
                ("Rang moyen dans A des résultats de B (`mean_rank_in_A_of_BC_results`)", exp2_json["mean_rank_in_A_of_BC_results"]["B_hybrid_global"]),
                ("Rang moyen dans A des résultats de C (`mean_rank_in_A_of_BC_results`)", exp2_json["mean_rank_in_A_of_BC_results"]["C_hybrid_personalized"]),
            ], columns=["Indicateur d'impact PageRank", "Valeur"]))

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(exp2_df["mode"], exp2_df["mean_in_degree"], color=["#4a5568", "#2b6cb0", "#dd6b20"])
            ax.set_ylabel("Degré entrant moyen des 10 premiers résultats (graphe full)")
            ax.set_title("Effet de l'autorité de graphe sur les résultats (expérience 2, run full)")
            ax.tick_params(axis="x", rotation=15)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            plt.show()

            display(Markdown("**Interprétation enregistrée :** " + exp2_json["interpretation"]))
            display(Image(filename=str(FIGURES_DIR / "exp2_authority_impact.png")))
            '''),
        ],
    ),
    "05_experimental_results.ipynb": (
        "05 — Résultats des quatre expériences obligatoires (run full)",
        "Ce carnet affiche **exclusivement** les résultats réels des quatre expériences obligatoires du run "
        "**`full`** exécuté sur Kaggle : **169 343 documents** appariés, **1 166 243 arêtes de citation** et "
        "index FAISS **`HNSW32`**. Tous les fichiers sont lus **en lecture seule** dans "
        "**`results/full/out/results/`** (`tables/`, `figures/`, `logs/`).\n\n"
        "Points de vigilance sur la provenance :\n"
        "- Les dossiers racine `results/tables/` et `results/figures/` contiennent les anciens résultats **`dev` "
        "(20 000 documents)** : ils ne sont **pas** utilisés ici.\n"
        "- GraphFrames n'a pas été exécuté dans le pipeline Kaggle principal mais dans un notebook séparé "
        "(`notebooks/kaggle_graphframes.ipynb`) : ses résultats `full` sont présentés au carnet **04** et dans "
        "`results/full/out/processed/`.\n"
        "- Comme indiqué dans la cellule d'en-tête de `notebooks/kaggle_full_run.ipynb`, la mesure de "
        "**couverture du titre** de l'expérience 3 a été corrigée après l'exécution sur Kaggle puis **recalculée "
        "dans `results/full/`** : nous lisons donc directement les fichiers versionnés de `results/full/` "
        "(CSV, JSON `summary` et figure), qui sont cohérents entre eux.",
        [
            _md(r'''
            ## 1. Cadre expérimental : paramètres `full`, temps des expériences et requêtes de référence

            Paramètres lus dans `results/full/full.yaml` par `yaml.safe_load` (jamais `load_config`, dont les
            chemins pointent vers `/kaggle/working/out/...` sur la machine Kaggle). Les temps de construction
            des embeddings ont été mesurés lors de l'étape `embeddings` du run `full` (GPU T4 sur Kaggle),
            tandis que `experiment_timings.json` donne les durées d'exécution du script `run_experiments.py`
            (lecture et benchmark sur les artefacts déjà construits).
            '''),
            _code(r'''
            full_yaml = yaml.safe_load((FULL_ROOT / "full.yaml").read_text(encoding="utf-8"))
            print("Index FAISS full :", full_yaml["faiss"]["full_index_type"], "| Spark :", full_yaml["preprocessing"]["spark"]["master"])
            print("Graph (alpha, tol) :", full_yaml["graph"]["alpha"], full_yaml["graph"]["tol"])
            print("Rapports JSON présents dans results/full/out/processed :", sorted(p.name for p in PROCESSED_DIR.glob("*.json")))

            timings = read_json_file(LOGS_DIR / "experiment_timings.json")
            display(pd.DataFrame([
                {"Expérience": k, "Intitulé": v["name"], "Durée du script d'expérience (s)": v["elapsed_sec"]}
                for k, v in timings.items()
            ]))

            exp1_json = read_json_file(TABLES_DIR / "exp1_embedding_benchmark.json")
            queries_df = pd.DataFrame(exp1_json["queries"])
            display(queries_df[["id", "category", "query"]])
            '''),
            _md(r'''
            ## 2. Expérience 1 — Comparaison des plongements (LSA, FastText, Sentence Transformers)

            Trois paradigmes de représentation denses sont comparés sur les **169 343 documents** du corpus `full` :
            - **LSA** : SVD tronquée sur la matrice TF-IDF (`d = 300`), entraînée sur le corpus ;
            - **FastText** : Word2Vec/FastText entraîné sur le corpus (`d = 300`) ;
            - **Transformer** : Sentence Transformers `sentence-transformers/all-MiniLM-L6-v2` pré-entraîné
              (`d = 384`, temps d'entraînement propre nul : seul l'encodage des 169 343 documents est mesuré).

            Les trois sont indexés avec FAISS `HNSW32` (graphe hiérarchique approché, `M = 32`,
            `efConstruction = 200`, `efSearch = 128` selon `full.yaml`). Les latences de requête correspondent
            à une requête dans l'index FAISS sur CPU (recherche approximative `HNSW32`, et non encodage complet
            de la requête pour le Transformer — voir les fichiers JSON de statistiques pour le détail exact des
            champs mesurés). La similarité top-10 entre familles est mesurée par indice de Jaccard moyen sur les
            10 requêtes de référence.
            '''),
            _code(r'''
            exp1_df = pd.read_csv(TABLES_DIR / "exp1_embedding_comparison.csv")
            exp1_overlap = pd.read_csv(TABLES_DIR / "exp1_top10_overlap.csv")

            display(exp1_df)

            stats_rows = []
            for method in ("lsa", "fasttext", "transformer"):
                s = read_json_file(TABLES_DIR / f"embedding_stats_{method}.json")
                stats_rows.append({
                    "Méthode": s["method"],
                    "Modèle": s["model_name"],
                    "Dimension": s["embedding_dim"],
                    "Nb documents": s["num_documents"],
                    "Taille matrice d'embeddings (Mo décimaux)": round(s["embedding_bytes"] / 1e6, 3),
                    "Taille fichier index FAISS (Mo décimaux)": round(s["index_bytes"] / 1e6, 3),
                    "Type d'index": s["index_type"],
                })
            display(pd.DataFrame(stats_rows))

            display(Markdown("#### Chevauchement moyen des Top-10 entre familles (indice de Jaccard sur 10 requêtes)"))
            display(exp1_overlap)
            '''),
            _md(r'''
            ### 2.1 Exemple qualitatif : les Top-10 renvoyés pour la première requête par chaque famille

            Un faible recouvrement Jaccard (`~0,09–0,12`) n'implique pas que les résultats sont incohérents :
            les trois espaces vectoriels capturent des voisinages différents (formes lexicales proches pour
            FastText, cooccurrences globales latentes pour LSA, contexte phrastique pour le Transformer), et
            chacun renvoie des articles différents sur 169 343. Nous affichons ci-dessous les Top-10 réels
            enregistrés dans `exp1_embedding_benchmark.json` pour la première requête, sans recharger les index FAISS.
            '''),
            _code(r'''
            q_first = exp1_json["queries"][0]
            print(f"{q_first['id']} ({q_first['category']}) : {q_first['query']}")

            top10_res = exp1_json["top10_results"]
            side_rows = []
            for r in range(10):
                row = {"Rang": r + 1}
                for method in ("lsa", "fasttext", "transformer"):
                    item = top10_res[method][q_first["id"]]
                    row[method] = f"{item['node_ids'][r]} (score {item['scores'][r]:.4f})"
                side_rows.append(row)
            display(pd.DataFrame(side_rows))

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(exp1_df["method"], exp1_df["avg_query_ms"], color=["#2b6cb0", "#38a169", "#dd6b20"])
            ax.set_yscale("log")
            ax.set_ylabel("Latence moyenne de requête FAISS (ms, échelle log)")
            ax.set_title("Latence de recherche dans l'index HNSW32 — run full (169 343 vecteurs)")
            ax.grid(axis="y", which="both", alpha=0.3)
            fig.tight_layout()
            plt.show()

            for fname, caption in [
                ("exp1_training_time.png", "Temps de construction (entraînement + encodage)"),
                ("exp1_query_latency.png", "Latence moyenne de requête dans l'index"),
                ("exp1_index_size.png", "Taille de l'index FAISS enregistré"),
            ]:
                display(Markdown(f"**Figure officielle `full` : {caption} (`{fname}`)**"))
                display(Image(filename=str(FIGURES_DIR / fname)))
            '''),
            _md(r'''
            ## 3. Expérience 2 — Impact de PageRank dans le classement hybride

            Trois modes de classement sont comparés avec le même embedding `transformer` sur les 10 requêtes :
            - `A_semantic_only` : similarité sémantique seule ;
            - `B0_hybrid_no_pagerank` : sémantique + BM25 (`λ₃ = 0`) ;
            - `B_hybrid_global` : ajout du PageRank global (autorité globale) ;
            - `C_hybrid_personalized` : ajout du PageRank personnalisé conditionné par la requête.

            **Attention à l'échelle de `mean_pagerank` en C** : comme expliqué dans l'interprétation officielle
            ci-dessous, le PageRank personnalisé concentre la téléportation sur le thème de la requête, si bien
            que ses valeurs absolues ne sont pas comparables numériquement à celles du PageRank global (A/B).
            C'est pourquoi le déplacement de rangs `mean_rank_in_A_of_BC_results` et le degré entrant moyen
            sont des indicateurs complémentaires.
            '''),
            _code(r'''
            exp2_df = pd.read_csv(TABLES_DIR / "exp2_summary.csv")
            exp2_top10_df = pd.read_csv(TABLES_DIR / "exp2_pagerank_impact_top10.csv")
            exp2_json = read_json_file(TABLES_DIR / "exp2_pagerank_impact.json")

            display(exp2_df)
            display(pd.DataFrame([
                {"Classement": k, "Rang moyen dans A de ses Top-10 (`mean_rank_in_A_of_BC_results`)": v}
                for k, v in exp2_json["mean_rank_in_A_of_BC_results"].items()
            ]))
            display(Markdown("**Interprétation officielle (`exp2_pagerank_impact.json`) :**\n\n" + exp2_json["interpretation"]))

            per_q = exp2_json["top10_per_query"]
            qid0 = exp1_json["queries"][0]["id"]
            q0_block = per_q[qid0]
            print(f"Exemple {qid0} : {q0_block['query']}")
            comp_rows = []
            for r in range(10):
                row = {"Rang": r + 1}
                for mode_key, short in [("A_semantic_only", "A (sémantique)"), ("B0_hybrid_no_pagerank", "B0 (sans PR)"), ("B_hybrid_global", "B (PR global)"), ("C_hybrid_personalized", "C (PPR requête)")]:
                    doc = q0_block[mode_key][r]
                    row[short] = f"{doc['node_id']} · deg {doc['in_degree']} · {str(doc['title'])[:42]}"
                comp_rows.append(row)
            display(pd.DataFrame(comp_rows))

            print(f"Tableau détaillé exp2_pagerank_impact_top10.csv : {exp2_top10_df.shape[0]} lignes × {exp2_top10_df.shape[1]} colonnes (30 premières lignes affichées)")
            display(exp2_top10_df.head(30))
            display(Image(filename=str(FIGURES_DIR / "exp2_authority_impact.png")))
            '''),
            _md(r'''
            ## 4. Expérience 3 — Extraction de mots-clés : TextRank contre TF-IDF (20 documents)

            **Protocole réellement exécuté (`src/evaluation/textrank_evaluation.py`)** : tirage aléatoire sans
            remise de **20 documents** parmi les 169 343 avec la graine `42` (`np.random.default_rng(42)`), puis
            comparaison des 5 premiers mots-clés TF-IDF (`tfidf_keywords`) et TextRank (`textrank_keywords`) :
            - `jaccard` : `|A ∩ B| / |A ∪ B|` sur ces listes de mots-clés ;
            - `tfidf_multiword` / `textrank_multiword` : nombre d'expressions contenant un espace parmi les 5 ;
            - `title_coverage` : **part des mots-clés uniques dont tous les mots normalisés** (nettoyage,
              suppression des mots vides, lemmatisation, longueur entre 2 et 40) **appartiennent à l'ensemble
              des mots normalisés du titre**. L'ordre et l'adjacence des mots dans le titre ne sont **pas**
              exigés (critère ensembliste, non correspondance exacte de sous-chaîne), et la règle est identique
              pour les unigrammes et les composés, pour TF-IDF comme pour TextRank. C'est cette métrique qui a
              été corrigée puis recalculée dans `results/full/` après l'exécution Kaggle.
            - Dans le CSV lu par `pandas.read_csv`, `textrank_pmi_phrases` apparaît comme `NaN` car toutes les
              chaînes sont vides (`""` dans le JSON, converties en `NaN` par défaut à la lecture CSV). Le
              compteur `documents_with_pmi_phrases` du JSON est calculé **en mémoire avant écriture du CSV**
              sur `(table["textrank_pmi_phrases"] != "").sum()`.
            '''),
            _code(r'''
            exp3_df = pd.read_csv(TABLES_DIR / "exp3_textrank_vs_tfidf.csv")
            exp3_json = read_json_file(TABLES_DIR / "exp3_textrank_evaluation.json")
            exp3_summary = exp3_json["summary"]

            print(f"exp3_textrank_vs_tfidf.csv : {exp3_df.shape[0]} lignes × {exp3_df.shape[1]} colonnes ; cases textrank_pmi_phrases non nulles en CSV : {exp3_df['textrank_pmi_phrases'].notna().sum()}")
            display(exp3_df)
            display(pd.Series(exp3_summary, name="Valeur (run full, n = 20)").to_frame())
            display(Image(filename=str(FIGURES_DIR / "exp3_multiword_comparison.png")))
            '''),
            _md(r'''
            ### 4.1 Diagnostic de `documents_with_pmi_phrases = 0` : résultat statistiquement attendu, pas un bug

            **Verdict : ce n'est ni un bug de code, ni un bug de Spark, ni une perte de colonne.**
            La colonne `textrank_pmi_phrases` mesure uniquement le nombre de phrases du document appartenant
            à deux **listes globales fixes** : les **300 bigrammes** et **300 trigrammes** de plus fort **PMI
            brut** sur tout le corpus (`nlargest(top_collocations=300, "pmi")` dans `extract_textrank_keywords`,
            avec `min_pmi_count = 5` et `min_trigram_count = 3`, identiques dans `configs/config.yaml` et
            `results/full/full.yaml`). Le test fait par `extract_pmi_phrases` est une simple appartenance par
            contiguïté exacte de fenêtres de 2 et 3 jetons dans ces deux ensembles.

            **Chaîne d'exécution vérifiée en `full` :**
            - Spark (`spark_pipeline.py`) écrit bien `bigrams_pmi.parquet` et `trigrams_pmi.parquet` dans le
              dossier Parquet avec une colonne `ngram` jointe par un espace (`concat_ws(" ")`), lisible directement
              par `pandas.read_parquet` (dossiers `part-*`), avec une formule PMI alignée sur celle du chemin local.
            - L'étape `textmining` arrête ensuite la JVM Spark puis calcule TextRank **localement en pandas**
              sur les `tokens` de `processed_documents.parquet` (donc Spark ne laisse pas la colonne TextRank vide).

            **Pourquoi 0 sur 20 documents en `full` est statistiquement normal :**
            1. **PMI brut sans pondération de fréquence = n-grammes ultra-rares.** Sur les tables `dev`
               disponibles localement (même code, mêmes paramètres), le top-300 bigrammes a un comptage
               **médian de 6** (min = 5, PMI minimum 9,267) et le top-300 trigrammes un comptage **médian de 3**
               (min = médian = 3, PMI minimum 18,013). Ce sont des micro-collocations très pointues, présentes
               dans une poignée d'articles seulement.
            2. **Couverture documentaire faible, déjà mesurée en `dev` :** l'union de ces 300 + 300 expressions
               ne touche que **1 929 documents sur 20 000 (9,64 %)** en `dev` (bigrammes seuls : 8,04 %,
               trigrammes seuls : 3,34 %). Pour un tel taux, la probabilité exacte (hypergéométrique, tirage sans
               remise) d'obtenir **0 document touché sur 20** est déjà de **13,14 %** en `dev` ! L'ancien run `dev`
               avait obtenu 2/20 (10 %), simple fluctuation d'échantillonnage du même ordre.
            3. **Effet de changement d'échelle `dev` → `full` (×8,47 documents) :** à budget fixé de 300 + 300
               places et seuils absolus de comptage figés (`count >= 5` et `count >= 3`, qui correspondent en
               `full` à des fréquences relatives 8,47 fois plus faibles), des dizaines de milliers de nouveaux
               n-grammes techniques passent le seuil minimal. La concurrence pour les 300 premières places PMI
               se durcit et sélectionne des collocations encore plus spécialisées et marginales au niveau de
               169 343 articles, ce qui réduit la fraction de documents touchés (de l'ordre de quelques pourcents).
            4. **Illustration directe sur un document présent dans les deux corpus :** parmi les 20 `node_id`
               tirés en `full`, **4 existent aussi dans le corpus local `dev`** (`165877`, `112751`, `34339`,
               `52274`). Trois avaient déjà `[]` en `dev`. Le quatrième (`node_id = 52274`) avait en `dev` deux
               expressions (`cram er-rao bind`, `cram er-rao`) uniquement parce que `cram er-rao` était **25ᵉ**
               du top-300 bigrammes `dev` (PMI 12,084, count 5) et `cram er-rao bind` **258ᵉ** du top-300
               trigrammes `dev` (PMI 18,37, count 3 — juste au-dessus du seuil minimal 3), alors que ses phrases
               substantielles comme `covariance matrix` (count 103, PMI 5,946) étaient au-delà du rang 3000.
               En `full`, ces deux expressions marginales sortent du top-300 global : absentes des ensembles
               de référence, elles ne sont plus comptées même si leurs jetons sont dans le document.
            5. **Cadre statistique et mécanismes distincts :** observer `0/20` est compatible au seuil de 95 %
               (borne supérieure de Clopper–Pearson `1 − 0,05^(1/20) ≈ 13,9 %`) avec n'importe quel taux réel
               inférieur à **13,9 %**. Par ailleurs, `mean_textrank_multiword = 2,4` montre que TextRank extrait
               bien des expressions multi-mots : cette fusion vient de `merge_compound_terms`
               (`textrank_merge_compounds = true`, `textrank_min_compound_count = 2`, score TextRank combiné à la
               fréquence), un mécanisme **indépendant** du filtre par top-300 PMI global.

            **Limite honnête de la preuve directe locale :** les tables Parquet `processed_documents.parquet`,
            `bigrams_pmi.parquet` et `trigrams_pmi.parquet` du run `full` ne sont pas archivées sur ce PC (seuls
            les CSV/JSON de synthèse sont versionnés dans `results/full`). On ne peut donc pas recalculer
            localement le taux exact de couverture des 169 343 documents ni vérifier les jetons des 16 `node_id`
            restants sans relancer un run `full` (non effectué). Pour augmenter ce nombre sans bug à corriger,
            il faudrait changer le **protocole** (top-N plus large, PMI pondéré par la fréquence ou `min_count`
            plus élevé, PPMI restreint au vocabulaire fréquent, ou échantillon d'évaluation plus grand), ce qui
            n'a volontairement pas été fait ici (`results/full` reste inchangé).
            '''),
            _code(r'''
            # Illustration chiffrée reproductible sur les tables PMI et mots-clés `dev` locales (lecture seule)
            # pour rendre tangible la rareté du top-300 PMI brut décrite ci-dessus.
            local_pmi_dir = ROOT / "data" / "parquet"
            bi_local = pd.read_parquet(local_pmi_dir / "bigrams_pmi.parquet")
            tri_local = pd.read_parquet(local_pmi_dir / "trigrams_pmi.parquet")
            top_bi_local = bi_local.nlargest(300, "pmi")
            top_tri_local = tri_local.nlargest(300, "pmi")

            display(pd.DataFrame([
                {
                    "Liste (mesurée localement sur les tables dev, mêmes paramètres)": "Top-300 bigrammes (count >= 5)",
                    "count min / médian / max": f"{int(top_bi_local['count'].min())} / {int(top_bi_local['count'].median())} / {int(top_bi_local['count'].max())}",
                    "PMI minimum du top-300": round(float(top_bi_local["pmi"].min()), 3),
                    "Exemples d'expressions": ", ".join(top_bi_local["ngram"].head(5)),
                },
                {
                    "Liste (mesurée localement sur les tables dev, mêmes paramètres)": "Top-300 trigrammes (count >= 3)",
                    "count min / médian / max": f"{int(top_tri_local['count'].min())} / {int(top_tri_local['count'].median())} / {int(top_tri_local['count'].max())}",
                    "PMI minimum du top-300": round(float(top_tri_local["pmi"].min()), 3),
                    "Exemples d'expressions": ", ".join(top_tri_local["ngram"].head(5)),
                },
            ]))
            '''),
            _md(r'''
            ## 5. Expérience 4 — Convergence de PageRank selon le facteur d'amortissement α

            Cette expérience est également détaillée dans le carnet 04 (section 3). Sur `full`
            (`169 343` nœuds, `1 166 243` arêtes, `tol = 1e-6`, `max_iter = 250`), passer de `α = 0,5` à
            `α = 0,85` puis `α = 0,95` multiplie le nombre d'itérations et le temps CPU (plus la probabilité
            de poursuivre une arête est grande, plus la matrice de transition est proche d'une permutation et
            plus le taux spectral de convergence ralentit), tandis que la somme des rangs reste égale à 1 et
            que les 17 440 nœuds pendants sont traités uniformément.
            '''),
            _code(r'''
            exp4_summary = pd.read_csv(TABLES_DIR / "exp4_convergence_summary.csv")
            exp4_hist = pd.read_csv(TABLES_DIR / "exp4_l1_history.csv")
            exp4_json = read_json_file(TABLES_DIR / "exp4_convergence.json")

            display(exp4_summary)
            display(Markdown("**Analyse officielle :** " + exp4_json["analysis"]))
            print(f"Historique L1 complet : {len(exp4_hist)} lignes (extrait des 8 premières lignes ci-dessous)")
            display(exp4_hist.head(8))
            display(Image(filename=str(FIGURES_DIR / "exp4_convergence_curves.png")))
            '''),
        ],
    ),
}


FULL_READONLY_NOTEBOOKS = {
    "04_graph_pagerank.ipynb",
    "05_experimental_results.ipynb",
}


def build_notebook(name: str) -> nbf.NotebookNode:
    """Construire un carnet par son nom de fichier sans l'écrire sur disque."""
    if name not in NOTEBOOKS:
        raise KeyError(f"Carnet inconnu dans NOTEBOOKS : {name!r}")
    title, intro, cells = NOTEBOOKS[name]
    kind = "full_readonly" if name in FULL_READONLY_NOTEBOOKS else "local"
    return new_notebook(title, intro, cells, bootstrap_kind=kind)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    unknown = [name for name in args if name not in NOTEBOOKS]
    if unknown:
        raise SystemExit(f"Noms de carnets inconnus : {unknown}. Valeurs possibles : {sorted(NOTEBOOKS)}")
    selected = args or list(NOTEBOOKS.keys())
    out_dir = ROOT / "notebooks"
    out_dir.mkdir(exist_ok=True)
    for name in selected:
        nb = build_notebook(name)
        nbf.write(nb, out_dir / name)
        print("Carnet écrit :", out_dir / name)


if __name__ == "__main__":
    main()
