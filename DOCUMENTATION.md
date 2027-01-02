# Moteur de Recherche Sémantique « Semantic Scholar Search Engine »

### Moteur de recherche sémantique multi-paradigmes et ordonnancement par graphes sur OGBN-Arxiv

**Projet académique de 2e année Data Science — Unité « Big Data Mining »**  
Langue du projet et de la documentation : **français**.

---

## Résultats sur le corpus complet

Exécution sur Kaggle : **169 343 documents** et **1 166 243 citations**. Résultats dans `results/full/`.

- PageRank « from scratch » (α = 0,85) : convergence en 57 itérations.
- PageRank distribué (GraphFrames) : même top 10 et top 100, écart L1 d'environ 4,2 × 10⁻⁶.
- Expérience 3, couverture du titre : TF-IDF 0,50 contre TextRank 0,38 ; termes composés par document : 2,85 contre 2,4.

Reproduction : `notebooks/kaggle_full_run.ipynb` (pipeline et expériences, GPU) puis `notebooks/kaggle_graphframes.ipynb` (PageRank distribué, sans GPU). Activer Internet sur Kaggle.

Limites connues :

- NetworkX s'arrête au seuil N × tol : son écart avec les autres PageRank (environ 0,1) ne mesure pas une erreur de GraphFrames.
- Les « phrases PMI » de l'expérience 3 sont souvent vides : elles sont limitées aux 300 collocations de plus fort PMI, une liste très restreinte.
- L'application interactive utilise les données locales de développement ; les pages de résultats lisent `results/full/`.

## 1. Présentation du projet

Ce projet propose un **moteur de recherche scientifique reproductible** opérant sur le graphe de citations officiel **OGBN-Arxiv** et sur les titres/résumés bruts des articles. Il combine trois paradigmes de recherche d'information complémentaires :

1. **Text Mining** : prétraitement distribué PySpark (strict, sans repli silencieux vers pandas quand Spark est demandé, avec chemin local pandas explicite conservé par défaut), collocations PMI, TF-IDF, BM25 implémenté depuis zéro et extraction de mots-clés par TextRank depuis zéro ;
2. **Plongements denses multi-paradigmes** : LSA (SVD tronquée, `d = 300`), FastText entraîné sur le corpus scientifique (`d = 300`) et Sentence Transformers (`all-MiniLM-L6-v2`, `d = 384`), indexés avec FAISS ;
3. **Mining de graphes et classement hybride** : PageRank global depuis zéro, comparaison indépendante avec NetworkX, PageRank personnalisé dépendant de la requête et formule hybride calibrée.

L'ensemble des résultats est produit par des exécutions réelles et stocké dans `results/tables/` et `results/figures/`. L'interface Streamlit n'affiche **aucune valeur ni aucun graphique fictif** : lorsqu'un artefact n'a pas été généré, un message explicite l'indique.

---

## 2. Contexte et problématique

Les archives scientifiques (arXiv, MAG) croissent à un rythme soutenu. Une recherche purement lexicale (TF-IDF, BM25) souffre de trois limites majeures :

- **Synonymie** : « *word representations* », « *language models* » et « *embeddings* » désignent des concepts voisins sans partager tous leurs termes ;
- **Vocabulaire technique rare** : les termes spécialisés (« *heteroscedastic* », « *polyharmonic spline* ») sont mal couverts par des modèles génériques ;
- **Ambiguïté** : un terme comme « *attention* » ou « *transformer* » recouvre plusieurs communautés scientifiques.

À l'inverse, les modèles sémantiques denses captent la proximité sémantique mais ignorent la **structure de citations** : un article fortement cité par la communauté ne bénéficie d'aucun signal d'autorité.

**Problématique :** comment combiner similarity sémantique dense, appariement lexical exact et autorité du graphe de citations pour améliorer le classement des articles scientifiques, tout en conservant un pipeline reproductible et évaluable sur machine standard ?

---

## 3. Objectifs du projet

- Acquérir et intègrer le jeu de données officiel **OGBN-Arxiv** avec une **correspondance explicite** `paper_id → node_id` (sans jamais supprimer silencieusement les documents non appariés).
- Construire un pipeline de prétraitement et de Text Mining complet : nettoyage, tokenisation, stop-words, lemmatisation, n-grammes, PMI/PPMI, TF-IDF, BM25 depuis zéro, TextRank depuis zéro.
- Entraîner et comparer **trois familles de plongements** (LSA, FastText, Sentence Transformers) avec indexation FAISS (`Flat`, `HNSW32`, `IVFPQ`).
- Implémenter **PageRank depuis zéro** (dangling nodes, spider traps, historique d'erreur L1), le comparer à NetworkX et construire un **PageRank personnalisé** réellement conditionné par la requête.
- Implémenter la formule de classement hybride du professeur avec calibrage documenté et protection contre `log(0)`.
- Réaliser **quatre expériences obligatoires** avec tableaux et graphiques issus d'exécutions réelles.
- Fournir une **interface Streamlit en français** à six écrans et un plan de rapport académique en français.

---

## 4. Description du jeu de données OGBN-Arxiv

| Source officielle | Adresse |
|---|---|
| Graphe (`arxiv.zip`) | https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip |
| Titres et résumés (`titleabs.tsv.gz`) | https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz |
| Documentation OGB | https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv |

**Caractéristiques vérifiées :**

- **169 343** nœuds (articles) et **1 166 243** arêtes dirigées de citation ;
- **169 343** identifiants d'articles correctement appariés aux nœuds du graphe (100 % des nœuds, soit bien plus que le seuil minimal de 100 000) ;
- **10 376** identifiants présents dans `titleabs.tsv.gz` sans équivalent dans le graphe OGB : ils sont **signalés** dans `dataset_report.json` et exclus explicitement, jamais ignorés silencieusement ;
- **0** titre manquant, **0** résumé manquant, **0** référence de graphe invalide ;
- Caractéristiques de nœuds 128-D, année de publication (1990–2020), 40 catégories arXiv, split temporel `train` / `valid` / `test`.

**Procédure de correspondance des identifiants (point critique) :** l'ordre des lignes de `titleabs.tsv.gz` ne correspond **pas** aux indices des nœuds. L'intégration utilise donc le fichier officiel `arxiv/mapping/nodeidx2paperid.csv.gz` (colonnes `node idx`, `paper id`, identifiants Microsoft Academic Graph) :

1. `src/data_ingestion/load_graph.py` analyse ce fichier et vérifie l'unicité de `node_id` et `paper_id` ;
2. `src/data_ingestion/load_text.py` lit `titleabs.tsv.gz`, qui est une **archive TAR compressée par gzip** contenant `titleabs.tsv` (trois colonnes séparées par tabulation, sans en-tête ; les octets NUL occasionnels dans les résumés sont remplacés par des espaces et comptabilisés) ;
3. `src/data_ingestion/integrate_dataset.py` réalise une jointure `one_to_one` validée sur `paper_id` ;
4. `src/data_ingestion/validate_dataset.py` produit `data/processed/dataset_report.json` avec tous les comptages, tailles de fichiers et contrôles d'intégrité.

**Orientation des arêtes (vérifiée empiriquement) :** une arête `(src, dst)` signifie que `src` cite `dst` ; 98,05 % des arêtes vérifient `année(src) ≥ année(dst)` (moyenne 2017,58 contre 2015,02). Le rang circule donc des articles citants vers les articles cités.

---

## 5. Architecture générale du système

```mermaid
flowchart TD
    A[Archives officielles SNAP / OGB<br/>arxiv.zip + titleabs.tsv.gz] --> B[download_dataset.py<br/>téléchargement reprenable + contrôle CRC]
    B --> C[load_graph.py + load_text.py<br/>jointure explicite paper_id → node_id]
    C --> D[data/parquet/*.parquet<br/>documents, edges, corpus prétraité, collocations]
    C --> E[data/processed/dataset_report.json]
    D --> F[Text Mining<br/>PMI · TF-IDF · BM25 · TextRank]
    D --> G[Plongements<br/>LSA · FastText · Sentence Transformers]
    G --> H[Indexes FAISS + node_ids.npy]
    D --> I[Graphe CSR dirigé]
    I --> J[PageRank depuis zéro / NetworkX / PageRank personnalisé]
    F --> K[Classement hybride calibré<br/>formule du professeur]
    H --> K
    J --> K
    K --> L[Interface Streamlit + 4 expériences]
```

**Deux modes d'exécution :**

| Mode | Corpus | Index FAISS | Usage |
|---|---|---|---|
| `dev` | Sous-ensemble déterministe de **20 000** documents + graphe de citations complet (`dev.subsample_edges: false`) | `Flat` (exact) | Débogage, tests, expériences rapides |
| `full` | Intégralité du corpus apparié (**169 343** documents, 1 166 243 arêtes) | `HNSW32` ou `IVFPQ` | Exécution à grande échelle |

À ce stade, **tous les artefacts générés et toutes les expériences exécutées concernent le mode `dev`** ; le mode `full` est configuré et le corpus complet a été validé lors de l'intégration (`dataset_report.json`), mais le pipeline aval complet en mode `full` n'a pas été exécuté (coût CPU de l'encodage Transformer sur 169 343 articles).

---

## 6. Architecture détaillée des modules

```
src/
├── config.py                    # Chargement YAML, chemins, modes dev/full
├── data_ingestion/              # download_dataset, load_graph, load_text, integrate_dataset, validate_dataset
├── preprocessing/               # text_cleaning, tokenization, stopwords, lemmatization, collocations, pipeline
├── text_mining/                 # tfidf, bm25, textrank (fusion de termes composés adjacents incluse), spark_tfidf
├── embeddings/                  # lsa, fasttext_embeddings, transformer_embeddings, vector_index
├── graph/                       # graph_builder, pagerank_scratch, pagerank_library, pagerank_graphframes, personalized_pagerank
├── ranking/                     # score_normalization, hybrid_ranking, search_engine
├── evaluation/                  # 4 expériences obligatoires
└── utils/                       # logging_config, file_utils, torch_compat

app/                             # streamlit_app.py, pages/1..5_*.py, components/
scripts/                         # setup_environment, run_pipeline, run_experiments, validate_project, generate_notebooks
configs/                         # config.yaml, queries.json
notebooks/                       # 5 carnets Jupyter (code + commentaires en français)
tests/                           # Tests unitaires et d'intégration (voir section 18 pour le décompte réel exécuté)
results/                         # tables/, figures/, logs/
data/                            # raw/, processed/, parquet/
models/                          # tfidf, bm25, lsa, fasttext, transformer
indexes/                         # lsa, fasttext, transformer
```

---

## 7. Technologies et bibliothèques utilisées

| Domaine | Bibliothèques (versions vérifiées) |
|---|---|
| Langage et environnement | Python 3.10.11 (Windows 10 64 bits), `PyYAML 6.0.3`, `requests 2.33.0` |
| Données et calcul scientifique | `numpy 1.26.4`, `pandas 2.2.2`, `scipy 1.13.1`, `scikit-learn 1.5.0`, `pyarrow 25.0.1` |
| Acquisition OGB / graphe | `ogb 1.3.6`, `torch 2.14.1` (CPU), `networkx 3.4.2` |
| Prétraitement distribué | `pyspark 3.5.3`, `nltk 3.10.4`, `gensim 4.3.3` |
| PageRank distribué (optionnel, Step C) | GraphFrames `io.graphframes:graphframes-spark3_2.12:0.9.0-spark3.5` (jar JVM officiel Maven Central + bindings Python officiels du tag GitHub `v0.9.0`, fournis **hors dépôt** après accord explicite, jamais installés via `pip` ni téléchargés automatiquement) |
| Plongements et indexation | `sentence-transformers 5.3.0`, `transformers 5.3.0`, `faiss-cpu 1.13.2` |
| Application et visualisation | `streamlit 1.65.0`, `matplotlib 3.8.3`, `seaborn 0.13.2`, `jupyter 1.1.1`, `pytest 9.2.0` |

---

## 8. Installation et configuration de l'environnement

Environnement vérifié : **Windows 10 64 bits**, **Python 3.10.11**, **8 Go de RAM**, PyTorch CPU. Python 3.11 est compatible ; Python 3.14 est déconseillé (disponibilité des roues binaires).

```powershell
python --version                       # 3.10.x ou 3.11.x recommandé
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/setup_environment.py --install-nltk
python scripts/setup_environment.py --check
python -m pytest tests/ -v
```

### Problèmes de dépendances rencontrés et résolus (documentés)

| Problème | Solution implémentée |
|---|---|
| `import torch` échoue avec `WinError 1114` (`c10.dll`) si `sklearn` ou `nltk` (ou un module les important, ex. `ogb`) est importé avant `torch` | Cause identifiée : scikit-learn charge sa copie privée `sklearn/.libs/msvcp140.dll` avant PyTorch, ce qui fait échouer l'initialisation de `c10.dll` de façon **irréversible** dans le processus (et non un simple conflit `KMP_DUPLICATE_LIB_OK`). Solution : charger `torch` **en tout premier** via `ensure_torch_loaded()` appelé dans `src/__init__.py`, `import torch` en tête de `run.py`, des scripts CLI et de la première cellule de code des 5 carnets ; tests de non-régression en sous-processus dans `tests/test_torch_compat.py`. |
| `ogb==1.3.6` appelle `torch.load` sans `weights_only`, incompatible avec PyTorch ≥ 2.6 (`_pickle.UnpicklingError`) | `src/utils/torch_compat.py` : gestionnaire de contexte limitant `weights_only=False` **uniquement** au cache local de confiance généré par OGB. |
| `gensim==4.3.3` impose `scipy<1.14`, en conflit avec `scipy 1.15.3` préinstallé | `scipy 1.13.1` installé et vérifié avec scikit-learn 1.5.0 et NetworkX 3.4.2 ; `requirements.txt` fixe désormais explicitement `scipy>=1.13,<1.14`. |
| PySpark 3.5.3 requiert Java 8/11/17 ; le `java` du `PATH` pointe vers Java 26 | **Aucune installation nécessaire** : un JRE Java 8 (`1.8.0_481`) est déjà présent (`C:\Program Files\Java\jre1.8.0_481`). `resolve_java_home()` (`src/utils/spark_session.py`) interroge réellement `java -version` et sélectionne un Java 8/11/17 (en ignorant Java 26), ou honore strictement `preprocessing.spark.java_home` / `SEARCH_SPARK_JAVA_HOME`. `HADOOP_HOME` est corrigé au niveau processus uniquement vers un dossier contenant `bin\winutils.exe` (trouvé via `PATH`, ici `C:\hadoop-3.3.6`), et les workers Python utilisent `sys.executable` (Python 3.10). Quand Spark est demandé (`use_spark=True`, `preprocessing.spark.enabled: true` ou `scripts/run_spark_textmining.py`), **aucun repli pandas silencieux** n'a lieu : toute erreur Java/Spark lève une exception en français / un code retour non nul. |
| `faiss-cpu 1.13.2` sur Windows natif | Roue Windows native fonctionnelle ; WSL2 non nécessaire. |
| Avertissement de liens symboliques HuggingFace sur Windows | Informatif uniquement ; activer le « Mode développeur » ou définir `HF_HUB_DISABLE_SYMLINKS_WARNING=1`. |

---

## 9. Téléchargement et préparation du jeu de données

```powershell
python run.py --stage download
python run.py --mode dev --stage integrate
```

- Téléchargement reprenable avec contrôle d'intégrité (taille, gzip/zip, CRC de `titleabs.tsv.gz`) ;
- Aucun téléchargement répété si les fichiers sont déjà valides ;
- `integrate_dataset.py` charge le graphe, l'appariement officiel et les textes, réalise la jointure explicite, écrit les Parquet et appelle `validate_dataset.py` ;
- Le rapport complet est disponible dans `data/processed/dataset_report.json` (comptages, taille de chaque fichier, vérifications d'intégrité, notes sur les identifiants non appariés).

---

## 10. Prétraitement et stockage Parquet

```powershell
python run.py --mode dev --stage preprocess
```

Étapes : nettoyage (NFKC, minuscules, suppression URL/e-mail/LaTeX/chiffres), tokenisation, suppression des stop-words (negations conservées), lemmatisation WordNet, bigrammes et trigrammes, comptages et PMI/PPMI.

Les fichiers intermédiaires sont stockés au format **Parquet** dans `data/parquet/` :

| Fichier | Contenu (mode `dev`, exécuté) |
|---|---|
| `documents.parquet` | 20 000 documents appariés (`node_id`, `paper_id`, `title`, `abstract`, `year`, `label`, `split`) |
| `edges.parquet` | 15 974 arêtes induites (`src`, `dst`) |
| `node_mapping.parquet` | 169 343 lignes de la correspondance officielle |
| `splits.parquet` | Split temporel par nœud |
| `processed_documents.parquet` | Textes nettoyés, tokens, n-grammes, `processed_text`, `token_count` |
| `unigrams.parquet` | 54 301 unigrammes et fréquences |
| `bigrams_pmi.parquet` | 53 903 bigrammes avec `count`, `pmi`, `ppmi` |
| `trigrams_pmi.parquet` | 24 193 trigrammes avec `count`, `pmi`, `ppmi` |
| `tfidf_keywords.parquet`, `textrank_keywords.parquet` | Top-5 mots-clés par document (TF-IDF et TextRank) |

Les fichiers ci-dessus dans `data/parquet/` ont été produits par le chemin local historique (`preprocessing.spark.enabled: false` par défaut) et sont préservés tels quels. Le chemin **PySpark distribué a été réellement exécuté et vérifié** (nettoyage, tokenisation, stopwords, lemmatisation par UDF dans les workers Python sans `torch` ; n-grammes, PMI/PPMI et TF-IDF en DataFrame SQL Spark : `explode`, `groupBy`, jointures `broadcast`, fonctions fenêtres ; écritures Parquet natives Spark) sur **200 documents** et sur les **20 000 documents** de `data/parquet/documents.parquet` (lu en lecture seule), avec sorties dans un **dossier isolé obligatoire** hors projet :

```powershell
# Échantillon de 200 documents (lecture seule de data/parquet/documents.parquet)
python scripts/run_spark_textmining.py --limit 200 --output-dir "$env:TEMP/spark_stepA/sample200"

# Test sur les 20 000 documents de dev sans toucher à data/parquet
python scripts/run_spark_textmining.py --limit 20000 --output-dir "$env:TEMP/spark_stepA/dev20k"

# Sur Kaggle (Linux, Java 11/17 préinstallé, ~30 Go de RAM) : aligner input-partitions sur les cœurs
python scripts/run_spark_textmining.py --master "local[4]" --driver-memory 4g --input-partitions 4 --output-dir /tmp/spark_stepA/run
```

Chaque exécution Spark produit dans `<output_dir>` : `processed_documents.parquet` (15 colonnes au schéma historique), `unigrams.parquet`, `bigrams_pmi.parquet`, `trigrams_pmi.parquet`, `tfidf_keywords.parquet`, `tfidf_spark_model/spark_tfidf_model.json` (pont de vectorisation de requêtes `SparkTfidfQueryModel` utilisable sans JVM), `spark_run_report.json` (durées, schémas, mémoire, sondes workers) et `logs/spark_textmining.log`. Sous Windows (pas de `os.fork`), PySpark lance un processus worker Python neuf par tâche qui recharge NLTK/WordNet (~6 s à froid) : `preprocessing.spark.input_partitions` est donc réglé à `2` pour `local[2]` (mettre `4` pour `local[4]` sur Kaggle) afin de limiter le nombre de démarrages à froid. L'API `preprocess_corpus(cfg, use_spark=True, output_dir=...)` utilise le même moteur Spark sans repli ; par défaut elle calcule aussi le TF-IDF Spark et relit `processed_documents.parquet` en `pd.DataFrame` pour compatibilité de signature (paramètres optionnels `include_tfidf=False`, `return_dataframe=False` utilisés par l'orchestrateur ci-dessous).

### Branchement PySpark du pipeline principal (`scripts/run_pipeline.py` et `scripts/run_experiments.py`)

Lorsque **`preprocessing.spark.enabled: true`** dans le fichier désigné par la variable d'environnement `SEARCH_CONFIG`, les étapes du pipeline principal s'exécutent en PySpark et s'enchaînent **exclusivement via les dossiers de ce `SEARCH_CONFIG`** :

- **`--stage preprocess`** : nettoyage, tokenisation, suppression des stop-words, lemmatisation, n-grammes et PMI/PPMI en PySpark. Écrit dans `paths.parquet_dir` : `processed_documents.parquet` (dossier Parquet natif Spark `part-*` + `_SUCCESS`), `unigrams.parquet`, `bigrams_pmi.parquet`, `trigrams_pmi.parquet` et `spark_run_report.json`. Le TF-IDF n'est volontairement pas calculé à cette étape (`include_tfidf=False`), et `documents.parquet` est lu en lecture seule.
- **`--stage textmining`** : lit `<parquet_dir>/processed_documents.parquet` nativement avec `spark.read.parquet` (jamais `documents.parquet` en repli), calcule le **TF-IDF Spark** via `build_tfidf_spark` (seuils lus dans `lsa.min_df`, `lsa.max_df`, `lsa.max_features`), écrit **par Spark** `<parquet_dir>/tfidf_keywords.parquet` (colonnes `node_id`, `tfidf_keywords`, `tfidf_scores`) et sauvegarde le pont de requête `SparkTfidfQueryModel` dans `<models_dir>/tfidf_spark/spark_tfidf_model.json` ainsi que `textmining_spark_report.json` (`tfidf_engine: "spark"`, `sklearn_build_tfidf_used: false`, contrôle de parité top-5 entre le modèle de requête et la table Spark). La `SparkSession` est arrêtée avant d'ajuster **BM25** (`<models_dir>/bm25`) et **TextRank** (`<parquet_dir>/textrank_keywords.parquet`) localement à partir de ces sorties Spark et des tables PMI Spark. Aucun `models/tfidf/tfidf_vectorizer.pkl` ni `tfidf_matrix.npz` (artefacts du TF-IDF scikit-learn) n'est créé.
- **Étapes aval (`embeddings`, `graph`, `search`, `run_experiments.py`)** : lisent les documents prétraités, mots-clés TF-IDF Spark, TextRank, PMI, BM25, arêtes, plongements et PageRank depuis `cfg.path(...)` (donc depuis les dossiers du `SEARCH_CONFIG`). En mode Spark, `--stage search` exige `models/tfidf_spark/spark_tfidf_model.json` et ajoute à chaque requête ses mots-clés `tfidf_spark_keywords` calculés par `SparkTfidfQueryModel` dans `results/tables/search_results_<méthode>.json`.

**Sécurité et interdiction de tout repli silencieux :**

- `preprocessing.spark.enabled` reste **`false` par défaut** dans `configs/config.yaml` afin de préserver les artefacts `dev` existants.
- En mode Spark, avant même `cfg.ensure_dirs()` et l'ouverture de tout fichier journal, `run_pipeline.py` refuse (`code retour 1`) tout dossier de sortie (`parquet_dir`, `models_dir`, `indexes_dir`, `results_dir`, `processed_dir`, `raw_dir`, `logs_dir`, etc.) qui coïncide avec, contient ou est contenu dans un dossier protégé du dépôt (`data/`, `models/`, `indexes/`, `results/`, racine du projet). `run_experiments.py` applique la même garde à `logs_dir`, `tables_dir` et `figures_dir`. Les journaux sont écrits dans `<logs_dir>/pipeline.log` et `<logs_dir>/experiments.log` du `SEARCH_CONFIG`.
- Tout échec de démarrage Java/Spark (ex. `SEARCH_SPARK_JAVA_HOME` ou `preprocessing.spark.java_home` invalide), tout dossier Spark manquant ou toute exception d'étape produit une erreur explicite en français et un **code retour non nul (`1`)**, sans aucun repli vers pandas, `documents.parquet` ou le TF-IDF scikit-learn.

Exemple d'exécution étape par étape avec un `SEARCH_CONFIG` isolé (tous les `paths.*` du YAML pointant vers un dossier extérieur au projet, pré-rempli avec une copie de `documents.parquet` et `edges.parquet` dans `<iso>/parquet/`) :

```powershell
$env:SEARCH_CONFIG = "C:/chemin/hors_projet/iso/config_stepB.yaml"
# Dans ce YAML : mode: "dev" et preprocessing.spark.enabled: true
#               paths.logs_dir = <iso>/logs, parquet_dir = <iso>/parquet, etc.

python scripts/run_pipeline.py --mode dev --stage preprocess
python scripts/run_pipeline.py --mode dev --stage textmining
python scripts/run_pipeline.py --mode dev --stage embeddings --methods lsa
python scripts/run_pipeline.py --mode dev --stage embeddings --methods fasttext
python scripts/run_pipeline.py --mode dev --stage embeddings --methods transformer
python scripts/run_pipeline.py --mode dev --stage graph
python scripts/run_pipeline.py --mode dev --stage search --search-method transformer
python scripts/run_experiments.py --mode dev --experiments 1 2 3 4
```

**Validation réelle étape par étape sur les 20 000 documents** (Windows 10, 8 Go de RAM, `local[2]`, `input_partitions: 2`, `shuffle_partitions: 8`, Java `1.8.0_481` sélectionné automatiquement, `SEARCH_CONFIG` isolé hors projet pointant vers une copie de `documents.parquet` dont le SHA-256 est resté identique avant/après : `61616e26…91b455b`). Chaque ligne ci-dessous correspond à un processus séparé :

| Étape / commande (`--mode dev`) | Code retour | Durée wall processus (durée interne d'étape) | Sorties réellement produites dans les dossiers du `SEARCH_CONFIG` |
|---|---|---|---|
| `--stage preprocess` | 0 | 91,83 s (81,58 s moteur / 82,57 s étape) | `parquet/processed_documents.parquet` **dossier Spark** (`part-*` + `_SUCCESS`, 20 000 lignes, 15 colonnes) ; `unigrams.parquet` (54 476), `bigrams_pmi.parquet` (54 232), `trigrams_pmi.parquet` (24 558) en dossiers Spark ; `spark_run_report.json` ; pic RSS arbre ≈ 1 749 Mo ; **aucun** `tfidf_keywords.parquet` à ce stade |
| `--stage textmining` | 0 | 215,44 s (207,01 s étape) | `parquet/tfidf_keywords.parquet` **dossier écrit par Spark** (20 000 lignes, vocab 120 000, TF-IDF calcul+écriture+relecture = 110,75 s) ; `models/tfidf_spark/spark_tfidf_model.json` + `textmining_spark_report.json` (`tfidf_engine: "spark"`, `sklearn_build_tfidf_used: false`, parité `SparkTfidfQueryModel` **200/200** top-5 exacts, Jaccard moyen 1,0) ; `models/bm25` (vocab 54 476, 3,13 s) et `parquet/textrank_keywords.parquet` (20 000 lignes, 73,40 s) après arrêt de la JVM ; **aucun** `models/tfidf` ni `tfidf_vectorizer.pkl`/`tfidf_matrix.npz` |
| `--stage embeddings --methods lsa` | 0 | 101,64 s (85,24 s étape) | 20 000 vecteurs lus depuis `<parquet_dir>/processed_documents.parquet` (`documents_source` vérifié), `models/lsa/*` et `indexes/lsa/faiss.index` (`embedding_stats_lsa.json`) |
| `--stage embeddings --methods fasttext` | 0 | 203,36 s (entraînement 137,19 s, encodage 15,18 s) | 20 000 vecteurs lus depuis `<parquet_dir>/processed_documents.parquet`, `models/fasttext/*` et `indexes/fasttext/faiss.index` (`embedding_stats_fasttext.json`) |
| `--stage embeddings --methods transformer` | 0 | 1 582,72 s (1 563,75 s étape, encodage 1 508,93 s) | 20 000 vecteurs (384 dims) lus depuis `<parquet_dir>/processed_documents.parquet`, `models/transformer/*` et `indexes/transformer/faiss.index` (`embedding_stats_transformer.json`) |
| `--stage graph` | 0 | 16,26 s (2,96 s étape) | 15 974 arêtes lues depuis `<parquet_dir>/edges.parquet`, PageRank convergé (58 itérations, L1 = 9,4·10⁻⁷, Spearman NetworkX = 0,9999999998), `processed/global_pagerank.npy` (169 343 nœuds car `dataset.expected_nodes` de la config) |
| `--stage search --search-method lsa` | 0 | 20,01 s (11,45 s étape) | 20 000 documents, 20 000 BM25 et 20 000 TextRank lus, 10 requêtes, `tfidf_spark_model_used_for_query_keywords: true`, `results/tables/search_results_lsa.{json,csv}` |
| `--stage search --search-method transformer` | 0 | 65,83 s (44,86 s étape) | 20 000 documents lus, 10 requêtes avec index FAISS Transformer, `tfidf_spark_keywords` via `SparkTfidfQueryModel`, `results/tables/search_results_transformer.{json,csv}` |
| `run_experiments.py --mode dev --experiments 1 2 3 4` | 0 | 143,04 s (exp. 1 = 83,10 s, exp. 2 = 28,90 s, exp. 3 = 2,78 s, exp. 4 = 6,50 s) | Les 18 tableaux et 6 figures dans `<tables_dir>` et `<figures_dir>` isolés ; `logs/experiments.log` et `logs/experiment_timings.json` ; les mots-clés TF-IDF de l'exp. 3 correspondent **20/20** à ceux du Parquet Spark |

**Tests négatifs réels exécutés sur la même configuration 20k (tous refusés, aucun repli) :**

- `parquet_dir` pointant vers `data/parquet` du projet (`--stage preprocess`) : **code retour 1** en 12,18 s, `Écriture Spark refusée : ... est protégé`, avant toute ouverture de log ou démarrage Spark ;
- `logs_dir` pointant vers `results/logs` du projet : **code retour 1** en 17,52 s (`logs_dir` protégé) ; `results/logs/pipeline.log` du projet est resté à 1 757 octets (date de modification inchangée) ;
- `SEARCH_SPARK_JAVA_HOME=C:\java_inexistant_stepB_999` sur `--stage preprocess` et `--stage textmining` : **code retour 1** (19,96 s et 7,11 s), `Aucun repli vers un autre Java ni vers pandas n'a été effectué`, aucun `tfidf_keywords.parquet` créé ;
- incident transitoire observé lors d'une première tentative `preprocess` : `java.net.SocketException: Connection reset` (`[TASK_WRITE_FAILED]`, mort brutale d'un worker Python UDF sous pression mémoire Windows) → **code retour 1 en 108,44 s avec message explicite « Aucun repli vers pandas n'a été effectué »** ; l'exécution suivante, à code et configuration identiques, a réussi (`EXIT_CODE: 0`, tableau ci-dessus). Un pic transitoire de *commit* Windows a aussi été mesuré pendant l'entraînement FastText (`MIN_RAM_AVAIL` très faible en fin de chargement `vectors_ngrams`, mémoire intégralement libérée à la fin du processus).

---

## 11. Méthodes de Text Mining

- **PMI / PPMI** : `PMI(w1, w2) = log(P(w1, w2) / (P(w1) · P(w2)))`, avec `P(w) = C(w)/N₁`, `P(w1,w2) = C(w1,w2)/N₂` et filtre de fréquence minimale (`min_pmi_count = 5` pour les bigrammes) afin d'éliminer le bruit des co-occurrences singleton ; `PPMI = max(0, PMI)`. Pour les trigrammes, le dénominateur utilise le produit des marginales unigrammes (approximation documentée).
- **TF-IDF** : matrice creuse (120 000 features en mode `dev`), `min_df = 2`, `max_df = 0,95`, n-grammes `[1, 2]` ; utilisée pour LSA, les mots-clés de référence et la vectorisation des requêtes.
- **BM25 (depuis zéro)** :
  `IDF(t) = log(1 + (N − df(t) + 0,5)/(df(t) + 0,5))`
  `score(q,d) = Σ_{t∈q} IDF(t) · tf(t,d)(k₁+1) / [tf(t,d) + k₁(1 − b + b·|d|/avgdl)]`, avec `k₁ = 1,5`, `b = 0,75`.
  Index inversé creux (CSR) ; les requêtes subissent exactement la même tokenisation/lemmatisation qu'à l'indexation.
- **TextRank (depuis zéro) avec fusion de termes composés adjacents (Step C)** : graphe de co-occurrence non orienté pondéré construit avec une fenêtre glissante `W = 4` et un poids `Σ 1/distance`, puis itérations de puissance PageRank sur les mots (`TextRank.rank()` inchangé, somme des scores = 1). À partir de ce classement, `TextRank.keywords(..., merge_compounds=True)` fusionne les mots-clés adjacents en **termes composés** (top 5 par document) :
  - **Pool de candidats** : les `max(3 × top_k, 15)` meilleurs unigrammes du classement TextRank ;
  - **Candidats composés** : n-grammes **strictement contigus** dans la séquence de jetons du document (longueur 2 à `textrank_max_phrase_len = 3`, donc bigrammes et trigrammes) dont **tous** les mots appartiennent au pool et qui apparaissent **au moins `textrank_min_compound_count = 2` fois** côte à côte dans le document (la récurrence évite les paires fortuites de mots simplement voisins dans la fenêtre `W = 4` ; un filtre PMI dur n'est pas appliqué car il éliminerait des collocations fréquentes comme `neural network` au profit de bigrammes rares mais corrélés) ;
  - **Score d'un composé** : `moyenne(scores TextRank des constituants) × (1 + ln(nombre d'occurrences adjacentes))`, puis tri déterministe ;
  - **Sélection gloutonne sans chevauchement** : on retient les meilleurs composés sans partager de mot constituant entre composés retenus ; on complète ensuite jusqu'à **exactement `top_k = 5`** termes avec les meilleurs unigrammes non utilisés (dès que le document possède au moins 5 unigrammes distincts) ;
  - **Rétrocompatibilité et colonnes** : `merge_compounds=False` (ou `preprocessing.textrank_merge_compounds: false`) reproduit exactement l'ancien top-5 d'unigrammes ; le Parquet `textrank_keywords.parquet` conserve les 4 mêmes colonnes (`node_id`, `textrank_keywords`, `textrank_scores`, `textrank_pmi_phrases`) et les expressions PMI sont toujours calculées séparément dans `textrank_pmi_phrases`.

---

## 12. Approches d'embeddings

| Famille | Méthode | Dimension | Artefacts sauvegardés |
|---|---|---|---|
| **LSA** | TF-IDF → `TruncatedSVD(n_components=300)` → normalisation L2 | 300 | `models/lsa/lsa_embeddings.npy`, `lsa_svd.pkl`, `lsa_vectorizer.pkl`, `lsa_meta.json` |
| **FastText** | Gensim `FastText` entraîné sur le corpus prétraité (`vector_size=300`, sous-mots `min_n=3`, `max_n=6`, `epochs=5`) ; vecteur document = moyenne pondérée IDF des tokens, normalisation L2 | 300 | `models/fasttext/fasttext_embeddings.npy`, `fasttext_gensim.model`, `fasttext_idf.pkl`, `fasttext_meta.json` |
| **Sentence Transformers** | `sentence-transformers/all-MiniLM-L6-v2`, encodage par lots (`batch_size=64`, `max_seq_length=256`), normalisation L2 | 384 | `models/transformer/transformer_embeddings.npy`, `transformer_meta.json` |

**FAISS :** comme tous les vecteurs sont normalisés L2, le produit scalaire (`IndexFlatIP`) équivaut à la similarité cosinus. Trois types d'index sont implémentés : `Flat` (exact, utilisé en mode `dev`), `HNSW32` et `IVFPQ` (prévus pour le mode `full`, testés en unitaire sur un petit corpus synthétique). Chaque index est accompagné de `node_ids.npy` pour la correspondance avec les identifiants officiels du graphe.

---

## 13. Construction du graphe et algorithmes PageRank

Le graphe de citations est représenté par une **matrice creuse CSR dirigée** (`adj[i, j] = 1` si `i` cite `j`). Statistiques du graphe de travail (mode `dev`) : 169 343 nœuds dans l'espace d'indices, 15 974 arêtes induites, **160 902 nœuds pendants** (*dangling nodes*), 0 auto-boucle, 0 référence invalide (`data/processed/graph_stats.json`).

**PageRank global depuis zéro** (`src/graph/pagerank_scratch.py`) :

`r(t+1) = α · Pᵀ · r(t) + (1 − α) · v`, avec `P = D_out⁻¹ · adj`, `α = 0,85`, `v` uniforme, redistribution explicite de la masse des nœuds pendants et critère d'arrêt `||r(t+1) − r(t)||₁ < 1e-6`. La téléportation garantit la convergence même en présence de *spider traps* (composantes fermées). L'historique complet de l'erreur L1 est enregistré.

**PageRank bibliothèque** (`src/graph/pagerank_library.py`) : comparaison indépendante avec `networkx.pagerank` (différence L1/L2, corrélation de Spearman, chevauchement Top-10) ; les résultats réels sont dans `data/processed/pagerank_comparison.json`.

**PageRank personnalisé** (`src/graph/personalized_pagerank.py`) : le vecteur de téléportation `v` concentre toute la masse sur le **Top-K sémantique** de la requête (pondéré par similarité), produisant des scores d'autorité dépendants de la requête. Il ne s'agit pas d'une réutilisation du PageRank global. Comparaison à PageRank global (Spearman, chevauchement Top-100) disponible.

---

## 14. Recherche hybride et formule de classement

Formule du professeur :

`Score(q, d) = λ₁ · Sim_Dense(q, d) + λ₂ · BM25(q, d) + λ₃ · log(PageRank(d))`

Les trois composantes ayant des échelles incompatibles (`[-1, 1]`, `[0, ~30]`, `[-20, -5]`), l'implémentation calcule et conserve **deux scores** :

- `raw_formula_score` : application littérale de la formule, avec protection `log(max(PR, 1e-300))` contre `log(0)` ;
- `final_score` : même formule appliquée aux composantes **calibrées** sur `[0, 1]` par normalisation min-max (ou sigmoïde z-score) sur le pool de candidats, afin d'éviter que BM25 ne domine uniquement par son échelle.

Le pool de candidats est l'**union du Top-C FAISS et du Top-C BM25** (`candidate_pool = 2000`), reclassé par la formule calibrée. Les poids `λ₁`, `λ₂`, `λ₃` et le mode de PageRank (`global` / `personalized`) sont configurables via `configs/config.yaml` et l'interface Streamlit. La sortie affiche titre, résumé, `paper_id`, `node_id`, année, degrés entrant/sortant, similarité sémantique, BM25, PageRank, mots-clés TextRank et score final.

---

## 15. Interface Streamlit

L'interface « Semantic Scholar Search Engine » compte **six écrans** (page d'accueil + cinq pages de navigation) :

1. **Accueil** (`app/streamlit_app.py`) : objectifs, schéma d'architecture, statistiques du jeu de données, état des artefacts réellement générés ;
2. **Recherche sémantique** (`1_Semantic_Search.py`) : requête, choix de l'embedding, mode PageRank, curseurs `λ₁/λ₂/λ₃`, Top-K, affichage des résultats et export CSV ;
3. **Détails d'un document** (`2_Document_Details.py`) : métadonnées, résumé, signaux de classement, mots-clés TextRank/PPMI, voisinage de citations ;
4. **Comparaison des embeddings** (`3_Embedding_Comparison.py`) : tableaux et graphiques réels de l'expérience 1 ;
5. **Analytique du graphe** (`4_Graph_Analytics.py`) : statistiques CSR, PageRank global, comparaison NetworkX, classement des articles les mieux notés, PageRank personnalisé ;
6. **Résultats expérimentaux** (`5_Experimental_Results.py`) : tableaux et graphiques des quatre expériences, avec message explicite si une expérience n'a pas été exécutée.

Lancement : `python run.py --app` (ou `python -m streamlit run app/streamlit_app.py`).

---

## 16. Protocole expérimental et quatre expériences obligatoires

Les dix requêtes de référence figurent dans `configs/queries.json` (3 synonymes, 3 vocabulaire technique rare, 4 ambiguës). Chaque expérience écrit ses tableaux dans `results/tables/` et ses figures dans `results/figures/` à partir d'exécutions réelles :

| # | Expérience | Protocole | Artefacts |
|---|---|---|---|
| 1 | **Comparaison des embeddings** | LSA, FastText, Sentence Transformers sur les 10 requêtes : temps d'entraînement, temps d'encodage, taille de l'index, latence moyenne par requête, chevauchement Top-10 (Jaccard) | `exp1_embedding_comparison.csv`, `exp1_top10_overlap.csv`, `exp1_embedding_benchmark.json`, 3 figures `exp1_*.png` |
| 2 | **Impact de PageRank** | A : sémantique seul (`λ₃ = 0`) ; B : hybride + PageRank global ; C : hybride + PageRank personnalisé. Analyse du Top-10 via statistiques mesurées (degré entrant, PageRank, année), sans affirmation non étayée | `exp2_summary.csv`, `exp2_pagerank_impact_top10.csv`, `exp2_pagerank_impact.json`, `exp2_authority_impact.png` |
| 3 | **Évaluation TextRank** | Comparaison TextRank vs TF-IDF sur 20 documents : Jaccard, expressions multi-mots, couverture du titre | `exp3_textrank_vs_tfidf.csv`, `exp3_textrank_evaluation.json`, `exp3_multiword_comparison.png` |
| 4 | **Convergence de PageRank** | `α ∈ {0,5 ; 0,85 ; 0,95}`, courbes complètes `||r(t+1) − r(t)||₁`, nombre d'itérations, temps CPU | `exp4_convergence_summary.csv`, `exp4_l1_history.csv`, `exp4_convergence.json`, `exp4_convergence_curves.png` |

**Résultats réellement mesurés en mode `dev` (20 000 documents, CPU) :**

- *Expérience 1* : LSA 45,885 s d'entraînement / 1,580 s d'encodage / 24,16 Mo / 103,383 ms par requête ; FastText 148,262 s / 15,101 s / 24,16 Mo / 5,736 ms ; Transformer 0 s (préentraîné) / 1 507,462 s / 30,88 Mo / 16,807 ms. Chevauchement Top-10 : LSA↔Transformer 0,1365 ; LSA↔FastText 0,0859 ; FastText↔Transformer 0,0773.
- *Expérience 2* : degré entrant moyen du Top-10 A = 3,68, B = 7,26, C = 4,61 ; PageRank global moyen A = 2,08e-5, B = 4,22e-5 ; déplacement moyen des documents B/C dans le Top-10 de A : 9,20 / 7,88. Le PageRank personnalisé ayant une échelle propre, ses valeurs absolues ne sont pas comparables numériquement à celles du PageRank global.
- *Expérience 3* (artefacts historiques `results/` produits avant la fusion en termes composés, non régénérés) : Jaccard moyen 0,1845 ; expressions multi-mots moyennes 2,8 (TF-IDF) contre 0,0 (TextRank) ; couverture du titre 0,13 contre 0,29 ; 2 documents avec expressions PPMI.
- *Expérience 4* : `α = 0,5` → 15 itérations (0,3168 s, L1 = 5,59e-7) ; `α = 0,85` → 58 (0,9502 s, 9,40e-7) ; `α = 0,95` → 162 (2,6989 s, 9,82e-7) ; convergence atteinte dans les trois cas.

Ces mesures sont spécifiques au sous-ensemble `dev` et à la machine d'exécution ; elles ne doivent pas être présentées comme des résultats du mode `full`.

### Expérience 3 relancée avec TextRank à termes composés sur le 20k Spark isolé (Step C)

Exécution réelle sur la configuration `SEARCH_CONFIG` isolée (`spark.enabled: true`, 20 000 documents prétraités par Spark), **sans relancer `textmining` ni les embeddings** : seule la fonction `extract_textrank_keywords(cfg)` a été rejouée pour réécrire `<parquet_dir>/textrank_keywords.parquet` à partir du `processed_documents.parquet` Spark existant (100,93 s pour 20 000 documents ; `tfidf_keywords.parquet` et `models/tfidf_spark` vérifiés strictement inchangés par horodatage et taille avant/après), puis `python scripts/run_experiments.py --mode dev --experiments 3` (`EXIT_CODE = 0`, 2,02 s d'étape, 13,46 s wall de sous-processus). Sauvegarde préalable des anciens artefacts exp. 3 conservée hors projet dans `<iso>/backup_before_stepC/`.

| Indicateur (20 documents de l'exp. 3, graine 42) | Avant (TextRank unigrammes) | Après (TextRank + termes composés adjacents) | TF-IDF Spark (référence) |
|---|---|---|---|
| Nombre moyen d'expressions multi-mots par document | **0,0** | **1,95** | 2,5 |
| Jaccard moyen TextRank ↔ TF-IDF | 0,1871 | **0,2034** | — |
| Couverture exacte du titre — TextRank | 0,34 | **0,13** | 0,17 |
| Nombre moyen de mots-clés par document (corpus entier, 20 000 docs) | 5,0 | **5,0** (min = max = 5, **0 document < 5**) | 5,0 |
| Termes composés moyens par document (corpus entier, 20 000 docs) | 0,0 | **2,6491** (19 445 docs / 20 000 ont ≥ 1 composé, soit 97,2 %) | — |
| Mots-clés TF-IDF de l'exp. 3 identiques au Parquet Spark | 20/20 | **20/20** | — |
| Documents avec expressions PPMI | 3 | 3 (colonne PMI inchangée) | — |

**Lecture honnête des résultats :**
- La fusion remplit son objectif : TextRank produit désormais des expressions multi-mots réelles et propres au corpus scientifique (ex. `trust management`, `noise level`, `similarity rating`, `image orientation`, `learn feature`), en moyenne **1,95** par document sur l'exp. 3 (contre 0,0 auparavant), et l'accord Jaccard avec TF-IDF progresse légèrement (0,1871 → 0,2034) sans jamais atteindre l'égalité avec TF-IDF (attendu : les deux méthodes classent différemment).
- La baisse de `mean_textrank_title_coverage` (0,34 → 0,13) est **structurelle à la métrique**, pas une perte de pertinence sémantique : dans `src/evaluation/textrank_evaluation.py`, `title_words = set(str(row.title).lower().split())` ne contient que des **mots isolés sans espace**, non lemmatisés et issus du titre brut. Un terme composé contenant une espace (ex. `"noise level"`) ne peut donc **mathématiquement jamais** appartenir à `title_words` ; seuls les unigrammes restants peuvent correspondre (et uniquement à forme exacte minuscule près). Cette métrique n'est pas modifiée afin de conserver la comparabilité du protocole historique.
- `--experiments 3` réécrit `<logs_dir>/experiment_timings.json` avec l'entrée `exp3` seule (comportement normal du script pour une sélection partielle).

---

## 17. Commandes d'exécution (PowerShell)

```powershell
# 1. Vérification de l'environnement
python run.py --stage setup

# 2. Téléchargement des archives officielles (reprenable)
python run.py --stage download

# 3. Intégration des données et rapport d'intégrité
python run.py --mode dev --stage integrate

# 4. Prétraitement + collocations PMI
python run.py --mode dev --stage preprocess

# 5. TF-IDF, BM25, mots-clés TextRank
python run.py --mode dev --stage textmining

# 6. LSA, FastText, Sentence Transformers + index FAISS
python run.py --mode dev --stage embeddings

# 7. Graphe + PageRank depuis zéro + comparaison NetworkX
python run.py --mode dev --stage graph

# 7bis. Optionnel (Step C) : PageRank distribué GraphFrames vs from-scratch
#       (exige SEARCH_CONFIG isolé avec spark.enabled: true + jar/bindings GraphFrames fournis)
python scripts/run_pipeline.py --mode dev --stage graphframes

# 8. Quatre expériences obligatoires
python run.py --mode dev --stage experiments

# 9. Pipeline complet (dev ou full)
python run.py --mode full --stage pipeline

# 10. Validation et interface
python run.py --stage validate
python run.py --app
```

Sélection d'une seule méthode d'embedding :

```powershell
python scripts/run_pipeline.py --mode dev --stage embeddings --methods lsa fasttext transformer
```

Sélection d'une expérience :

```powershell
python scripts/run_experiments.py --mode dev --experiments 1 2 3 4
```

Le mode peut également être fixé par variable d'environnement : `$env:SEARCH_MODE = "full"` (PowerShell).

---

## 18. Tests et validation

```powershell
python -m pytest tests/ -v
python scripts/validate_project.py
python scripts/setup_environment.py --check
python -m compileall -q src app scripts tests run.py
```

Résultats vérifiés sur l'état actuel du dépôt :

- **33 tests unitaires réussis**, 0 échec, 3 avertissements `DeprecationWarning` bénins liés aux liaisons SWIG de FAISS (aucun avertissement du code du projet) ;
- **`validate_project.py` : 48/48 contrôles réussis** (`results/logs/validation_report.json`) : répertoires, Parquet, embeddings, index FAISS, BM25, PageRank global, ≥ 100 000 identifiants appariés dans le corpus complet, 0 arête invalide ;
- **Environnement : aucune dépendance manquante, aucun échec d'import** (`results/logs/environment_report.json`) ;
- **Interface Streamlit : contrôle de santé HTTP `200 ok`** sur le port 8501 (test de disponibilité du serveur, sans parcours interactif complet).

---

## 19. Structure du projet

```
.
├── README.md                    # Documentation complète (français)
├── REPORT_OUTLINE_FR.md         # Plan du rapport académique (6–8 pages, français)
├── requirements.txt             # Dépendances
├── .gitignore                   # Exclusion des artefacts volumineux
├── run.py                       # Point d'entrée CLI
├── configs/                     # config.yaml, queries.json
├── src/                         # Modules Python (docstrings et commentaires en français)
├── app/                         # Interface Streamlit (textes en français)
├── scripts/                     # Orchestration, validation, génération des carnets
├── notebooks/                   # 5 carnets Jupyter (cellules Markdown en français)
├── tests/                       # Tests unitaires
├── data/                        # raw/, processed/, parquet/
├── models/                      # Modèles et embeddings entraînés
├── indexes/                     # Index FAISS
└── results/                     # figures/, tables/, logs/
```

---

## 20. Limites et perspectives

**Limites actuelles :**

1. **Absence de jugements de pertinence humains** : les expériences mesurent des statistiques de graphe, des accords lexicaux/sémantiques et l'efficacité ; aucun nDCG ni MAP n'est revendiqué et aucun article n'est qualifié de « fondamental » sans preuve observée (degré entrant / PageRank).
2. **Exécution complète en mode `dev` uniquement** : le corpus complet (169 343 articles) a été validé à l'intégration, mais les embeddings, index et expériences en mode `full` n'ont pas été générés ; l'encodage CPU de `all-MiniLM-L6-v2` sur 169 343 textes demanderait plusieurs heures.
3. **Chemin Spark branché sur le pipeline principal mais désactivé par défaut** : PySpark est branché de bout en bout dans `run_pipeline.py` et `run_experiments.py` dès que `preprocessing.spark.enabled: true` avec un `SEARCH_CONFIG` isolé (prétraitement Spark, TF-IDF Spark et `SparkTfidfQueryModel` dans `textmining`, étapes aval lisant ces sorties), et a été validé étape par étape sur **20 000 documents** vers un dossier isolé hors projet (avec Java 8 sélectionné automatiquement à la place de Java 26). `preprocessing.spark.enabled: false` reste le défaut afin de préserver les artefacts `dev` historiques. Sous Windows, le mode worker non-daemon (processus Python recréés par tâche) et la RAM limitée (8 Go, pics de commit Windows observés lors de FastText et des UDF Spark) imposent un parallélisme prudent (`local[2]`, `input_partitions: 2`) ; le passage à l'échelle complète (169 343 documents en mode `full` ou en cluster) n'a pas été lancé ici.
4. **Recalibrage relatif au pool de candidats** : les scores min-max dépendent de l'ensemble repris, donc `final_score` n'est pas comparable en valeur absolue entre deux requêtes.
5. **Index HNSW32 / IVFPQ non testés sur le corpus réel** : seuls `Flat` (dev) et des tests unitaires synthétiques ont été exécutés.
6. **Carnets Jupyter non exécutés** : les cellules de code sont fournies sans sorties enregistrées.

**Perspectives :**

- Exécuter le pipeline complet en mode `full` et produire les quatre expériences sur 169 343 documents ;
- Étendre l'exécution du pipeline principal en mode Spark (`preprocessing.spark.enabled: true` + `SEARCH_CONFIG` isolé, ou `scripts/run_spark_textmining.py`) au corpus complet en mode `full` (ou sur Kaggle / cluster avec davantage de RAM) et comparer systématiquement les mots-clés TF-IDF Spark et sklearn en aval ;
- Entraîner un modèle de classement supervisé (Learning to Rank) à partir de jugements de pertinence ;
- Évaluer la compression IVF-PQ sur le corpus complet et mettre en place une indexation incrémentale ;
- Exécuter les carnets Jupyter et rédiger le rapport final à partir des tableaux réels de `results/tables/`.

---

*Informations d'équipe (à compléter) : Étudiant 1 — [Nom, Matricule] · Prétraitement et Text Mining ; Étudiant 2 — [Nom, Matricule] · Embeddings, graphes et application ; Encadrant : [Nom du professeur] · Université / 2e année Data Science.*
