# Plan de Rapport Académique (6–8 pages)

**Titre :** Moteur de Recherche Sémantique Multi-Paradigmes et Ordonnancement par Graphes  
**Matière :** Big Data Mining — Master 2 Data Science

> Ce plan structure le rapport final. Les résultats doivent être recopiés depuis les fichiers réellement produits dans `results/tables/` et `results/figures/`. Aucune valeur, citation ou référence ne doit être inventée.

---

## 1. Introduction (½ page)
- Contexte : croissance des archives scientifiques (arXiv), limites de la recherche lexicale pure (synonymes, vocabulaire rare, ambiguïté).
- Problématique : comment combiner recherche sémantique dense, appariement lexical et autorité du graphe de citations ?
- Objectifs et contributions du projet (trois paradigmes + formule hybride + quatre expériences).
- Annonce du plan.

## 2. Jeu de données et architecture (1 page)
- OGBN-Arxiv : 169 343 articles, 1 166 243 arêtes dirigées, caractéristiques 128-D, années de publication, 40 catégories.
- Sources officielles : `arxiv.zip` (SNAP/OGB) et `titleabs.tsv.gz` (title/abstract).
- **Procédure de correspondance des identifiants** : `nodeidx2paperid.csv.gz` (`node idx` → `paper id`), jointure explicite sur `paper_id`, validation (169 343 correspondances, 10 376 identifiants texte hors graphe rapportés, 0 référence invalide).
- Validation de l'orientation des arêtes : 98,05 % des arêtes vérifient `année(src) ≥ année(dst)` → `src` cite `dst`.
- Schéma d'architecture (Parquet → prétraitement → text mining / embeddings / graphe → classement hybride → Streamlit).
- Modes Développement (20 000 documents) et Complet (≥ 100 000 documents).

## 3. Méthodes de Text Mining (1 page)
- Prétraitement distribué (PySpark avec repli local documenté) : nettoyage LaTeX/URL, tokenisation, suppression des stop-words, lemmatisation WordNet, bigrammes/trigrammes.
- **PMI** : `PMI(w1,w2) = log(P(w1,w2)/(P(w1)P(w2)))`, filtre par fréquence minimale ; exemples de collocations issues de `bigrams_pmi.parquet`.
- **TF-IDF** : matrice creuse, vectorisation documents et requêtes, extraction des 5 mots-clés.
- **BM25** : formule exacte (TF, IDF, normalisation de longueur `k1=1.5`, `b=0.75`, `avgdl`), index inversé creux et complexité.
- **TextRank** : graphe de co-occurrence à fenêtre glissante `W=4`, poids `1/distance`, PageRank sur les mots, top-5 mots-clés ; discussion des expressions multi-mots.

## 4. Comparaison des plongements (1 page)
- **LSA** : TF-IDF → SVD tronquée (`d=300`), cosine.
- **FastText** : entraînement sur le corpus scientifique prétraité (`d=300`, sous-mots), agrégation pondérée IDF des vecteurs de tokens, normalisation L2.
- **Sentence Transformers** : `all-MiniLM-L6-v2` (`d=384`), encodage par lots, index FAISS (`Flat` / `HNSW32` / `IVFPQ`).
- Tableau comparatif réel (Expérience 1) : temps d'entraînement, temps d'encodage, taille de l'index, latence moyenne par requête, chevauchement Top-10.
- Analyse qualitative des 10 requêtes (synonymes, vocabulaire technique rare, ambiguïté).

## 5. Algorithmes de graphe (1 page)
- Représentation CSR creuse du graphe dirigé de citations ; gestion des nœuds pendants (*dangling nodes*) et des pièges (*spider traps*).
- **PageRank depuis zéro** : `r(t+1) = α Pᵀ r(t) + (1-α) v` avec `α=0.85`, itérations de puissance, critère `||r(t+1)-r(t)||₁ < 1e-6`.
- **PageRank bibliothèque (NetworkX)** : comparaison numérique (différence L1/L2, corrélation de Spearman, chevauchement Top-10) et explication des tolérances.
- **Personalized PageRank** : vecteur de téléportation construit à partir du Top-K sémantique pondéré par similarité ; scores d'autorité dépendants de la requête.

## 6. Classement hybride (¾ page)
- Formule du professeur : `Score(q,d) = λ₁ Sim_Dense(q,d) + λ₂ BM25(q,d) + λ₃ log(PageRank(d))`.
- Problème d'échelles et solution de calibrage documentée (min-max sur le pool de candidats, protection `log(ε)` contre `log(0)`), conservation du score brut `raw_formula_score`.
- Pool de candidats = union FAISS Top-C et BM25 Top-C ; réglage interactif des λ dans Streamlit.

## 7. Quatre expériences et résultats (1½ page)
1. **Comparaison des embeddings** : tableau et graphiques `exp1_*`, interprétation des compromis qualité/temps/taille.
2. **Impact de PageRank** : comparaison A (sémantique seul), B (hybride global), C (hybride personnalisé) sur le Top-10 ; analyse des statistiques mesurées (degré entrant, PageRank, année) sans affirmations non étayées.
3. **Évaluation TextRank** : 20 documents, comparaison TF-IDF vs TextRank, expressions multi-mots, représentation thématique (`exp3_*`).
4. **Convergence de PageRank** : `α ∈ {0.5, 0.85, 0.95}`, courbes `||r(t+1)-r(t)||₁`, nombre d'itérations et coût CPU (`exp4_*`).

## 8. Discussion et limites (½ page)
- Absence de jugements de pertinence humains (pas de nDCG/MAP revendiqué).
- Repli PySpark local dû à la version Java de la machine ; solution JDK 17 / WSL2.
- Coût CPU de l'encodage Transformer en mode complet ; compromis longueur de séquence.
- Calibrage relatif au pool de candidats ; reproductibilité (graine fixe, Parquet, cache disque).

## 9. Conclusion (¼ page)
- Bilan des objectifs atteints, enseignements principaux, pistes d'amélioration (réentraînement du modèle de classement sur jugements, index IVF-PQ en production, mise à jour incrémentale du corpus).

---

## Annexes (hors limite de 6–8 pages)
- `dataset_report.json`, `graph_stats.json`, `global_pagerank_report.json`, `pagerank_comparison.json`
- Tables et figures dans `results/tables/` et `results/figures/`
- Tests unitaires : `python -m pytest -q`
- Instructions d'exécution : `README.md`
