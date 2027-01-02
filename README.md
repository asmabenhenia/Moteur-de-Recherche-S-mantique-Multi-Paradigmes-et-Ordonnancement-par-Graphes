# Moteur de recherche d’articles scientifiques

**Projet de fouille de données massives, 2e année Data Science.**

Vous écrivez un sujet (en anglais), l’application trouve les articles scientifiques les plus pertinents.

## 1. Comment ça marche ?

Les données viennent d’**OGBN-Arxiv** : 169 343 articles (titre et résumé) et 1 166 243 citations entre eux.

Chaque article est noté selon trois critères :

| Critère | Question posée | Technique |
|---|---|---|
| Les mots | L’article contient-il mes mots ? | BM25 |
| Le sens | Parle-t-il de la même chose, même avec d’autres mots ? | LSA, FastText, Transformer |
| L’influence | Est-il cité par des articles importants ? | PageRank |

Le score final combine les trois : `Score = λ1 × sens + λ2 × BM25 + λ3 × log(PageRank)`.

L’algorithme **TextRank** extrait aussi les mots-clés de chaque article.

## 2. Installer et lancer sur votre PC

Ces étapes utilisent un **échantillon de 20 000 articles**, suffisant pour essayer le projet sur un PC ordinaire, sans carte graphique.

**Il vous faut :** Windows, [Python 3.10](https://www.python.org/downloads/), [Git](https://git-scm.com/), une connexion Internet et environ 10 Go libres. Évitez d’installer le projet dans un dossier OneDrive.

Ouvrez **PowerShell** et copiez les commandes une par une.

### Étape A : télécharger le projet

```powershell
git clone https://github.com/asmabenhenia/Moteur-de-Recherche-S-mantique-Multi-Paradigmes-et-Ordonnancement-par-Graphes.git moteur
cd moteur
```

### Étape B : installer les bibliothèques

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/setup_environment.py --install-nltk
```

Si PowerShell refuse la deuxième commande, tapez `Set-ExecutionPolicy -Scope Process Bypass`, puis recommencez-la.

### Étape C : préparer les données (à faire une seule fois)

Comptez environ une heure, selon le PC. Attendez la fin de chaque commande. En cas d’erreur, arrêtez-vous.

```powershell
python run.py --stage download
python run.py --mode dev --stage integrate
python run.py --mode dev --stage preprocess
python run.py --mode dev --stage textmining
python run.py --mode dev --stage embeddings
python run.py --mode dev --stage graph
```

### Étape D : lancer l’application

```powershell
python run.py --app
```

Le navigateur s’ouvre. Pour arrêter l’application : `Ctrl + C`.

La prochaine fois, il suffit d’ouvrir PowerShell dans le dossier `moteur` puis :

```powershell
.\.venv\Scripts\Activate.ps1
python run.py --app
```

## 3. Utiliser l’application

1. Ouvrez la page **Semantic Search** dans le menu de gauche.
2. Écrivez un sujet en anglais, par exemple `graph neural networks`.
3. Choisissez un type de classement, puis cliquez sur **Rechercher**.

| Classement | Ce qu’il favorise |
|---|---|
| Équilibré | Un mélange des trois critères |
| Par le sens | Les articles au contenu proche |
| Mots exacts | Les articles contenant vos mots |
| Articles influents | Les articles bien cités |

Dans **Réglages avancés**, vous pouvez modifier les poids et comparer les trois méthodes côte à côte.

## 4. Résultats sur le corpus complet

Ces résultats, calculés sur les **169 343 articles**, sont déjà dans `results/full/`. Vous n’avez rien à recalculer pour les consulter.

- Les deux PageRank (notre version et GraphFrames, distribuée) donnent le même top 10 et le même top 100.
- Mots-clés présents dans le titre : TF-IDF 0,50 et TextRank 0,38.
- Les tableaux sont dans `results/full/out/results/tables/` et les graphiques dans `results/full/out/results/figures/`.

## 5. Refaire le calcul complet (facultatif)

Le corpus complet demande trop de mémoire pour un PC ordinaire. Utilisez [Kaggle](https://www.kaggle.com/), avec **Internet activé** :

1. `notebooks/kaggle_full_run.ipynb` (avec GPU) : traitement, plongements et expériences. Comptez quelques heures.
2. `notebooks/kaggle_graphframes.ipynb` (sans GPU) : PageRank distribué.

## 6. Organisation du projet

| Dossier | Contenu |
|---|---|
| `app/` | L’application (Streamlit) |
| `src/` | Le code : texte, plongements, graphe, classement |
| `scripts/` | Les programmes qui lancent les traitements |
| `configs/` | Les réglages |
| `notebooks/` | Les analyses et graphiques |
| `results/` | Les résultats |
| `tests/` | Les vérifications automatiques (`python -m pytest -q`) |

## 7. Problèmes fréquents

| Problème | Solution |
|---|---|
| `py -3.10` est introuvable | Installez Python 3.10 |
| `ModuleNotFoundError` | Activez `.venv`, puis refaites l’étape B |
| Fichier ou index introuvable | Refaites l’étape C dans l’ordre |
| `MemoryError` ou PC très lent | Fermez le navigateur et les autres programmes |
| La première recherche est lente | C’est normal : les modèles se chargent |

## 8. Limites

- L’application locale cherche dans 20 000 articles, pas dans le corpus complet.
- Les articles et les recherches sont en anglais.
- PySpark demande Java 8, 11 ou 17. Les étapes ci-dessus n’en ont pas besoin.

Pour les détails techniques, voir [DOCUMENTATION.md](DOCUMENTATION.md).
