# PROGRESS — PageRank GraphFrames natif (`GraphFrame.pageRank`) vs from-scratch

> Dernière mise à jour : **validation terminée à 100 %** (2 janvier 2027, 16:03). Les **87 tests** de la suite par défaut (`pytest.ini`, `-m "not integration"`, `6` tests `integration` désélectionnés) ont tous passé (**12/12** dans `test_graphframes_pagerank.py` validés sans relance superflue + **75 passed** sur le reste du dépôt), le test réel isolé 20 000 a réussi (`EXIT_CODE: 0`, protections SHA-256 intactes), et les cellules Kaggle K1–K4 sont prêtes. Aucune JVM `java.exe` résiduelle (`java_fin = 0`).

## 1. Périmètre, règles et points de vigilance respectés

- **Aucun commit ni push effectué par l'assistant, pas d'exécution `full` sur PC** : je n'ai exécuté aucune commande `git add`, `git commit`, `git push` ni aucun rebase/reset. *Note factuelle (vérifiée dans `git log` / `git reflog`)* : pendant l'exécution des tests, **l'utilisateur a lui-même créé deux commits locaux** : `4619166` (« progress », `15:37:17`, incluant une version antérieure de `PROGRESS.md` et la version actuelle de `src/graph/pagerank_graphframes.py`) puis `0531c38` (« progress », `15:50:25`, incluant la version finale de `tests/test_graphframes_pagerank.py` à `max_iter=40` et teardown JVM). HEAD est donc actuellement **`0531c38`** (préservé tel quel). Au final, `src/graph/pagerank_graphframes.py` et `tests/test_graphframes_pagerank.py` sur disque sont **strictement identiques au commit HEAD `0531c38`** ; seul `PROGRESS.md` est modifié (mes mises à jour chiffrées de cette validation) dans l'arbre de travail, **non stagé et non commité** (`git diff --cached` vide).
- **Run complet Kaggle déjà réalisé préservé** : `results/full/` (169 343 documents, 1 166 243 arêtes) et `/kaggle/working/out` n'ont **pas** été relancés ni touchés. `global_pagerank.npy` et `pagerank_comparison.json` existants ne sont **jamais** modifiés par le stage `graphframes`.
- **Correctif expérience 3 de l'utilisateur préservé** : la couverture de titre `mean_textrank_title_coverage = 0.38` (contre `0.5` pour TF-IDF) n'a pas été modifiée (aucune modification de `src/evaluation/textrank_evaluation.py`, du rapport ou de `results/full/`).
- **Lecture du PDF de l'énoncé — information explicite** : la tentative de lecture directe du PDF par le modèle via l'outil de lecture a échoué avec le message exact **« this model does not support pdf input »**. Le PDF (retiré du suivi Git par le commit `e7ed7a1`) a été restauré en octets hors du dépôt (`%TEMP%\opencode\assignment_recovered.pdf`) et **son texte a été extrait localement avec `pypdf`** (`%TEMP%\opencode\assignment_recovered.txt`). C'est à partir de ce texte extrait par `pypdf` que la consigne PageRank GraphFrames a été vérifiée (pas via une lecture visuelle/PDF native du modèle).
- **Langue** : réponses et `PROGRESS.md` en français ; docstrings, commentaires, journaux et messages d'erreur en français ; identifiants Python en anglais.
- **Aucun repli silencieux** : jar ou bindings absents → `GraphFramesUnavailableError` ; paramètres invalides → `ValueError` ; `preprocessing.spark.enabled: false` → refus explicite (code retour CLI `1`), jamais de repli vers `pagerank_scratch.py` ou pandas ; pas de `KMP_DUPLICATE_LIB_OK`, pas de `try/except: pass`.
- **Dépendances préservées** : aucun `pip install graphframes`, aucun `--packages` Ivy, pas d'installation de `grpcio-status` (`protobuf` reste `7.36.2`, `wrapt` reste `2.5.2`), pas d'import de `tensorflow-intel`. Chargement des bindings Python officiels par un paquet namespace `types.ModuleType("graphframes")` pointant vers `<python_dir>/graphframes` afin d'éviter l'`__init__.py` (qui importe Spark Connect → `grpc_status`).
- **Gardes `ensure_safe_output_dir`** : appliquées à `processed_dir` et `logs_dir` dans `run_graphframes_comparison` avant `cfg.ensure_dirs()`, et appliquées en amont dans `scripts/run_pipeline.py` pour `SEARCH_CONFIG` (`spark.enabled: true` exigé). Seuls des dossiers isolés sous `%TEMP%` (tests) ou `/kaggle/working/gf_full*` (cellules Kaggle) sont écrits.

## 2. Ce qui a été remplacé : de `aggregateMessages` à `GraphFrame.pageRank()`

Le fichier `src/graph/pagerank_graphframes.py` utilise désormais **exclusivement** l'implémentation intégrée de GraphFrames, qui délègue à GraphX :

- Appel Python : `GraphFrame(vertices, edges).pageRank(resetProbability=1.0 - alpha, maxIter=max_iter)` (mode par défaut `"max_iter"`) **ou** `.pageRank(resetProbability=1.0 - alpha, tol=tol)` (mode `"tol"`), **jamais les deux paramètres à la fois** (GraphFrames exige `maxIter` xor `tol`).
- Chaîne d'appel réelle vérifiée dans les sources officielles (`v0.9.0` et Spark `3.5.3`) :
  `graphframes.classic.graphframe.GraphFrame.pageRank` (Python) → `org.graphframes.GraphFrame.pageRank` (JVM) → `org.graphframes.lib.PageRank` (`gf_PageRank.scala`) → `graph.cachedTopologyGraphX` + `org.apache.spark.graphx.lib.PageRank.runWithOptions` (mode `max_iter`) ou `runUntilConvergenceWithOptions` (mode `tol`) → `normalizeRankSum` (SPARK-18847) → `GraphXConversions.fromGraphX(..., vertexNames=Seq("pagerank"), edgeNames=Seq("weight"))`.
- Colonnes de `gf_out.vertices` : `["id", "pagerank"]`. Alignement strict sur les identifiants `0..N-1` (`_align_and_normalize_raw_ranks` : exactement `N` identifiants uniques dans `[0, N)`, valeurs finies, non négatives, somme brute `> 0`).
- **Convention d'arêtes identique au from-scratch** : `(src, dst)` signifie que `src` cite `dst` et que le rang circule de `src` vers `dst` (comme `Q = D_out^{-1} adj` puis `Q^T r` dans `pagerank_scratch.py`). Tous les `N` sommets (`spark.range(0, n)`) sont fournis dans `vertices` (isolés et pendants inclus). Les arêtes sont castées en `long`, filtrées à `[0, n)` et dédupliquées (`dropDuplicates(["src", "dst"])`), ce qui correspond exactement à la matrice CSR binaire du from-scratch.
- Paramètres : `alpha = 0.85` donc `resetProbability = 1 - alpha = 0.15` (GraphX nomme `resetProbability` — et `alpha` dans sa doc — la probabilité de téléportation).
- **Artefacts produits** (uniquement dans `cfg.path("processed_dir")`) :
  - `graphframes_pagerank.npy` : vecteur `float64` de taille `N`, **normalisé à somme = 1** ;
  - `graphframes_pagerank_report.json` : rapport détaillé (`sum_after_normalization`, `raw_ranks_sum_before_normalization`, `converged_reported_by_graphx: null`, `residual_l1_google_post_run`, SHA-256/SHA-1 du jar, temps mesurés…) ;
  - `graphframes_vs_scratch_pagerank.json` : comparaison L1/L2/max abs, Spearman, top-10/top-100, comparaison au from-scratch quasi exact (`tol * 1e-4` bornée à `1e-10`, `max_iter * 10` min. 1000), lecture seule de `global_pagerank.npy` s'il existe, `dead_end_analysis`, `dead_end_handling_explanation` et validation croisée NetworkX (`nx.pagerank`) si activée.
- **Libération mémoire et caches GraphX** : le `finally` dépersiste `gf_out` (`unpersist(True)`), `gf_in` (`cachedTopologyGraphX`), **tous les RDD persistés créés pendant l'appel** via `_unpersist_rdds_created_after` (obligatoire car GraphX laisse en cache le dernier `rankGraph` intermédiaire après `normalizeRankSum`, et en mode `tol` le `pagerankGraph.cache()` de Pregel), ainsi que `out_deg_df`, `all_vertices`, `clean_edges`, puis appelle `System.gc()`. En production (`run_graphframes_comparison` lancé via CLI), la session Spark créée pour l'occasion est aussi arrêtée en `finally` (`owns_session`).
- `scripts/run_pipeline.py` **n'a pas eu besoin d'être modifié** : le stage `--stage graphframes` appelle déjà `stage_graph_graphframes` → `run_graphframes_comparison(cfg, with_networkx=not args.no_library_pr)` avec les gardes `ensure_safe_output_dir`, `spark.enabled` et `resolve_java_home` appropriées.

## 3. Analyse honnête des *dead ends* et des différences avec le from-scratch

### 3.1 Ce que fait réellement GraphX (vérifié dans `spark_PageRank.scala` et `Pregel.scala` de Spark 3.5.3)

1. **Pas de redistribution de la masse des nœuds pendants à chaque pas** :
   - Dans `pagerank_scratch.py`, à chaque itération on calcule `next_r = alpha * (Q^T r + dangling_mass * v) + (1 - alpha) * v` (où `dangling_mass = sum(r[pendants])`) : la masse perdue par les sommets sans arête sortante est **redistribuée selon le vecteur de téléportation `v` à chaque itération**.
   - Dans GraphX (`runUpdate` de `PageRank`), un sommet de degré sortant nul **n'émet aucun message** ; un tel sommet ne reçoit donc que ses éventuels messages entrants plus la téléportation. La masse « perdue » dans les puits n'est pas réinjectée à chaque pas. La somme des rangs **non normalisés** n'est donc **pas** conservée égale à 1 pendant les itérations.
2. **Initialisation différente** :
   - From-scratch : `r_0 = v = 1/N` (somme initiale = 1).
   - GraphX `max_iter` (`runWithOptions`) : initialisation de tous les rangs à **`1.0`** (somme initiale = `N`), mise à jour `PR_{t+1} = resetProb + (1 - resetProb) * (messages normalisés par degré sortant entrants)` pendant **exactement `maxIter` pas**, sans test de convergence.
   - GraphX `tol` (`runUntilConvergenceWithOptions`, Pregel) : démarre à `oldPR = 0` avec `initialMessage = resetProb / (1 - resetProb)`, met à jour `newPR = oldPR + (1 - resetProb) * msgSum` et n'envoie de message que si l'incrément local dépasse **`tol` strictement**. Arrêt quand aucun sommet n'a de message à envoyer.
3. **Somme brute après `pageRank()` = `N`, pas 1** :
   - À la fin, GraphX appelle `normalizeRankSum` (SPARK-18847) qui **met la somme des rangs à `N`** (et non à 1) en multipliant par `N / sum(raw_ranks)`.
   - Notre module **normalise ensuite explicitement à somme 1** (`r = pagerank / sum(pagerank)`), conformément à la demande, et consigne la somme brute avant normalisation (`raw_ranks_sum_before_normalization`, attendue ≈ `N`).
4. **Cas limite des graphes entièrement pendants (0 arête)** :
   - Vérifié expérimentalement : pour `N` sommets isolés sans aucune arête (`maxIter=10`), les rangs bruts valent `[1.0, ..., 1.0]` ; après `normalizeRankSum` (somme `N`) puis notre normalisation (somme 1), on obtient **exactement `[1/N, ..., 1/N]`** (distribution uniforme). Le nœud isolé de `tiny_adj` reçoit lui aussi une masse non nulle.

### 3.2 Pourquoi les distributions finales normalisées convergent vers la même distribution, et d'où viennent les écarts mesurés

- **Équivalence algébrique au point fixe exact** : soit `g` un point fixe de l'opérateur GraphX (`g = resetProb * 1 + alpha * Q^T g`) pour un graphe d'`N` sommets. Comme `Q^T` est substochastique (`||Q^T x||_1 <= ||x||_1` avec perte uniquement sur les pendants), l'opérateur `alpha Q^T` est une contraction stricte en norme L1 pour `alpha = 0.85 < 1` → point fixe **unique**. En posant `r* = g / sum(g)` et `s* = resetProb * N / sum(g)` (constante), on obtient `r* = alpha * Q^T r* + s* * 1`, qui est exactement le point fixe de Google `r* = alpha Q^T r* + alpha * dangling_mass(r*) * v + (1 - alpha) * v` avec `v = 1/N` et `alpha * dangling_mass(r*) + (1 - alpha) = s*` (par conservation de la masse au point fixe). **Donc, à convergence exacte et après normalisation à somme 1, les distributions GraphX normalisées et from-scratch sont mathématiquement identiques**, malgré l'absence de redistribution explicite des pendants à chaque pas.
- **D'où viennent alors les différences numériques observées ?**
  1. **Itérations finies / transitoire** : l'initialisation (`1.0` par sommet pour GraphX `max_iter` contre `1/N` pour le from-scratch) et l'absence de redistribution des pendants à chaque pas font que les *trajectoires* temporelles diffèrent (vitesse de convergence légèrement différente, pic de masse différent sur les pièges araignées / dangling nodes en début de calcul). En mode `max_iter`, on s'arrête à `maxIter` fixé, **même si la convergence n'est pas atteinte**.
  2. **Critère d'arrêt différent (et non borné) en mode `tol`** : GraphX `tol` teste un **seuil local sur l'incrément de chaque sommet** (`delta > tol` strictement, sur des rangs d'échelle initiale 1, non normalisés à chaque pas), et **non le L1 global** `||r_{t+1} - r_t||_1` du from-scratch. De plus, le Pregel sous-jacent est lancé avec `maxIterations = Int.MaxValue` (`Pregel.scala` ligne 118) : **le mode `tol` de GraphX n'est pas borné par notre `max_iter`** (d'où l'importance de choisir `tol` raisonnable, ex. `1e-6`, et de privilégier `max_iter` pour un budget de calcul garanti).
  3. **Absence de rapport de convergence natif** : `GraphFrame.pageRank()` renvoie un GraphFrame de rangs — **ni booléen `converged`, ni nombre d'itérations réellement exécutées en mode `tol`, ni historique L1**. Nous ne les inventons **jamais** :
     - `converged_reported_by_graphx` vaut toujours `None` (JSON `null`) ;
     - `l1_errors` est toujours `[]` (pas d'historique L1 fourni) ;
     - `iterations_executed` vaut `max_iter` en mode `max_iter` (par construction de GraphX) et `None` en mode `tol` ;
     - nous mesurons honnêtement **après coup**, en Spark (`_compute_google_residual_spark`), le **résidu L1 de l'opérateur de Google** de notre from-scratch appliqué au vecteur normalisé obtenu : `residual_l1_google = || T_Google(r_normalisé) - r_normalisé ||_1` (avec redistribution des pendants). C'est une mesure objective de distance au point fixe Google, sans prétendre lire l'état interne de GraphX.
  4. **Comparaison à NetworkX** : `nx.pagerank` (`networkx 3.4.2`, méthode `_pagerank_scipy` par itérations de puissance) redistribue explicitement la masse des pendants (`dangling` vectorisé vers `personalization` uniforme) et s'arrête lorsque son erreur L1 atteint **`len(G) * tol`** (et non `tol` — piège documenté dans sa docstring et illustré chiffré en section 6.4). Elle sert de troisième point de comparaison indépendant (sur le run `full` déjà réalisé, NetworkX a convergé en `max_iter=100` en `4.75 s` avec une L1 de `6.519e-4` par rapport au from-scratch `tol=1e-6` à 57 itérations, et un recouvrement top-10 de `10/10`).

## 4. Incidents rencontrés pendant les tests, causes racines et correctifs (transparence complète)

Aucun test n'a été supprimé et **aucune assertion métier n'a été supprimée ni affaiblie**. Conformément aux consignes, nous avons arrêté uniquement les processus de test bloqués, gardé des tests GraphFrames petits (`maxIter` bas, peu d'appels `pageRank()` par session Spark, timeout explicite), et **non relancé les tests déjà validés** (exception explicite : les 2 tests Spark `tiny_adj` ont été rejoués au run 15b uniquement parce que le code de production commun `pagerank_graphframes` avait changé entre-temps pour la lecture unique de `vdf`).

### 4.1 Incident n°1 (premier run) : erreur de colonne `dst`/`id` dans le résidu Spark (corrigée)
- `_compute_google_residual_spark` agrégeait `in_sum` groupé par `"dst"` mais le joignait sur `"id"` → `AnalysisException` après le calcul GraphX (tests 7 et 8 en échec pour cette seule raison ; les 6 tests unitaires avaient passé).
- Correctif dans `src/graph/pagerank_graphframes.py` : `.select(F.col("dst").alias("id"), F.col("in_sum"))` avant la jointure. Sans rapport avec la mémoire.

### 4.2 Incident n°2 (run `15_pytest_graphframes_native.log`) : blocage du test 9 à `maxIter=200`
- **Ce qui a passé dans ce run** : `........` → les **8 premiers tests ont passé** (6 tests unitaires + `test_graphframes_native_pagerank_matches_scratch_and_cleans_rdds` avec `maxIter=40` et cas limite 4 isolés à `maxIter=10` donnant exactement `[0.25]*4` + `test_graphframes_native_pagerank_tol_mode_honest_reporting` avec `tol=1e-6`).
- **Ce qui bloquait** : le 9e test (`test_run_graphframes_comparison_writes_only_isolated_dirs`) utilisait alors `max_iter=200` sur une fixture `gf_spark` partagée en `scope="module"` ayant déjà exécuté plusieurs appels `pageRank()`. Le run est resté bloqué (plus de **3200 tâches Spark**, shuffle n°754, pics CPU de threads GC sans nouveaux fichiers shuffle pendant >90 s, RAM libre système tombée jusqu'à **229 Mo**) et a été **arrêté manuellement après 511,79 s** (en ne tuant que les processus de ce test : pytest PID 7024 et sa JVM enfant PID 5064). Après arrêt : **0 `java.exe` résiduel** et RAM libre revenue à >2,1 Go. Ce run partiel n'a pas été relancé tel quel.

### 4.3 Incident n°3 (run ciblé `15b_pytest_graphframes_restants.log`) : timeout de 300 s du test CLI à `max_iter=200` laissé dans son YAML
- **Périmètre du run 15b (6 tests ciblés, sans relancer les 6 tests unitaires déjà passés)** :
  - Les **3 tests Spark natifs ont tous PASSÉ** :
    - `test_graphframes_native_pagerank_matches_scratch_and_cleans_rdds` : **PASSED** (`maxIter=40` sur `tiny_adj` + 4 isolés à `maxIter=10` → `[0.25]*4`, refus non-DataFrame / colonnes invalides, non-fuite de RDD persistés). *Relancé ici uniquement parce qu'il exerce directement `pagerank_graphframes` dont la ligne `sum_dang_raw` avait été corrigée (lecture unique de `vdf`).*
    - `test_graphframes_native_pagerank_tol_mode_honest_reporting` : **PASSED** (`mode="tol"`, `tol=1e-6`, `iterations_executed is None`, `converged_reported_by_graphx is None`, L1 < `1e-4`, non-fuite de RDD). *Relancé pour la même raison (code de production commun modifié).*
    - `test_run_graphframes_comparison_writes_only_isolated_dirs` : **PASSED** (`max_iter` abaissé de 200 à 60, 1 seul appel `pageRank()` sur session neuve). Chiffres réels mesurés dans son rapport JSON :
      - `elapsed_total_graphframes_sec = 14,75 s` (appel `pageRank()` = `8,31 s`, `collect` + stats résiduel = `3,75 s`) ;
      - `raw_ranks_sum_before_normalization = 31,999999999999993` (`≈ N = 32`), `sum_after_normalization = 0,9999999999999998` ;
      - `residual_l1_google_post_run = 1,46e-16` (point fixe atteint à la précision machine, bien avant 60 pas) ;
      - `l1_difference` vs scratch (`tol=1e-9`, 16 itérations) = **`1,97e-10`** (assertion `< 1e-6` respectée avec une marge de 5000) ;
      - `max_absolute_difference = 1,83e-11` (assertion `< 1e-7`), `spearman_correlation = 1,0` (seuil `> 0,9999`), `top10_overlap = 10`, `top100_overlap = 32` ;
      - `l1_difference` vs scratch quasi exact (`tol=1e-13`) = `1,05e-14` ; `graphframes_vs_networkx_l1 = 2,19e-9` ;
      - sentinelle `global_pagerank.npy` (SHA-256 et `mtime_ns`) strictement intacte, exactement les 3 fichiers `graphframes_*` attendus créés, `_persisted_rdd_count` identique avant/après.
  - **Les 2 tests CLI de refus ont PASSÉ** (jamais exécutés jusqu'au bout auparavant) :
    - `test_cli_graphframes_refuses_when_spark_disabled` : **PASSED** (code retour `1`, message `preprocessing.spark.enabled`, aucun fichier `.npy` produit, aucun repli silencieux).
    - `test_cli_graphframes_refuses_protected_paths_before_spark` : **PASSED** (code retour `1`, message `protégé`, refus avant tout démarrage Spark).
  - **Le test 10 (`test_cli_stage_graphframes_isolated_search_config`) a ÉCHOUÉ par timeout à 300 s** :
    - `subprocess.TimeoutExpired` levé à 300 s (`max_iter` de son YAML était encore `200` sur 48 sommets et 146 arêtes uniques, `tol=1e-9`). Notre garde-fou `_run_cli_killing_tree_on_timeout` a alors exécuté `taskkill /F /T /PID` qui a **tué tout l'arbre de processus** (pas de `java.exe` orphelin après coup : vérifié `0 java.exe` et 2 615 Mo de RAM libre après la fin du run). Durée totale du run 15b : `415,19 s` (`1 failed, 5 passed`). Aucun blocage indéfini n'a eu lieu : le timeout demandé a fonctionné exactement comme prévu.

### 4.4 Pourquoi `maxIter=200` s'est montré si coûteux sur ce PC (preuves dans les sources officielles)
1. **Lignée GraphX non checkpointée et dépersistée à chaque pas** (`org.apache.spark.graphx.lib.PageRank.runWithOptions`, `spark_PageRank.scala` l. 193–204) :
   - À chaque itération : `rankGraph.cache()`, `prevRankGraph = rankGraph`, calcul de `rankGraph = runUpdate(...)`, `rankGraph.cache()`, matérialisation `rankGraph.edges.foreachPartition(x => {})`, puis **`prevRankGraph.vertices.unpersist()` et `prevRankGraph.edges.unpersist()`**.
   - Tous les graphes intermédiaires `0..N-2` sont donc **explicitement dépersistés**, sans checkpoint disque, tout en restant dans les `dependencies` RDD de l'état final. Toute perte/éviction de blocs (ou action sur un sous-plan non caché) oblige `DAGScheduler` à recomposer une chaîne de shuffles (`aggregateMessages`, `joinVertices` / `outerJoinVertices`) profonde de `maxIter` niveaux — phénomène de « tempête de recomputes » expliquant les centaines de shuffles et milliers de tâches observés sur un graphe de quelques dizaines de sommets.
2. **`normalizeRankSum` renvoie un graphe non caché** (`spark_PageRank.scala` l. 502–510) : il calcule `rankGraph.vertices.values.sum()` et `rankGraph.numVertices` (actions Spark supplémentaires sur cette chaîne) pour mettre la somme à `N` (SPARK-18847), puis retourne `rankGraph.mapVertices(...)` **non caché**. GraphFrames (`gf_PageRank.scala` l. 130–132) enveloppe ensuite le résultat par `GraphXConversions.fromGraphX`.
3. **Double lecture de `vdf` dans notre code initial** : nous lisions `gf_out.vertices` deux fois (jointure `left_anti` + `.first()` pour la masse des pendants, puis `collect()`), multipliant le risque de réévaluation de la lignée GraphX. **Correctif production (conservé)** : un seul `collect()` (`rows = vdf.select("id", "pagerank").collect()`), la masse brute des pendants étant calculée en Python à partir de cet unique `collect` et des `src` de **notre propre cache `out_deg_df` déjà matérialisé avant `pageRank()`**. C'est ce correctif qui a permis au test 9 (`max_iter=60`) de passer en **14,75 s** de bout en bout.
4. **Accumulation de JVM « stoppées » sous Windows avec PySpark 3.5.3** (confirmé dans le code PySpark installé) :
   - `SparkContext.stop()` (`pyspark/context.py` l. 646–670) arrête le `JavaSparkContext` mais **ne tue pas le processus JVM** : `pyspark/java_gateway.py` (l. 118–133) n'enregistre le `taskkill /f /t` de l'arbre `spark-submit.cmd`/`java` que dans un callback **`atexit`** (à la fin du processus Python pytest).
   - Résultat mesuré pendant le run 15b : une JVM d'un test Spark précédent (PID 4232, CPU totalement figé à `160,375 s`, RSS ~**890 Mo**) restait vivante à côté de la JVM du test CLI 10 (PID 23468, CPU croissant de `31,5 s` à `150,6 s`, RSS jusqu'à **1070 Mo**). Avec les autres processus Python sur une machine de 8 Go, la RAM libre est tombée à **234 Mo**, provoquant du thrashing GC / pagination Windows.

### 4.5 Corrections appliquées après le run 15b (tests petits, timeout, zéro affaiblissement)
- **Test 10 (`test_cli_stage_graphframes_isolated_search_config`)** :
  - `max_iter` de son YAML isolé abaissé de **`200` à `40`** (respect de la consigne « low maxIter »). Vérification mathématique préalable en NumPy pur (sans JVM) de l'itération exacte GraphX `PR_{t+1} = 0,15 + 0,85 Q^T PR_t` depuis `1.0` puis mise à somme `N` sur **le graphe exact du test 10** : le scratch `tol=1e-9` converge en **18 itérations**, et GraphX atteint à `max_iter=40` un écart L1 théorique vs scratch de **`1,41e-10`** et un résidu L1 Google de `1,72e-15` → très largement sous le seuil `1e-6`.
  - **Assertions et timeouts strictement inchangés** : `returncode == 0`, `l1_difference < 1e-6`, `top10_overlap == 10`, `graphframes_sum == pytest.approx(1.0, abs=1e-12)`, `graphframes_raw_sum_before_normalization == pytest.approx(num_nodes, rel=1e-6)`, non-création de `global_pagerank.npy`, timeout sous-processus `300 s`, watchdog `_test_timeout_guard` `330 s` et nettoyage `taskkill /F /T` de tout l'arbre en cas de timeout.
- **Teardown de la fixture `gf_spark`** : après `spark.stop()` + `gc.collect()`, fermeture de la gateway Py4J et terminaison du processus OS de la JVM (`taskkill /F /T` sur Windows via `gateway.proc.pid`, exactement la méthode utilisée par l'`atexit` de PySpark ; `terminate`/`kill` hors Windows), remise à `None` des références `SparkContext._active_spark_context`, `_gateway`, `_jvm`, `SparkSession._instantiatedSession`, `_activeSession`. Toute anomalie de nettoyage émet un `warnings.warn` explicite (jamais de `try/except: pass` silencieux). *Transparence : les tests 7, 8 et 9 ont été validés au run 15b avec l'ancien teardown (`spark.stop()` + `gc.collect()`) ; comme ni leur corps, ni leurs paramètres (`maxIter` 40, 10, `tol=1e-6`, `max_iter` 60), ni aucune de leurs assertions n'ont changé depuis leur passage, nous ne les avons pas relancés.*
- **Rappel des autres réglages de tests (inchangés depuis leur passage)** : `gf_spark` en `scope="function"` (au plus 2 appels `pageRank()` par session : `maxIter=40` puis `maxIter=10` pour le test `tiny_adj`, et **1 seul appel `pageRank()`** par session pour les tests `tol` et comparaison 32 nœuds), fixture `_test_timeout_guard` (`threading.Timer` 240 s par test Spark, sans installer `pytest-timeout` qui n'est pas présent).

## 5. Résultats des tests `pytest` (état consolidé sans relancer ce qui a passé)

### 5.1 Tests unitaires (sans JVM) — PASSÉS (non relancés, leur code n'a pas changé depuis)
Validés dans `15_pytest_graphframes_native.log` (8 premiers points `........`) :
- `test_resolve_graphframes_paths_missing_jar_raises` : **PASS**
- `test_resolve_graphframes_paths_missing_python_bindings_raises` : **PASS**
- `test_graphframes_parameter_validation_without_spark` : **PASS**
- `test_align_and_normalize_raw_ranks_strict` : **PASS**
- `test_run_graphframes_comparison_refuses_non_spark_config` : **PASS**
- `test_compare_rank_vectors_metrics` : **PASS**

### 5.2 Tests Spark/GraphFrames natifs et tests CLI de refus — PASSÉS (journal `15b_pytest_graphframes_restants.log`)
- `test_graphframes_native_pagerank_matches_scratch_and_cleans_rdds` : **PASS** (également passé au run précédent avec `maxIter=40`)
- `test_graphframes_native_pagerank_tol_mode_honest_reporting` : **PASS** (également passé au run précédent)
- `test_run_graphframes_comparison_writes_only_isolated_dirs` : **PASS** (après passage à `max_iter=60`, lecture unique de `vdf` et session neuve — métriques détaillées en 4.3)
- `test_cli_graphframes_refuses_when_spark_disabled` : **PASS**
- `test_cli_graphframes_refuses_protected_paths_before_spark` : **PASS**

Soit **11 tests sur 12** de `tests/test_graphframes_pagerank.py` validés à ce stade (le 12e, test 10, avait échoué uniquement par timeout à `max_iter=200`, puis a été validé seul à `max_iter=40` en 5.3 → **12/12 au total**).

### 5.3 Test CLI complet `test_cli_stage_graphframes_isolated_search_config` après passage à `max_iter=40` — PASSÉ
Journal `15c_pytest_graphframes_test10_cli.log` (exécuté seul dans son propre processus pytest pour qu'aucune JVM inactive antérieure ne consomme de RAM) :
- Résultat pytest : **`1 passed in 105.68s (0:01:45)`**, `EXIT_CODE: 0`, `WALL_SEC = 122,55 s` du processus complet.
- RAM libre système minimale pendant tout ce run (monitoring toutes les ~5 s) : **1 279 Mo** (contre **234 Mo** au run 15b où une JVM inactive d'un test précédent restait résidente). Cela confirme expérimentalement le rôle déterminant de l'accumulation des JVM inactives sous PySpark/Windows.
- Métriques réelles lues dans le JSON produit par le stage CLI isolé (`tmp_path` sous `%TEMP%\pytest-of-Asma Benhenia\pytest-43\...`, supprimé par pytest lors du nettoyage périodique des anciens dossiers tmp mais valeurs relevées immédiatement après le test) :
  - `max_iter = 40`, `num_nodes = 48`, `l1_difference = 1,410289e-10` (seuil `< 1e-6` inchangé — exactement la valeur `1,41e-10` prédite par la simulation NumPy indépendante) ;
  - `top10_overlap = 10` (seuil `== 10`), `graphframes_sum = 1.0` (seuil `abs=1e-12`), `graphframes_raw_sum_before_normalization = 48.0` (exactement `N = 48`, seuil `rel=1e-6`) ;
  - `residual_l1_google_post_run = 1,71e-15` ;
  - temps appel `pageRank()` = `21,31 s`, temps total GraphFrames (avec résidu Spark et `collect`) = `50,38 s` (largement sous les timeouts de `300 s` et `330 s`, qui n'ont pas eu à se déclencher) ;
  - aucun `global_pagerank.npy` créé dans `processed_dir` isolé.

### 5.4 Synthèse du fichier `tests/test_graphframes_pagerank.py` (12 tests au total)
Les **12 tests sur 12** du fichier `tests/test_graphframes_pagerank.py` ont passé (vérifiés sans relancer ceux dont ni le code testé ni les assertions n'ont changé) :
- 6 tests unitaires passés dans `15_pytest_graphframes_native.log` (non relancés depuis, code de production concerné non modifié) ;
- 3 tests Spark natifs + 2 tests CLI de refus passés dans `15b_pytest_graphframes_restants.log` (5 passés, 1 timeout sur test 10 alors à `max_iter=200`) ;
- 1 test CLI complet (`test_cli_stage_graphframes_isolated_search_config`) passé isolément dans `15c_pytest_graphframes_test10_cli.log` après passage à `max_iter=40`.

### 5.5 Suite complète du dépôt (hors `test_graphframes_pagerank.py` déjà intégralement validé) — PASSÉE (`75 passed, 6 deselected`)

- **Commande exécutée une seule fois** (sans `SEARCH_CONFIG`, `JAVA_HOME` ni `SEARCH_SPARK_JAVA_HOME`) : `python -m pytest -q -ra --tb=short --ignore=tests/test_graphframes_pagerank.py` (avec `addopts = -m "not integration"` de `pytest.ini` automatiquement appliqué).
- **Journal** : `logs_runs/17_pytest_suite_hors_graphframes.log` (`EXIT_CODE: 0`), et résumé global de séquence `18_resume_final_verifications.json` (`step3_pytest_rc = 0`, `java_after_step3 = 0`).
- **Résultat exact de pytest** :
  ```
  75 passed, 6 deselected, 6 warnings in 699.28s (0:11:39)
  ```
  - Durée murale du processus supervisé (`run_monitored.py`) : `WALL_SEC = 717,49 s` (lancé à `15:50:51`, terminé à `16:02:49`, très en deçà du timeout externe de `1 800 s`) ; `step3_pytest_wall_sec = 717,77 s` côté orchestrateur.
  - Mémoire pendant ce run : `MIN_COMMIT_AVAIL_MB = 1 850`, `MIN_RAM_AVAIL_MB = 283` (le minimum de RAM libre est transitoire et correspond aux phases Spark/SearchEngine des tests existants du dépôt — tout s'est terminé sans erreur avec code retour `0`). À noter aussi pour le test 20 000 (étape 2) : `MIN_RAM_AVAIL_MB = 434` en pic mémoire mais succès complet sans swap bloquant.
  - Les `6 warnings` sont uniquement des `DeprecationWarning: distutils Version classes are deprecated` émis par PySpark (`pyspark/sql/pandas/utils.py:37`, `LooseVersion`) pendant `test_spark_collocations_pmi_parity_and_types` — aucun avertissement lié à GraphFrames.
  - Les `6 deselected` correspondent aux tests marqués `@pytest.mark.integration` exclus par la configuration standard existante `addopts = -m "not integration"` de `pytest.ini` (tests lourds sur données réelles, non modifiés et non contournés). Comparaison avec l'ancien run complet de référence du dépôt (`12_pytest_full.log` : `70 passed, 6 deselected`) : le dépôt comptait depuis 5 tests non marqués `integration` supplémentaires hors GraphFrames, qui passent tous (`75` au lieu de `70`, `0` échec).
  - **Processus Java après l'étape** : `java_after_step1 = 0`, `java_after_step2 = 0`, `java_after_step3 = 0`, et `java.exe` compté après toute la séquence = **0** (la JVM de test Spark du dépôt, PID 11836, a été proprement terminée à la fin de pytest via l'arbre de son processus).

### 5.6 Total consolidé global de la suite par défaut `pytest.ini` (`-m "not integration"`)
- Nombre total de tests de `tests/test_graphframes_pagerank.py` confirmé par `pytest --collect-only -q tests/test_graphframes_pagerank.py` (sans démarrer de JVM, `collect_only_graphframes_rc = 0`) : **12 tests collected**.
- **12 / 12 passés** pour `tests/test_graphframes_pagerank.py` (détail et correspondance test ↔ journal en 5.1 à 5.4).
- **75 / 75 passés** (`75 passed`, `6 deselected`) pour tout le reste du dépôt (5.5).
- **Bilan consolidé : 87 tests passés, 6 désélectionnés (`integration`), 0 échec, 0 erreur** — c'est-à-dire exactement le résultat attendu d'un `pytest` complet à la racine du dépôt avec `pytest.ini`, obtenu **sans jamais relancer un test déjà validé sur un code inchangé**.

## 6. Test réel sur l'échantillon de développement 20 000 en environnement isolé — RÉUSSI (`EXIT_CODE: 0`)

- **Commande et configuration réellement exécutées** (journal `logs_runs/16_graph_graphframes_pagerank_builtin.log`, résumé structuré `16_verification_protection.json`) :
  `python scripts/run_pipeline.py --mode dev --stage graphframes` avec `SEARCH_CONFIG = <iso>/config_stepB.yaml` (configuration **non modifiée** : `graph.max_iter = 100`, `graph.tol = 1e-6`, `alpha = 0.85`, Spark `enabled: true, master: local[2], driver_memory: 1g, shuffle_partitions: 8`), `JAVA_HOME` et `SEARCH_SPARK_JAVA_HOME` retirés (Java 8 `1.8.0_481` détecté automatiquement). NetworkX actif (pas de `--no-library-pr`).
- **Environnement isolé** : `<iso> = C:\Users\Asma Benhenia\AppData\Local\Temp\semantic_search_stepB_tests\run20k_20270101_092752`, hors dépôt. Arêtes d'entrée `<iso>/parquet/edges.parquet` de l'échantillon 20 000 documents : **15 974 arêtes uniques** (`num_edges_csr_nnz = 15974`, `num_edges_unique_spark = 15974`, `invalid_references_removed = 0`, 0 doublon retiré). Espace de sommets complet OGB conservé comme dans `build_citation_graph` : **`num_nodes = 169 343`** résolus via `dataset.expected_nodes` de la config active (pas de `node_features.npy` dans ce dossier isolé), dont **160 902 nœuds pendants (95,0154 %)** et **8 441 nœuds non pendants**.
- **Protections vérifiées par SHA-256 + taille + `mtime_ns` avant/après (`ok = True`)** :
  - **Projet intact** : 0 ajout, 0 suppression, 0 modification dans `data/`, `results/` (dont `results/full/` et son run complet préservé), `models/`, `indexes/` du dépôt (**117 fichiers** du projet hachés en SHA-256, dont **27 fichiers dans `results/full`**, et **98 fichiers** préexistants dans `<iso>` hors `logs_runs` comparés avant/après).
  - **Périmètre `<iso>` respecté à la lettre** : seuls les **3 fichiers attendus** ont été créés (`processed/graphframes_pagerank.npy`, `processed/graphframes_pagerank_report.json`, `processed/graphframes_vs_scratch_pagerank.json`) et **un seul fichier existant complété** (`logs/pipeline.log`). Aucune autre suppression ni modification (et pas de `config_stepB.yaml` modifié).
  - **Sentinelle `global_pagerank.npy` de `<iso>/processed/` strictement identique** (SHA-256 et `mtime_ns` inchangés ; comparée en lecture seule `mmap_mode="r"`, `global_pagerank_npy_modified: false` dans le rapport).
  - Temps total de l'étape pipeline : **118,44 s** (`WALL_SEC` du processus complet avec supervision : `137,79 s`, `EXIT_CODE: 0`).

### 6.1 Résultats de `GraphFrame.pageRank()` natif (mode `max_iter`, `resetProbability = 0.15`, `maxIter = 100`)

| Métrique | Valeur réelle mesurée |
|---|---|
| Moteur | `GraphFrame.pageRank` (GraphFrames `0.9.0-spark3.5` → GraphX `PageRank.runWithOptions`) |
| Jar / intégrité | SHA-1 `5b218c7135aa54607c19809828c5cfeaa7f31077` (`graphframes_jar_sha1_matches_maven_official = true`) |
| Sommets `N` / arêtes uniques | **169 343** / **15 974** |
| Nœuds pendants | **160 902** (`95,0154 %`) |
| `alpha` / `resetProbability` | `0.85` / `0.15` |
| `iterations_executed` | **100** (fixé par `maxIter` — mode `max_iter` sans test d'arrêt précoce) |
| `converged_reported_by_graphx` | **`null` (Python `None`)** — aucun booléen de convergence inventé |
| **Somme brute avant notre normalisation** (`raw_ranks_sum_before_normalization`) | **`169343,00000023775`** (`≈ N = 169 343` : `normalizeRankSum` SPARK-18847) |
| **Somme après notre normalisation** (`sum_after_normalization`) | **`0,9999999999999999`** (cible 1 atteinte à la précision machine `float64`) |
| Valeurs min / max du vecteur normalisé | min `5,292615e-6` / max `0,01947458` |
| **Résidu L1 Google mesuré après coup** (`residual_l1_google_post_run`) | **`2,8411e-10`** (`residual_l1_lt_tol = true` car `< 1e-6`) |
| Temps appel `pageRank()` / `collect` + résidu Spark / total GraphFrames | `60,43 s` / `11,79 s` / `89,90 s` |
| RDD internes GraphX/GraphFrames nettoyés en `finally` | **9** RDD persistés internes créés pendant `pageRank()` et encore présents dans `getPersistentRDDs()` ont été dépersistés par `_unpersist_rdds_created_after` (ligne de log exacte : `RDD GraphX dépersister=9`), en plus de `gf_in`, `gf_out` et de nos propres DataFrames Spark dépersistés séparément (`_safe_unpersist`) — sans toucher aux caches antérieurs à l'appel |

### 6.2 Comparaison honnête avec le PageRank from-scratch (`alpha = 0,85`, conservé sans modification) et référence quasi exacte

- **From-scratch avec la config (`tol = 1e-6`, `max_iter = 100`)** : converge en **58 itérations**, erreur L1 finale `||r_{t+1} - r_t||_1 = 9,399e-7` (`converged = True`), en **0,70 s**.
- **From-scratch de référence quasi exacte (`tol = 1e-10`, `max_iter = 1000`)** : converge en **111 itérations**, erreur L1 finale `9,850e-11`, en **1,50 s**.

| Comparaison | L1 | L2 | Max absolue | Spearman | Top-10 | Top-100 |
|---|---|---|---|---|---|---|
| **GF (100 iters) vs scratch config (`tol=1e-6`, 58 iters)** | `4,9772e-6` | `1,6183e-6` | `1,1504e-6` | `0,99999999991` | **10 / 10** | **100 / 100** |
| **GF (100 iters) vs scratch quasi exact (`tol=1e-10`, 111 iters)** | **`5,5921e-10`** | `1,8475e-10` | `1,7151e-10` | `0,99999999990` | **10 / 10** | **100 / 100** |
| **Scratch config (58 iters) vs scratch quasi exact** | `4,9767e-6` | `1,6182e-6` | `1,1503e-6` | `0,99999999986` | **10 / 10** | **100 / 100** |

- **Lecture honnête et très instructive de cet écart de `4,98e-6`** :
  1. L'écart L1 `4,9772e-6` entre GraphFrames et le from-scratch de config n'est **pas** une erreur de GraphFrames : il provient presque entièrement du **critère d'arrêt `tol = 1e-6` du from-scratch**, qui s'arrête à **58 itérations** alors qu'il reste lui-même à **`4,9767e-6`** L1 de la distribution exacte. (Le critère du from-scratch est le pas `||r_{t+1} - r_t||_1 < 1e-6`, qui borne l'erreur vers le point fixe par `~alpha/(1-alpha) * 1e-6 ≈ 5,67e-6` — exactement l'ordre de grandeur `4,98e-6` mesuré !)
  2. GraphFrames, qui exécute en mode `max_iter` **exactement 100 itérations sans s'arrêter à `tol=1e-6`**, est quant à lui à **`5,59e-10`** L1 de la référence quasi exacte — soit **près de 9 000 fois plus proche du point fixe** que le from-scratch arrêté à sa tolérance `1e-6`. Les deux distributions normalisées s'accordent en revanche à **`10/10`** pour le top-10 et **`100/100`** pour le top-100, avec un Spearman de **`0,9999999999`**.
  3. Par rapport au `global_pagerank.npy` existant dans `<iso>` (produit par le from-scratch de config, donc `scratch_l1_difference = 0.0`), GF s'écarte de `graphframes_l1_difference = 4,9772e-6` L1 — pour la même raison de tolérance d'arrêt.

### 6.3 Analyse détaillée des *dead ends* (95 % de nœuds pendants !) sur ce test réel

- `dangling_nodes = 160 902`, `non_dangling_nodes = 8 441`, `dangling_fraction = 0,950154` (sous-graphe 20k très creux : la quasi-totalité des arêtes sortantes pointe vers des papiers hors de l'échantillon des 20 000, ou des nœuds pendants dans l'espace complet de `N`).
- Masse totale portée par les nœuds pendants après normalisation à somme 1 :
  - **GraphFrames** : `0,87796155` (87,80 %) ; **From-scratch** : `0,87796380` (87,80 %) → écart absolu de masse des pendants de seulement **`2,25e-6`** ;
  - **Masse des nœuds non pendants** : GF `0,12203845` vs scratch `0,12203620` (écart `2,25e-6` compensé à l'unité près, comme l'exige la conservation de la masse à somme 1) ;
  - **Rang moyen d'un nœud pendant** : GF `5,456499e-6` vs scratch `5,456513e-6` (proche de la moyenne uniforme `1/N = 5,9057e-6`, légèrement inférieure car une partie de la téléportation est captée par les sommets non pendants très cités) ;
  - **Rang moyen d'un nœud non pendant** : GF `1,445782e-5` vs scratch `1,445755e-5` (`≈ 2,45 × 1/N`).
- **Interprétation physique sur ce cas extrême (95 % de pendants)** : les nœuds pendants ne diffusent aucun rang par leurs arêtes sortantes pendant les itérations GraphX ; la masse qui leur revient (en tant que cibles d'arêtes) reste « bloquée » en eux jusqu'à la fin des 100 pas au lieu d'être réinjectée à chaque pas selon `v`. Pourtant, après 100 itérations (largement au-delà des ~111 pas nécessaires au scratch pour atteindre `1e-10`), la normalisation finale (`normalizeRankSum` puis `r / sum(r)`) ramène les deux opérateurs au **même point fixe unique de Google** (`87,796 %` de masse sur les pendants dans les deux cas), confirmant numériquement l'équivalence algébrique démontrée en section 3.2.

### 6.4 Point important sur la validation croisée NetworkX (`networkx_crosscheck` dans le JSON) — piège `N * tol` de NetworkX

- Dans le JSON du test 20 000, `networkx_crosscheck` affiche `graphframes_vs_networkx_l1 = 0,12449` (`max_abs = 0,01898`, Spearman `= 0,99997`, temps `0,33 s`), mais **`scratch_vs_networkx_l1 = 0,12448`** : **l'écart est identique entre NetworkX et notre from-scratch** (qui concordent pourtant entre eux à `5e-6` près).
- **Cause exacte vérifiée dans le code et la docstring officielle de `networkx 3.4.2` installé** (`nx.pagerank` → `_pagerank_scipy`) : la docstring précise explicitement que *« the iteration will stop after a tolerance of `len(G) * tol` is reached »*. Notre fonction utilitaire partagée `pagerank_networkx` (`src/graph/pagerank_library.py`, non modifiée) passe `tol = tol_val` (`1e-6`), ce qui fait que NetworkX teste son erreur L1 contre **`N × tol = 169 343 × 1e-6 = 0,1693`** ! NetworkX s'arrête alors dès que son L1 descend sous `0,169` (avant d'avoir diffusé la masse dans les hubs : son rang max vaut encore `0,00111` contre `0,01947` à convergence — d'où `max_abs ≈ 0,01898`).
- **Vérification indépendante immédiate** (sans modifier `pagerank_library.py` ni le code validé de `pagerank_graphframes.py`, en calcul direct en 0,3 s sur le même `edges.parquet` isolé) :
  - Avec `nx.pagerank(G, alpha=0.85, tol=1e-12, max_iter=500)` (seuil `N×tol = 1,69e-7`), NetworkX converge réellement : son rang max devient `0,019474375` (contre `0,019474577` pour GF) et **l'écart L1 entre `GraphFrame.pageRank` normalisé et NetworkX converge vers `8,83e-7` au lieu de `0,1245`**.
- **Conséquence pour la lecture des sorties et pour Kaggle** :
  - Les chiffres pertinents de validation de GF dans `graphframes_vs_scratch_pagerank.json` sont la comparaison au from-scratch (`l1_difference`, `vs_scratch_quasi_exact.l1_difference`) et `residual_l1_google_post_run`.
  - Lorsque vous exécuterez les cellules Kaggle K3/K4 sur `N = 169 343` avec `tol = 1e-6`, le sous-objet `networkx_crosscheck` affichera lui aussi un `graphframes_vs_networkx_l1` de l'ordre de `0,1` (`N×tol = 0,169`) : ce n'est **ni un bug de GraphFrames ni un désaccord de point fixe**, mais le seuil `len(G)*tol` de `nx.pagerank` combiné à `tol=1e-6` passé tel quel par `pagerank_networkx`. Si vous souhaitez plus tard aligner `networkx_crosscheck` sur un vrai seuil L1 `1e-6` (hors périmètre de cette validation pour ne pas modifier un module déjà validé et commité par vos soins), il suffirait de passer `tol = tol_val / num_nodes_val` (ou `min(tol_val, 1e-9) / num_nodes_val`) à `pagerank_networkx` dans `run_graphframes_comparison` — non appliqué ici volontairement.

## 7. Cellules Kaggle exactes — uniquement le stage `graphframes` sur le graphe complet

Ces cellules exécutent **uniquement** le `pageRank()` natif GraphFrames/GraphX (et la comparaison au from-scratch / NetworkX incluses dans ce stage) sur le graphe complet de **169 343 sommets et 1 166 243 arêtes**, sans refaire le pipeline complet.

**Garanties de sécurité intégrées aux cellules :**
- Ne lancent **ni** `preprocess`, **ni** `textmining`, **ni** `embeddings`, **ni** `graph`, **ni** `run_experiments.py`.
- Ne modifient **jamais** `/kaggle/working/out` (ni `edges.parquet`, ni `global_pagerank.npy`, ni `dataset_report.json`) ni les dossiers de sortie du dépôt `/kaggle/working/projet`.
- Aucun `pip install graphframes`, aucun Ivy (`--packages`), aucune installation de `grpcio-status` (`protobuf` de l'environnement reste intact). Deux téléchargements HTTP officiels sont effectués par `requests` et vérifiés : le jar Maven Central officiel (SHA-1 vérifié contre `5b218c7135aa54607c19809828c5cfeaa7f31077`, valeur officielle Maven et mesurée localement) et l'archive des sources officielles GitHub `v0.9.0` (seuls les fichiers sous `graphframes-0.9.0/python/` sont extraits via `zipfile` de la bibliothèque standard). **L'option Internet de Kaggle doit être activée** (ainsi que pour les données brutes SNAP en Cas B si elles sont absentes).
- Pourquoi le jar seul suffit côté dépendances : le POM Maven officiel de `graphframes-spark3_2.12:0.9.0-spark3.5` ne déclare en portée `compile` que `org.scala-lang:scala-library:2.12.18` (déjà présente dans PySpark 3.5.3) ; Spark et SLF4J sont en portée `provided` (fournis par PySpark 3.5.3 installé par `requirements.txt`).
- **Prérequis de code** : la version modifiée de `src/graph/pagerank_graphframes.py` (contenant `GraphFramesPageRankResult` et l'appel `gf_in.pageRank(...)`, et non l'ancienne boucle `aggregateMessages`) doit être présente dans `/kaggle/working/projet`. **Bonne nouvelle** : votre commit local **`0531c38`** (HEAD actuel, comme `4619166` avant lui) contient déjà exactement ce fichier de production (vérifié identique à l'octet près au fichier validé sur disque), ainsi que `tests/test_graphframes_pagerank.py` finalisé. Il suffit donc, **de votre côté**, soit de `git push` votre branche vers GitHub puis de laisser la Cellule K1 cloner le dépôt, soit de téléverser directement votre `src/graph/pagerank_graphframes.py` local sur Kaggle dans `/kaggle/working/projet/src/graph/` après la Cellule K1. La cellule **K2** vérifie explicitement le code présent et s'arrête en erreur s'il ne contient pas `pageRank()` natif.

### Cellule K1 — Environnement Kaggle de base (identique à la Cellule 1 de `notebooks/kaggle_full_run.ipynb` ; à ne pas relancer si la session l'a déjà exécutée et que le dépôt cloné contient déjà le fichier modifié)

```python
!apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless
# ATTENTION : ce 'rm -rf' supprime /kaggle/working/projet et le reclone depuis GitHub.
# Ne l'exécuter que si vous avez pushé vos modifications sur GitHub, ou si vous téléverserez
# ensuite src/graph/pagerank_graphframes.py modifié dans /kaggle/working/projet/src/graph/.
!rm -rf /kaggle/working/projet
!git clone -q https://github.com/asmabenhenia/Moteur-de-Recherche-S-mantique-Multi-Paradigmes-et-Ordonnancement-par-Graphes /kaggle/working/projet
!pip install -q uv
!uv venv -q /tmp/venv --python 3.10
!uv pip install -q -p /tmp/venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
!uv pip install -q -p /tmp/venv/bin/python -r /kaggle/working/projet/requirements.txt
!/tmp/venv/bin/python -m nltk.downloader stopwords wordnet omw-1.4
```

### Cellule K2 — Runtime GraphFrames officiel sans `pip` (jar Maven SHA-1 vérifié + bindings Python officiels `v0.9.0`)

```python
import hashlib, io, os, shutil, subprocess, zipfile
from pathlib import Path
import requests
import yaml

PY = "/tmp/venv/bin/python"
REPO = Path("/kaggle/working/projet")
os.chdir(str(REPO))
os.environ.pop("PYTHONPATH", None)
os.environ["MPLBACKEND"] = "Agg"
os.environ["SEARCH_SPARK_JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

# 0) Vérifier que le code cloné/téléversé est bien la version native GraphFrame.pageRank()
code_gf = (REPO / "src" / "graph" / "pagerank_graphframes.py").read_text(encoding="utf-8")
if "GraphFramesPageRankResult" not in code_gf or "gf_in.pageRank(" not in code_gf:
    raise RuntimeError(
        "La version modifiee de src/graph/pagerank_graphframes.py (GraphFrame.pageRank natif) est absente "
        "de /kaggle/working/projet. Pushez puis recloner/git pull, ou televersez ce fichier avant de continuer."
    )

# 1) Jar officiel Maven Central io.graphframes:graphframes-spark3_2.12:0.9.0-spark3.5 (PySpark 3.5.3 / Scala 2.12)
GF_VERSION = "0.9.0-spark3.5"
JAR_NAME = f"graphframes-spark3_2.12-{GF_VERSION}.jar"
JAR_URL = (
    "https://repo1.maven.org/maven2/io/graphframes/graphframes-spark3_2.12/"
    f"{GF_VERSION}/{JAR_NAME}"
)
JAR_SHA1_OFFICIAL = "5b218c7135aa54607c19809828c5cfeaa7f31077"

gf_home = Path("/kaggle/working/graphframes_runtime")  # hors depot, hors /kaggle/working/out
jar_path = gf_home / "jars" / JAR_NAME
py_dir = gf_home / "python"
jar_path.parent.mkdir(parents=True, exist_ok=True)
py_dir.parent.mkdir(parents=True, exist_ok=True)

def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

if not jar_path.exists() or sha1_of(jar_path) != JAR_SHA1_OFFICIAL:
    r = requests.get(JAR_URL, timeout=120)
    r.raise_for_status()
    jar_path.write_bytes(r.content)
got_sha1 = sha1_of(jar_path)
if got_sha1 != JAR_SHA1_OFFICIAL:
    raise RuntimeError(
        f"SHA-1 du jar GraphFrames inattendu : {got_sha1} au lieu de {JAR_SHA1_OFFICIAL}. Arret sans repli."
    )

# 2) Bindings Python officiels tag v0.9.0 (uniquement python/graphframes, extraits par zipfile stdlib)
pkg_graphframe = py_dir / "graphframes" / "classic" / "graphframe.py"
if not pkg_graphframe.is_file():
    zip_url = "https://github.com/graphframes/graphframes/archive/refs/tags/v0.9.0.zip"
    r = requests.get(zip_url, timeout=120)
    r.raise_for_status()
    tmp_extract = gf_home / "_extract_tmp"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        prefix = "graphframes-0.9.0/python/"
        members = [
            m for m in zf.namelist()
            if m.startswith(prefix) and ".." not in Path(m).parts and not m.endswith("/")
        ]
        if not members:
            raise RuntimeError("Archive officielle v0.9.0 inattendue : dossier 'python/' introuvable.")
        zf.extractall(tmp_extract, members=members)
    src_py = tmp_extract / "graphframes-0.9.0" / "python"
    if py_dir.exists():
        shutil.rmtree(py_dir)
    shutil.move(str(src_py), str(py_dir))
    shutil.rmtree(tmp_extract)

if not (py_dir / "graphframes" / "classic" / "graphframe.py").is_file():
    raise RuntimeError(f"Bindings Python GraphFrames incomplets dans {py_dir}")

os.environ["SEARCH_GRAPHFRAMES_JAR"] = str(jar_path)
os.environ["SEARCH_GRAPHFRAMES_PYTHON_DIR"] = str(py_dir)
print("Runtime GraphFrames pret :", jar_path, "| SHA-1 verifie OK | python_dir =", py_dir)
```

### Cellule K3 — Cas A (recommandé, session où le run complet a déjà produit `/kaggle/working/out/parquet/edges.parquet`)

- Lit **uniquement** `/kaggle/working/out/parquet/edges.parquet` (1 166 243 arêtes), en lecture seule (vérifié par comparaison de `mtime_ns` avant/après).
- Tous les dossiers de sortie, journaux et `dataset_report` pointent vers `/kaggle/working/gf_full/` (neuf, hors dépôt, donc conforme aux gardes `ensure_safe_output_dir`). `parquet_dir` pointe vers `/kaggle/working/out/parquet` uniquement pour y lire `edges.parquet` : le stage `graphframes` n'y écrit jamais rien (`ensure_dirs` appelle `mkdir(exist_ok=True)` sur un dossier qui existe déjà).
- Comme `processed_dir` est neuf (sans `node_features.npy`), `num_nodes` est résolu via `dataset.expected_nodes = 169343` (exact pour OGBN-Arxiv et vérifié par `assert`).

```python
edges_existing = Path("/kaggle/working/out/parquet/edges.parquet")
if not edges_existing.exists():
    raise FileNotFoundError(
        f"{edges_existing} est absent de cette session Kaggle : utilisez le Cas B (Cellule K4) "
        "pour reconstruire uniquement les arêtes via 'integrate' dans /kaggle/working/gf_full_isolated."
    )
edges_mtime_before = edges_existing.stat().st_mtime_ns

gf_root = Path("/kaggle/working/gf_full")  # neuf, hors depot et hors /kaggle/working/out
cfg_a = yaml.safe_load(open(REPO / "configs" / "config.yaml", encoding="utf-8-sig"))
cfg_a["mode"] = "full"
cfg_a["paths"].update({
    # Lecture seule par le stage graphframes (jamais d'ecriture dans parquet_dir).
    "parquet_dir": "/kaggle/working/out/parquet",
    "processed_dir": str(gf_root / "processed"),
    "raw_dir": str(gf_root / "raw"),  # jamais lu par le stage graphframes
    "models_dir": str(gf_root / "models"),
    "indexes_dir": str(gf_root / "indexes"),
    "results_dir": str(gf_root / "results"),
    "figures_dir": str(gf_root / "results" / "figures"),
    "tables_dir": str(gf_root / "results" / "tables"),
    "logs_dir": str(gf_root / "logs"),
    "dataset_report": str(gf_root / "processed" / "dataset_report.json"),
})
cfg_a["dataset"]["expected_nodes"] = 169343
cfg_a["dataset"]["expected_edges"] = 1166243
cfg_a["preprocessing"]["spark"].update(
    enabled=True, master="local[4]", driver_memory="8g", executor_memory="1g",
    input_partitions=4, shuffle_partitions=8, max_result_size="2g",
)
cfg_a["graph"].update(alpha=0.85, tol=1e-6, max_iter=100, graphframes_mode="max_iter")
# Mode Pregel natif alternatif possible : remplacer par graphframes_mode="tol"
# (rappel : en mode "tol", GraphX Pregel n'est pas borne par max_iter).

cfg_a_path = gf_root / "gf_full_caseA.yaml"
cfg_a_path.parent.mkdir(parents=True, exist_ok=True)
with cfg_a_path.open("w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg_a, fh, allow_unicode=True)
os.environ["SEARCH_CONFIG"] = str(cfg_a_path)

subprocess.run([PY, "scripts/run_pipeline.py", "--mode", "full", "--stage", "graphframes"], check=True)
# Pour sauter la validation croisee NetworkX (~5-15 s) : ajouter "--no-library-pr" ci-dessus.

import json
proc = Path(cfg_a["paths"]["processed_dir"])
rep = json.loads((proc / "graphframes_pagerank_report.json").read_text(encoding="utf-8"))
comp = json.loads((proc / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))

assert rep["num_nodes"] == 169343, rep["num_nodes"]
assert comp["num_edges_csr_nnz"] == 1166243, comp["num_edges_csr_nnz"]
assert abs(rep["sum_after_normalization"] - 1.0) < 1e-12
assert rep["converged_reported_by_graphx"] is None
assert edges_existing.stat().st_mtime_ns == edges_mtime_before, "edges.parquet d'entree modifie !"

print("=== Verifications full Cas A OK (169343 sommets, 1166243 aretes, somme normalisee = 1) ===")
print("Somme brute GraphX avant normalisation =", rep["raw_ranks_sum_before_normalization"], "(attendu ~ N = 169343)")
print("converged_reported_by_graphx =", rep["converged_reported_by_graphx"],
      "| residu L1 Google post-run mesure =", f"{rep['residual_l1_google_post_run']:.3e}")
print("L1 GF vs scratch (config) =", f"{comp['l1_difference']:.3e}",
      "| L1 GF vs scratch quasi exact =", f"{comp['vs_scratch_quasi_exact']['l1_difference']:.3e}")
print("L2 =", f"{comp['l2_difference']:.3e}", "| max abs =", f"{comp['max_absolute_difference']:.3e}",
      "| Spearman =", f"{comp['spearman_correlation']:.8f}")
print("Top-10 =", comp["top10_overlap"], "/10 | Top-100 =", comp["top100_overlap"], "/100")
print("Pendants :", comp["dead_end_analysis"])
print("NetworkX crosscheck :", comp.get("networkx_crosscheck"))
```

### Cellule K4 — Cas B : session Kaggle neuve sans `/kaggle/working/out/parquet/edges.parquet`

- Reconstruit **uniquement les arêtes** en exécutant le seul stage `integrate` (aucun `preprocess`, `textmining`, `embeddings`, `graph` ni `run_experiments.py`), avec **tous** les dossiers de sortie (`parquet_dir` inclus cette fois) dans `/kaggle/working/gf_full_isolated/` neuf. Rien n'est écrit dans `/kaggle/working/out`.
- `raw_dir` est volontairement mis à **`/kaggle/working/raw/ogbn_arxiv`**, exactement la valeur de `results/full/full.yaml` et de la Cellule 2 du notebook d'origine : `download_ogb_graph` cherche en effet `<raw_dir>/ogbn_arxiv/raw/edge.csv.gz` (donc `/kaggle/working/raw/ogbn_arxiv/ogbn_arxiv/raw/edge.csv.gz`) et `download_text` cherche `<raw_dir>/titleabs.tsv.gz` (donc `/kaggle/working/raw/ogbn_arxiv/titleabs.tsv.gz`). Ainsi, si les archives brutes du run complet précédent sont encore sur le disque de la session Kaggle, elles sont réutilisées sans retéléchargement (`download_all` vérifie tailles HTTP et intégrité CRC gzip) ; sinon elles sont téléchargées depuis les URL officielles SNAP (Internet requis). Même si `raw_dir` est réutilisé, les sorties Parquet/NumPy/JSON et logs sont exclusivement dans `/kaggle/working/gf_full_isolated/`.

```python
edges_existing = Path("/kaggle/working/out/parquet/edges.parquet")
if edges_existing.exists():
    raise RuntimeError(
        f"{edges_existing} existe deja : inutile d'executer le Cas B, lancez directement la Cellule K3 (Cas A)."
    )
if "SEARCH_GRAPHFRAMES_JAR" not in os.environ or "SEARCH_GRAPHFRAMES_PYTHON_DIR" not in os.environ:
    raise RuntimeError("Executez d'abord la Cellule K2 (runtime GraphFrames et variables d'environnement).")

gf_root_b = Path("/kaggle/working/gf_full_isolated")  # neuf, hors depot et hors /kaggle/working/out
cfg_b = yaml.safe_load(open(REPO / "configs" / "config.yaml", encoding="utf-8-sig"))
cfg_b["mode"] = "full"
cfg_b["paths"].update({
    "raw_dir": "/kaggle/working/raw/ogbn_arxiv",  # valeur exacte de full.yaml (OGB interne = <raw_dir>/ogbn_arxiv)
    "parquet_dir": str(gf_root_b / "parquet"),
    "processed_dir": str(gf_root_b / "processed"),
    "models_dir": str(gf_root_b / "models"),
    "indexes_dir": str(gf_root_b / "indexes"),
    "results_dir": str(gf_root_b / "results"),
    "figures_dir": str(gf_root_b / "results" / "figures"),
    "tables_dir": str(gf_root_b / "results" / "tables"),
    "logs_dir": str(gf_root_b / "logs"),
    "dataset_report": str(gf_root_b / "processed" / "dataset_report.json"),
})
cfg_b["dataset"]["expected_nodes"] = 169343
cfg_b["dataset"]["expected_edges"] = 1166243
cfg_b["preprocessing"]["spark"].update(
    enabled=True, master="local[4]", driver_memory="8g", executor_memory="1g",
    input_partitions=4, shuffle_partitions=8, max_result_size="2g",
)
cfg_b["graph"].update(alpha=0.85, tol=1e-6, max_iter=100, graphframes_mode="max_iter")

cfg_b_path = gf_root_b / "gf_full_caseB.yaml"
cfg_b_path.parent.mkdir(parents=True, exist_ok=True)
with cfg_b_path.open("w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg_b, fh, allow_unicode=True)
os.environ["SEARCH_CONFIG"] = str(cfg_b_path)

# 1) Reconstruire UNIQUEMENT les tables initiales (dont edges.parquet complet : 1 166 243 aretes en mode full)
subprocess.run([PY, "scripts/run_pipeline.py", "--mode", "full", "--stage", "integrate"], check=True)

# 2) Verifier le volume complet des aretes avant le PageRank GraphFrames
import pyarrow.parquet as pq
n_edges_pq = pq.ParquetFile(str(gf_root_b / "parquet" / "edges.parquet")).metadata.num_rows
assert n_edges_pq == 1166243, f"Nombre d'aretes inattendu en full : {n_edges_pq} au lieu de 1166243"

# 3) Executer uniquement le stage graphframes sur ces aretes (node_features.npy 169343 lignes est dans processed_dir)
subprocess.run([PY, "scripts/run_pipeline.py", "--mode", "full", "--stage", "graphframes"], check=True)

import json
proc_b = Path(cfg_b["paths"]["processed_dir"])
rep = json.loads((proc_b / "graphframes_pagerank_report.json").read_text(encoding="utf-8"))
comp = json.loads((proc_b / "graphframes_vs_scratch_pagerank.json").read_text(encoding="utf-8"))

assert rep["num_nodes"] == 169343, rep["num_nodes"]
assert comp["num_edges_csr_nnz"] == 1166243, comp["num_edges_csr_nnz"]
assert abs(rep["sum_after_normalization"] - 1.0) < 1e-12
assert rep["converged_reported_by_graphx"] is None
assert not (gf_root_b / "processed" / "global_pagerank.npy").exists(), "global_pagerank.npy ne doit pas etre cree !"

print("=== Verifications full Cas B OK (169343 sommets, 1166243 aretes, somme normalisee = 1) ===")
print("Rangs bruts GraphX : somme =", rep["raw_ranks_sum_before_normalization"])
print("Residu L1 Google post-run mesure =", f"{rep['residual_l1_google_post_run']:.3e}")
print("L1 GF vs scratch =", f"{comp['l1_difference']:.3e}",
      "| L1 GF vs scratch quasi exact =", f"{comp['vs_scratch_quasi_exact']['l1_difference']:.3e}",
      "| Spearman =", f"{comp['spearman_correlation']:.8f}")
print("Top-10 =", comp["top10_overlap"], "| Top-100 =", comp["top100_overlap"])
print("Pendants :", comp["dead_end_analysis"])
```

## 8. Fichiers modifiés / créés et état Git exact (sans commit de ma part)

- `src/graph/pagerank_graphframes.py` : boucle `aggregateMessages` remplacée par `GraphFrame.pageRank()` natif, normalisation à somme 1, comparaison honnête sans `converged` inventé (`null` côté JSON), analyse `dead_end_analysis`, nettoyage complet des RDD GraphX, lecture unique de `vdf`. **Inclus dans vos commits locaux `4619166` et `0531c38` (HEAD actuel)** et strictement identique au fichier sur disque (0 diff non commité sur ce fichier).
- `tests/test_graphframes_pagerank.py` : tests adaptés à `GraphFramesPageRankResult` et `GraphFrame.pageRank`, sessions Spark dédiées par test avec terminaison explicite de la JVM en teardown, `maxIter` bas (`max_iter=40` pour le test CLI complet), timeouts explicites, refus explicites sans repli, protection de `global_pagerank.npy`. **Inclus dans votre commit local `0531c38` (HEAD actuel)** et strictement identique au fichier sur disque (0 diff non commité sur ce fichier).
- `PROGRESS.md` : ce fichier — première version et mises à jour intermédiaires incluses dans vos commits `4619166` et `0531c38`, puis complété une dernière fois (section 5.5 chiffrée, totaux consolidés, état Git exact) dans l'arbre de travail : **seul fichier actuellement modifié (`git status --short` → ` M PROGRESS.md`), non stagé (`git diff --cached` vide) et non commité par mes soins**.
- Non modifiés : `scripts/run_pipeline.py`, `configs/config.yaml`, `src/graph/pagerank_scratch.py`, `src/graph/pagerank_library.py`, `src/evaluation/textrank_evaluation.py`, `README.md`, le rapport et `REPORT_OUTLINE_FR.md`, `opencode.json`, `notebooks/kaggle_full_run.ipynb`, `results/full/` et tout résultat `dev` du dépôt. HEAD = `0531c38`, aucune commande `git add` / `git commit` / `git push` exécutée par l'assistant.
