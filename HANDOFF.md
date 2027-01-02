# Handoff: code fixes prepared with Claude (2 January 2027)

Based on commit `cfca667`.

## Instructions for the coding agent
1. Check whether the fixes are already applied: search for `B0_hybrid_no_pagerank` in `src/evaluation/pagerank_evaluation.py`.
2. If absent, run `git apply --check corrections.patch`, then `git apply corrections.patch`. If it fails, report the conflict; do not overwrite local changes.
3. Run `python -m pytest -q`.
4. Never edit numbers in `results/` by hand. They must come from a real run.
5. Do not write the report; the project partner is doing it.

## What changed
| Problem | Fix | Files |
|---|---|---|
| Unreached papers (PageRank 0) got log -690, which flattened Personalized PageRank after min-max | Floor = smallest positive score / 10 (never below `log_eps`) | `src/ranking/score_normalization.py` |
| Experiment 2 changed BM25 and PageRank at once | Added run `B0_hybrid_no_pagerank` and `mean_rank_in_B0_of_BC_results`; updated the figure colours and labels | `src/evaluation/pagerank_evaluation.py`, `app/pages/5_Experimental_Results.py`, `scripts/generate_notebooks.py` |
| Dev mode kept very few citation edges | `dev.subsample_edges: false` | `configs/config.yaml` |
| LaTeX formatting (`textit`, `cal`, `bf`) appeared in keywords | Formatting commands removed; Greek letters and operator names kept | `src/preprocessing/text_cleaning.py` |
| `state-of-the-art` was split in two | Token pattern accepts several hyphens | `src/preprocessing/tokenization.py` |

Also updated: dev edge-count text in `app/streamlit_app.py`, `app/pages/4_Graph_Analytics.py` and `DOCUMENTATION.md`, plus new tests in `tests/test_ranking.py` and `tests/test_preprocessing.py`.

## Verified
- 35 tests passed, with stand-ins for PyTorch and OGB.
- Experiment 2's new logic ran on fake data.

## Not verified
- The real pipeline, the app, and the data ingestion, embedding, Spark, GraphFrames, integration and torch compatibility tests were not run.

## Still to do
- [ ] Apply the fixes, commit and push (the Kaggle notebook clones from GitHub).
- [ ] Run `notebooks/kaggle_full_run.ipynb` on Kaggle (GPU).
- [ ] Replace `results/full/` with the new output. Keep the existing GraphFrames files, which that notebook does not produce.
- [ ] Locally, rerun the stages `integrate`, `preprocess`, `textmining`, `embeddings`, `graph`.
- [ ] Run `python scripts/generate_notebooks.py` and check the notebooks show the new numbers.
- [ ] Old run logs in `DOCUMENTATION.md` still quote 15,974 dev edges; update after the local rerun.
- [ ] Partner: write the 6–8 page report, including the analysis of the 10 queries, using the new results only.
