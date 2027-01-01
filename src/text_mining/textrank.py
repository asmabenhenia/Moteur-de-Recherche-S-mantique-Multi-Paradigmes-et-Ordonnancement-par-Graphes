"""TextRank implémenté de zéro : graphe de co-occurrence des mots + extraction de mots-clés par PageRank.

Algorithme (Mihalcea & Tarau, 2004) :
    1. Tokeniser et nettoyer le texte du document.
    2. Construire un graphe de co-occurrence non orienté et pondéré avec une fenêtre
       glissante de taille ``W`` ; le poids d'une arête accumule ``1 / distance``.
    3. Appliquer les itérations de puissance de PageRank au graphe de mots.
    4. Trier les mots selon leur rang stationnaire, fusionner les mots-clés adjacents en
       termes composés (bigrammes/trigrammes récurrents du pool de candidats) et renvoyer
       les ``k`` premiers termes comme mots-clés (par défaut ``k = 5``).

La fusion post-PageRank respecte l'adjacence exacte dans le texte original : deux ou trois
mots du pool de tête ne sont fusionnés que s'ils apparaissent côte à côte au moins
``min_compound_count`` fois dans le document. Un complément d'unigrammes garantit de
conserver exactement ``top_k`` mots-clés dès que le document possède assez de mots distincts.

L'identification des expressions à fort PMI reste proposée séparément dans la colonne
``textrank_pmi_phrases`` pour l'analyse de l'expérience 3.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import Config, load_config
from src.graph.pagerank_scratch import pagerank_power_iteration
from src.utils.file_utils import write_parquet
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class TextRank:
    """Graphe pondéré de co-occurrence des mots + classement et fusion des mots-clés."""

    def __init__(
        self,
        window_size: int = 4,
        alpha: float = 0.85,
        tol: float = 1e-6,
        max_iter: int = 50,
        merge_compounds: bool = True,
        max_phrase_len: int = 3,
        min_compound_count: int = 2,
    ):
        if window_size < 2:
            raise ValueError("window_size doit être >= 2")
        if max_phrase_len < 2:
            raise ValueError("max_phrase_len doit être >= 2 pour former des termes composés")
        if min_compound_count < 1:
            raise ValueError("min_compound_count doit être >= 1")
        self.window_size = window_size
        self.alpha = alpha
        self.tol = tol
        self.max_iter = max_iter
        self.merge_compounds = merge_compounds
        self.max_phrase_len = max_phrase_len
        self.min_compound_count = min_compound_count

    def build_graph(self, tokens: Sequence[str]) -> tuple[list[str], sparse.csr_matrix]:
        """Renvoie le vocabulaire et la matrice d'adjacence symétrique pondérée des co-occurrences."""
        vocab: dict[str, int] = {}
        weights: dict[tuple[int, int], float] = defaultdict(float)
        for i, token in enumerate(tokens):
            u = vocab.setdefault(token, len(vocab))
            for j in range(i + 1, min(len(tokens), i + self.window_size)):
                v = vocab.setdefault(tokens[j], len(vocab))
                distance = j - i
                w = 1.0 / distance
                key = (min(u, v), max(u, v))
                weights[key] += w
        n = len(vocab)
        if n == 0:
            return [], sparse.csr_matrix((0, 0), dtype=np.float64)
        rows = [k[0] for k in weights]
        cols = [k[1] for k in weights]
        vals = list(weights.values())
        upper = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
        adj = (upper + upper.T).tocoo()
        adj = sparse.csr_matrix((adj.data, (adj.row, adj.col)), shape=(n, n), dtype=np.float64)
        return list(vocab.keys()), adj

    def rank(self, tokens: Sequence[str]) -> list[tuple[str, float]]:
        """Renvoie tous les mots triés par score TextRank (ordre décroissant)."""
        vocab, adj = self.build_graph(tokens)
        if not vocab:
            return []
        if len(vocab) == 1:
            return [(vocab[0], 1.0)]
        result = pagerank_power_iteration(
            adj, alpha=self.alpha, tol=self.tol, max_iter=self.max_iter, record_history=False
        )
        order = np.argsort(result.ranks)[::-1]
        return [(vocab[int(i)], float(result.ranks[i])) for i in order]

    def compound_candidates(
        self,
        tokens: Sequence[str],
        ranked: Sequence[tuple[str, float]],
        top_k: int = 5,
        pool_size: int | None = None,
    ) -> list[tuple[str, float, int]]:
        """Repère les termes composés adjacents (longueur 2..``max_phrase_len``) du pool de mots-clés.

        Un candidat doit :
        - être composé uniquement de mots du pool de tête (``pool_size`` ou ``max(3 * top_k, 15)``) ;
        - apparaître comme suite contiguë de jetons au moins ``min_compound_count`` fois.

        Score d'un composé = moyenne des scores TextRank de ses constituants, pondérée par
        ``(1 + log(count))`` pour valoriser les expressions réellement récurrentes sans
        avantager mécaniquement les trigrammes sur les bigrammes.
        Renvoie ``[(phrase, score, count), ...]`` trié par score décroissant (ordre déterministe).
        """
        toks = list(tokens)
        if not ranked or len(toks) < 2:
            return []
        effective_pool = pool_size if pool_size is not None else max(3 * top_k, 15)
        pool = {w for w, _ in ranked[: max(int(effective_pool), 1)]}
        unigram_scores = {w: float(s) for w, s in ranked}

        counts: Counter[tuple[str, ...]] = Counter()
        for n in range(2, self.max_phrase_len + 1):
            if len(toks) < n:
                break
            for i in range(len(toks) - n + 1):
                gram = tuple(toks[i : i + n])
                if all(w in pool for w in gram):
                    counts[gram] += 1

        candidates: list[tuple[str, float, int]] = []
        for gram, count in counts.items():
            if count < self.min_compound_count:
                continue
            mean_score = sum(unigram_scores[w] for w in gram) / len(gram)
            score = mean_score * (1.0 + math.log(count))
            candidates.append((" ".join(gram), score, count))
        candidates.sort(key=lambda item: (-round(item[1], 12), -item[2], -len(item[0]), item[0]))
        return candidates

    def merge_compound_terms(
        self,
        tokens: Sequence[str],
        ranked: Sequence[tuple[str, float]],
        top_k: int = 5,
    ) -> tuple[list[str], list[float]]:
        """Fusionne les mots-clés adjacents sans chevauchement puis complète à ``top_k`` termes.

        Phase 1 : sélection gloutonne des meilleurs termes composés sans mot constituant commun.
        Phase 2 : complétion avec les meilleurs unigrammes non encore retenus (d'abord hors
        constituants des composés déjà choisis, puis parmi les autres si nécessaire) afin
        de fournir exactement ``min(top_k, nb_mots_uniques)`` mots-clés.
        """
        if top_k <= 0 or not ranked:
            return [], []
        candidates = self.compound_candidates(tokens, ranked, top_k=top_k)

        selected: list[tuple[str, float]] = []
        used_words: set[str] = set()
        for phrase, score, _count in candidates:
            if len(selected) >= top_k:
                break
            parts = set(phrase.split(" "))
            if parts & used_words:
                continue
            selected.append((phrase, score))
            used_words.update(parts)

        chosen_terms = {term for term, _ in selected}
        for w, s in ranked:
            if len(selected) >= top_k:
                break
            if w in used_words or w in chosen_terms:
                continue
            selected.append((w, float(s)))
            chosen_terms.add(w)
        if len(selected) < top_k:
            for w, s in ranked:
                if len(selected) >= top_k:
                    break
                if w in chosen_terms:
                    continue
                selected.append((w, float(s)))
                chosen_terms.add(w)

        rounded = [(term, round(float(score), 6)) for term, score in selected]
        rounded.sort(key=lambda item: (-item[1], item[0]))
        return [term for term, _ in rounded], [score for _, score in rounded]

    def keywords(
        self,
        tokens: Sequence[str],
        top_k: int = 5,
        merge_compounds: bool | None = None,
    ) -> tuple[list[str], list[float]]:
        """Renvoie les ``top_k`` mots-clés (termes composés + unigrammes par défaut) et leurs scores."""
        ranked = self.rank(tokens)
        use_compounds = self.merge_compounds if merge_compounds is None else bool(merge_compounds)
        if not use_compounds:
            top = ranked[:top_k]
            return [w for w, _ in top], [round(s, 6) for _, s in top]
        return self.merge_compound_terms(tokens, ranked, top_k=top_k)


def extract_pmi_phrases(
    tokens: Sequence[str],
    pmi_bigrams: set[str] | None = None,
    pmi_trigrams: set[str] | None = None,
    max_phrases: int = 5,
) -> list[str]:
    """Repère les bigrammes/trigrammes contigus à fort PMI dans un document (pour analyse)."""
    if not pmi_bigrams and not pmi_trigrams:
        return []
    found: list[tuple[str, float]] = []
    seen: set[str] = set()
    for n, table in ((3, pmi_trigrams), (2, pmi_bigrams)):
        if not table:
            continue
        for i in range(len(tokens) - n + 1):
            phrase = " ".join(tokens[i : i + n])
            if phrase in table and phrase not in seen:
                seen.add(phrase)
                found.append(phrase)
    return found[:max_phrases]


def extract_textrank_keywords(
    cfg: Config,
    processed_df: pd.DataFrame | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Calcule les 5 premiers mots-clés TextRank (termes composés fusionnés par défaut) par document."""
    cfg = cfg or load_config()
    if processed_df is None:
        processed_df = pd.read_parquet(cfg.path("parquet_dir") / "processed_documents.parquet")
    merge_compounds = bool(cfg.get("preprocessing.textrank_merge_compounds", True))
    ranker = TextRank(
        window_size=cfg.get("preprocessing.window_size", 4),
        alpha=cfg.get("graph.alpha", 0.85),
        merge_compounds=merge_compounds,
        max_phrase_len=int(cfg.get("preprocessing.textrank_max_phrase_len", 3)),
        min_compound_count=int(cfg.get("preprocessing.textrank_min_compound_count", 2)),
    )

    pmi_bigrams: set[str] | None = None
    pmi_trigrams: set[str] | None = None
    bi_path = cfg.path("parquet_dir") / "bigrams_pmi.parquet"
    tri_path = cfg.path("parquet_dir") / "trigrams_pmi.parquet"
    if bi_path.exists():
        top_bi = pd.read_parquet(bi_path)
        pmi_bigrams = set(top_bi.nlargest(cfg.get("preprocessing.top_collocations", 300), "pmi")["ngram"])
    if tri_path.exists():
        top_tri = pd.read_parquet(tri_path)
        pmi_trigrams = set(top_tri.nlargest(cfg.get("preprocessing.top_collocations", 300), "pmi")["ngram"])

    records = []
    for node_id, tokens in zip(processed_df["node_id"], processed_df["tokens"]):
        toks = list(tokens) if tokens is not None else []
        words, scores = ranker.keywords(toks, top_k=5)
        phrases = extract_pmi_phrases(toks, pmi_bigrams, pmi_trigrams)
        records.append(
            {
                "node_id": int(node_id),
                "textrank_keywords": words,
                "textrank_scores": scores,
                "textrank_pmi_phrases": phrases,
            }
        )
    df = pd.DataFrame(records)
    if save:
        write_parquet(df, cfg.path("parquet_dir") / "textrank_keywords.parquet")
    logger.info(
        "Mots-clés TextRank calculés pour %d documents (termes composés adjacents=%s, top_k=5)",
        len(df), merge_compounds,
    )
    return df


if __name__ == "__main__":
    out = extract_textrank_keywords()
    print(out.head())
