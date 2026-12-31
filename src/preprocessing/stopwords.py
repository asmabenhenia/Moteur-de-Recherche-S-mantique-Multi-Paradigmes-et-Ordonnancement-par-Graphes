"""Listes de mots vides pour les résumés scientifiques."""

from __future__ import annotations

from typing import Iterable

try:
    from nltk.corpus import stopwords as nltk_stopwords
except LookupError as exc:  # pragma: no cover
    raise RuntimeError("Corpus NLTK stopwords manquant ; exécuter scripts/setup_environment.py") from exc

# Formules académiques neutres du domaine, porteuses de peu d'information sémantique.
SCIENTIFIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "arxiv", "paper", "papers", "study", "studies", "article", "abstract",
        "introduction", "conclusion", "results", "result", "method", "methods",
        "section", "figure", "table", "theorem", "lemma", "proof", "example",
        "show", "shown", "shows", "propose", "proposed", "present", "presented",
        "consider", "considered", "obtain", "obtained", "also", "however",
        "therefore", "thus", "moreover", "furthermore", "recently", "previously",
        "respectively", "various", "different", "several", "many", "most",
        "using", "used", "use", "based", "given", "via", "new", "novel",
        "well", "good", "high", "low", "large", "small", "first", "second",
        "one", "two", "three", "et", "al", "etc", "ie", "eg", "cf",
    }
)

# Les négations et quantificateurs sont conservés car ils peuvent inverser le sens.
KEEP_TOKENS: frozenset[str] = frozenset({"not", "no", "none", "without", "nor", "neither", "both"})


def get_stopwords(include_scientific: bool = True, extra: Iterable[str] = ()) -> set[str]:
    """Renvoyer les mots vides anglais NLTK ainsi que, optionnellement, les formules académiques."""
    words = set(nltk_stopwords.words("english")) - KEEP_TOKENS
    if include_scientific:
        words |= set(SCIENTIFIC_STOPWORDS)
    words |= {w.lower().strip() for w in extra if w.strip()}
    return words


def remove_stopwords(tokens: Iterable[str], stopwords: set[str] | None = None) -> list[str]:
    stop = stopwords if stopwords is not None else get_stopwords()
    return [tok for tok in tokens if tok not in stop]
