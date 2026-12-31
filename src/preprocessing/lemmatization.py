"""Lemmatisation WordNet avec mise en cache pour un débit adapté à l'échelle du corpus."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

from nltk.stem import WordNetLemmatizer

_LEMMATIZER = WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def lemmatize_token(token: str) -> str:
    """Lemmatiser un unique jeton minuscule selon les règles nominales, verbales et adjectivales de WordNet."""
    t = token.strip().lower()
    if len(t) <= 2:
        return t
    for pos in ("n", "v", "a"):
        lemma = _LEMMATIZER.lemmatize(t, pos=pos)
        if lemma != t:
            return lemma
    return t


def lemmatize_tokens(tokens: Sequence[str]) -> list[str]:
    return [lemmatize_token(t) for t in tokens]


def lemmatize_text(text: str) -> str:
    return " ".join(lemmatize_tokens(text.split()))


def lemmatize_corpus(token_lists: Iterable[Sequence[str]]) -> list[list[str]]:
    return [lemmatize_tokens(toks) for toks in token_lists]
