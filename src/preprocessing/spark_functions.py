"""Fonctions exécutées dans les workers PySpark (niveau module, importables par cloudpickle).

Ces fonctions sont volontairement définies au niveau module dans des modules ``src.*``
importables : cloudpickle les sérialise alors **par référence**, ce qui évite l'erreur
``AttributeError: Can't get attribute ... on pyspark.worker`` rencontrée lorsque l'on
passe à ``F.udf`` une fonction locale définie dans un script ``__main__``.

Aucune de ces fonctions n'importe ``torch`` ni ``sklearn`` ni ``pandas`` :
- les stopwords NLTK sont lus **une seule fois par worker** (``lru_cache``) et non à chaque ligne ;
- le lemmatiseur WordNet bénéficie du ``lru_cache`` par worker de ``lemmatize_token`` ;
- la lemmatisation et la tokenisation appellent exactement les mêmes fonctions du projet
  que le chemin local (parité ligne à ligne garantie).
"""

from __future__ import annotations

import sys
from functools import lru_cache

from src.preprocessing.lemmatization import lemmatize_tokens
from src.preprocessing.stopwords import get_stopwords
from src.preprocessing.tokenization import tokenize


@lru_cache(maxsize=4)
def worker_stopwords() -> frozenset[str]:
    """Charger les stopwords (NLTK + formules scientifiques, moins KEEP_TOKENS) une fois par worker."""
    return frozenset(get_stopwords())


def tokenize_only_text(text: str | None, min_len: int, max_len: int) -> list[str]:
    """Tokeniser un texte nettoyé et retirer les stopwords dans un worker Spark (sans lemmatiser)."""
    return tokenize(text or "", min_len=min_len, max_len=max_len, stopwords=worker_stopwords())


def lemmatize_token_list(tokens: list[str] | None) -> list[str]:
    """Lemmatiser une liste de jetons dans un worker Spark avec le lemmatiseur WordNet du projet."""
    return lemmatize_tokens(list(tokens or []))


def tokenize_lemmatize_text(text: str | None, min_len: int, max_len: int) -> list[str]:
    """Tokeniser (avec retrait des stopwords) puis lemmatiser un texte nettoyé, dans un worker."""
    return lemmatize_token_list(tokenize_only_text(text, min_len, max_len))


def probe_worker_environment(_: object) -> tuple[str, bool, bool]:
    """Sonde de diagnostic exécutée dans le worker : (version Python, torch chargé ?, pandas chargé ?).

    Ne lit aucune donnée du corpus et ne renvoie que trois scalaires de petite taille.
    """
    import nltk  # noqa: F401 - charge NLTK pour vérifier que le worker texte utilise bien NLTK

    _ = nltk.__name__
    return (sys.version.split()[0], "torch" in sys.modules, "pandas" in sys.modules)
