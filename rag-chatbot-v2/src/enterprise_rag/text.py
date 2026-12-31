"""Text normalisation shared by the keyword index and the offline test embedder."""

from __future__ import annotations

import re

import Stemmer

_WORD = re.compile(r"[a-z0-9]+")
# Identifiers such as "ex-12" or "atl-4031", and decimals such as "99.95", are kept whole as
# an *additional* token so exact-match queries score highly in BM25.
_COMPOUND = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)+|\d+(?:\.\d+)+")

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its just me more most my
    no nor not now of off on once only or other our out over own same she should so some such
    than that the their them then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you your""".split()
)

_STEMMER = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens without stop words, plus whole identifiers (``ex-12``)."""
    lowered = text.lower()
    tokens = [t for t in _WORD.findall(lowered) if t not in STOPWORDS]
    tokens.extend(_COMPOUND.findall(lowered))
    return tokens


def analyze(text: str) -> list[str]:
    """Tokenise and stem; this is what the BM25 index stores and what queries are mapped to."""
    return _STEMMER.stemWords(tokenize(text))


def word_count(text: str) -> int:
    return len(text.split())
