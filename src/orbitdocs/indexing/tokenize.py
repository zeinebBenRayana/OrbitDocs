"""Tokenisation for keyword search.

Engineering text is full of tokens that generic tokenisers destroy: ``6U``, ``P-POD``, ``2.2.5``,
``NASA-STD-5020A``, ``LSP-REQ-317.01``. This tokenizer keeps each such token whole (so exact
identifier lookups work) and, for hyphenated alphabetic compounds, also emits the parts (so
``P-POD`` is found by ``pod`` and ``in-space`` by ``space``). Words are stemmed so that
``deploy``/``deployed``/``deployment`` match; numbers and identifiers are never stemmed.
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

# Bump when tokenisation changes: saved BM25 indexes built with another version are rejected.
TOKENIZER_VERSION = 2

_TOKEN_RE = re.compile(r"[A-Za-z0-9µ°]+(?:[-./][A-Za-z0-9µ°]+)*")
_SEPARATOR_RE = re.compile(r"[-./]")

# Deliberately small: BM25's IDF already down-weights common words, and domain words such as
# "shall", "should" and "not" carry meaning in requirement text, so they are kept.
STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself
    just me more most my no nor of off on once only or other our out over own same she so
    some such than that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you
    your
    """.split()  # noqa: SIM905 - a wrapped string reads better than 120 quoted words
)

_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return str(_stemmer.stemWord(word))


def _is_wordlike(token: str) -> bool:
    return token.isalpha()


def tokenize(text: str) -> list[str]:
    """Lower-case, split, expand compounds and stem. Returns tokens in document order."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        token = raw.lower().rstrip(".-/")
        if not token:
            continue
        parts = _SEPARATOR_RE.split(token)
        if len(parts) == 1:
            if token in STOPWORDS:
                continue
            tokens.append(_stem(token) if _is_wordlike(token) else token)
            continue
        # Compound: keep it whole, and add its parts when it is a hyphenated word compound
        # (not a version number or a clause id such as 2.2.5).
        tokens.append(token)
        if len(parts) == 2 and all(_is_wordlike(p) for p in parts):
            # "deploy-ment" at a line end is really "deployment": make that findable too.
            tokens.append(_stem("".join(parts)))
        if any(_is_wordlike(p) for p in parts):
            tokens.extend(
                _stem(p) if _is_wordlike(p) else p
                for p in parts
                if p and p not in STOPWORDS and len(p) > 1
            )
    return tokens
