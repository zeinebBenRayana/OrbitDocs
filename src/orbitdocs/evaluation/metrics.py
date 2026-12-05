"""Evaluation metrics. Pure functions, independently unit-tested."""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections.abc import Iterable, Sequence

from orbitdocs.evaluation.dataset import GoldPassage
from orbitdocs.types import Chunk

# --- matching helpers --------------------------------------------------------------------


def squash(text: str) -> str:
    """Lower-case and keep only letters and digits: robust to spacing and punctuation drift.

    Used to find a gold quote inside page text, where the PDF extractor may have inserted or
    dropped spaces. Not used for key facts (see :func:`contains_fact`), where the exact word and
    number boundaries matter."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


_NUMBER_NORMALISERS = (
    (re.compile(r"(\d),(\d{3})"), r"\1\2"),  # 1,000 -> 1000
    (re.compile(r"(\d+\.\d*?)0+(?!\d)"), r"\1"),  # 2.00 -> 2.
    (re.compile(r"(\d+)\.(?!\d)"), r"\1"),  # 2. -> 2
)
_FACT_TOKEN_RE = re.compile(r"\d+(?:\.\d+)*|[^\W\d_]+")
_DIGIT_LETTER_RE = re.compile(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)")


def normalise_numbers(text: str) -> str:
    out = text.lower()
    for pattern, repl in _NUMBER_NORMALISERS:
        out = pattern.sub(repl, out)
    return out


def _fact_tokens(text: str) -> list[str]:
    """Words and numbers of ``text`` in a form that survives formatting differences.

    ``6.00 kg``, ``6 kg.`` and ``6kg`` all become ``["6", "kg"]``; a dotted clause number such as
    ``2.3.7`` stays one token, so it never matches the number ``3``. Plurals are folded
    (``minutes`` = ``minute``)."""
    text = normalise_numbers(unicodedata.normalize("NFKC", text))
    text = _DIGIT_LETTER_RE.sub(" ", text)
    tokens = []
    for token in _FACT_TOKEN_RE.findall(text):
        plural = len(token) > 3 and token.endswith("s") and not token.endswith("ss")
        tokens.append(token[:-1] if plural else token)
    return tokens


def _contains_tokens(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return False
    width = len(needle)
    return any(haystack[i : i + width] == needle for i in range(len(haystack) - width + 1))


def contains_fact(answer: str, fact: str) -> bool:
    """True if ``fact`` occurs in ``answer`` as whole words and numbers.

    Case, spacing, punctuation, thousands separators and trailing zeros do not matter. A fact may
    list acceptable alternatives separated by ``|`` (``"three|3 independent"``)."""
    tokens = _fact_tokens(answer)
    return any(_contains_tokens(tokens, _fact_tokens(option)) for option in fact.split("|"))


def key_fact_recall(answer: str, facts: Sequence[str]) -> float:
    if not facts:
        return float("nan")
    return sum(contains_fact(answer, f) for f in facts) / len(facts)


# --- retrieval metrics ------------------------------------------------------------------


def covers(chunk: Chunk, gold: GoldPassage) -> bool:
    """True if ``chunk`` includes the gold page or any alternative page stating the same fact."""
    return any(chunk.doc_id == g.doc and g.page in chunk.pdf_pages for g in gold.locations)


def is_relevant(chunk: Chunk, gold: Iterable[GoldPassage]) -> bool:
    return any(covers(chunk, g) for g in gold)


def hit_at_k(ranked: Sequence[Chunk], gold: Sequence[GoldPassage], k: int) -> float:
    return float(any(is_relevant(c, gold) for c in ranked[:k]))


def recall_at_k(ranked: Sequence[Chunk], gold: Sequence[GoldPassage], k: int) -> float:
    """Share of gold passages covered by at least one of the top-``k`` chunks."""
    if not gold:
        return float("nan")
    return sum(any(covers(c, g) for c in ranked[:k]) for g in gold) / len(gold)


def reciprocal_rank(ranked: Sequence[Chunk], gold: Sequence[GoldPassage]) -> float:
    for position, chunk in enumerate(ranked, start=1):
        if is_relevant(chunk, gold):
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[Chunk], gold: Sequence[GoldPassage], k: int) -> float:
    """Binary-relevance nDCG over *gold passages*.

    A chunk earns a gain only when it covers a gold passage no higher-ranked chunk has covered,
    so several chunks from the same gold page (or one chunk spanning two pages) cannot push the
    score above 1. The ideal ranking covers ``min(k, len(gold))`` passages in the first places."""
    if not gold:
        return float("nan")
    covered: set[int] = set()
    dcg = 0.0
    for position, chunk in enumerate(ranked[:k], start=1):
        fresh = {i for i, g in enumerate(gold) if i not in covered and covers(chunk, g)}
        if fresh:
            covered |= fresh
            dcg += 1.0 / math.log2(position + 1)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(k, len(gold)) + 1))
    return dcg / ideal


# --- citation metrics -------------------------------------------------------------------


def citation_precision(cited: Sequence[Chunk], gold: Sequence[GoldPassage]) -> float:
    """Share of cited chunks that overlap a gold page (nan if nothing was cited)."""
    if not cited:
        return float("nan")
    return sum(is_relevant(c, gold) for c in cited) / len(cited)


def citation_recall(cited: Sequence[Chunk], gold: Sequence[GoldPassage]) -> float:
    """Share of gold passages that at least one cited chunk covers."""
    return recall_at_k(cited, gold, k=len(cited)) if cited else 0.0 if gold else float("nan")


# --- aggregation ------------------------------------------------------------------------


def mean(values: Iterable[float]) -> float:
    """Mean ignoring NaNs; NaN when nothing is left."""
    kept = [v for v in values if not math.isnan(v)]
    return statistics.fmean(kept) if kept else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        return precision, recall, float("nan") if math.isnan(precision + recall) else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)
