"""Citation parsing and answer validation.

An answer is only as trustworthy as its citations, so every answer is checked locally and for
free (no extra LLM call):

* every ``[C#]`` marker must refer to a passage that was actually supplied;
* every substantive sentence must carry at least one valid marker;
* the words of a cited sentence must be mostly present in the passages it cites;
* every number in a cited sentence must appear in the passages it cites, counting the
  document name shown above each passage (an answer that says "Rev 14.1" is not inventing 14.1).

Three kinds of sentence assert nothing a passage could confirm and are not held to these rules:
statements that something is absent from the sources, lead-ins that end in a colon (the list
items below them carry the citations), and list numbering such as "1)".

Problems do not suppress the answer; they are returned as warnings so the user (and the
evaluation) can see exactly which claim is shaky.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from orbitdocs.indexing.tokenize import tokenize
from orbitdocs.types import Chunk

_MARKER_GROUP_RE = re.compile(r"\[\s*(C\d+(?:\s*[,;]\s*C\d+)*)\s*\]")
_MARKER_ID_RE = re.compile(r"C\d+")
_LEADING_MARKERS_RE = re.compile(rf"^(?:\s*{_MARKER_GROUP_RE.pattern})+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“-])|\n+")
# A number may carry a unit ("8.5mm", "6U") but not an ordinal suffix ("2nd") or a letter prefix.
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\d|(?:st|nd|rd|th)\b)")
# List numbering at the start of a sentence or right after a colon: "1)", "2.", "a)".
_ENUMERATOR_RE = re.compile(r"(?:^|(?<=[:;]))\s*(?:\d{1,2}[.)]|[a-z]\))\s+")
_ABSENCE_RE = re.compile(
    r"\b(not (?:covered|stated|specified|provided|mentioned|addressed|included|available)"
    r"|do(?:es)? not (?:contain|state|specify|provide|mention|address|include|say|cover"
    r"|describe|discuss|list|define)"
    r"|no (?:information|mention|details?))\b",
    re.I,
)

SUPPORT_THRESHOLD = 0.5


def extract_markers(text: str) -> list[str]:
    """Marker ids in order of appearance (duplicates kept), e.g. ``["C2", "C1", "C2"]``."""
    markers: list[str] = []
    for group in _MARKER_GROUP_RE.findall(text):
        markers.extend(_MARKER_ID_RE.findall(group))
    return markers


def strip_markers(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _MARKER_GROUP_RE.sub("", text)).strip()


def _split_sentences(text: str) -> list[str]:
    """Sentences of ``text``. A marker that follows the full stop ("... 6 kg. [C1]") belongs to
    the sentence before it, not to a new one."""
    sentences: list[str] = []
    for raw in _SENTENCE_RE.split(text):
        fragment = raw.strip()
        leading = _LEADING_MARKERS_RE.match(fragment)
        if leading and sentences:
            sentences[-1] = f"{sentences[-1]} {leading.group(0).strip()}"
            fragment = fragment[leading.end() :].strip()
        if fragment:
            sentences.append(fragment)
    return sentences


def claims_by_marker(text: str) -> dict[str, list[str]]:
    """The sentences of ``text`` that cite each marker, with the markers removed.

    The web page uses them to highlight, inside a cited passage, the clause a sentence rests on.
    Lead-ins, list numbering and statements of absence assert nothing a passage could be pointed
    at for, so they are left out, as in ``validate_answer``.
    """
    claims: dict[str, list[str]] = {}
    for sentence in _split_sentences(text):
        claim = _ENUMERATOR_RE.sub(" ", strip_markers(sentence).strip(" -•*\t")).strip()
        claim = re.sub(r"\s+([.,;:!?])", r"\1", claim)  # "6 kg [C1]." leaves "6 kg ."
        if len(claim.split()) < 4 or claim.endswith(":") or _ABSENCE_RE.search(claim):
            continue
        for marker in dict.fromkeys(extract_markers(sentence)):
            claims.setdefault(marker, []).append(claim)
    return claims


def _numbers(text: str) -> set[float]:
    values = set()
    for token in _NUMBER_RE.findall(text):
        try:
            values.add(float(token.replace(",", "")))
        except ValueError:  # pragma: no cover - regex guarantees a parsable number
            continue
    return values


@dataclass(slots=True)
class Validation:
    cited_markers: list[str] = field(default_factory=list)  # valid, unique, first-seen order
    invalid_markers: list[str] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)
    weak_sentences: list[str] = field(default_factory=list)
    unsupported_numbers: list[tuple[str, float]] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (
            self.invalid_markers
            or self.uncited_sentences
            or self.weak_sentences
            or self.unsupported_numbers
            or not self.cited_markers
        )

    def warnings(self) -> list[str]:
        out: list[str] = []
        if not self.cited_markers:
            out.append("The answer cites no source passage.")
        if self.invalid_markers:
            out.append(f"Cites passages that were not provided: {', '.join(self.invalid_markers)}.")
        out.extend(f"No citation for: “{s}”" for s in self.uncited_sentences)
        out.extend(f"Weak support in the cited passage(s): “{s}”" for s in self.weak_sentences)
        out.extend(
            f"The number {n:g} does not appear in the cited passage(s): “{s}”"
            for s, n in self.unsupported_numbers
        )
        return out


def validate_answer(text: str, context: dict[str, Chunk]) -> Validation:
    """Check ``text`` against the passages (keyed by marker id) the model was given."""
    result = Validation()
    seen: set[str] = set()
    for marker in extract_markers(text):
        if marker in context:
            if marker not in seen:
                seen.add(marker)
                result.cited_markers.append(marker)
        elif marker not in result.invalid_markers:
            result.invalid_markers.append(marker)

    for sentence in _split_sentences(text):
        claim = strip_markers(sentence).strip(" -•*\t")
        if len(claim.split()) < 4 or claim.endswith(":") or _ABSENCE_RE.search(claim):
            continue
        valid = [m for m in extract_markers(sentence) if m in context]
        if not valid:
            result.uncited_sentences.append(claim)
            continue
        evidence = " ".join(context[m].text for m in valid)
        claim_terms = {t for t in tokenize(claim) if not t.isdigit()}
        if claim_terms:
            overlap = len(claim_terms & set(tokenize(evidence))) / len(claim_terms)
            if overlap < SUPPORT_THRESHOLD:
                result.weak_sentences.append(claim)
        # The model also sees each passage's document name, so a number there is not invented.
        available = _numbers(" ".join(context[m].context_text for m in valid))
        for number in sorted(_numbers(_ENUMERATOR_RE.sub(" ", claim))):
            if number not in available:
                result.unsupported_numbers.append((claim, number))
    return result
