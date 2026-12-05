"""The evidence gate: abstain *before* calling the LLM when retrieval found nothing relevant.

The gate compares the top reranker score with a threshold calibrated on labelled answerable and
unanswerable questions. It saves money (no API call for out-of-scope questions) and is the first
of two abstention layers; the model's own ``INSUFFICIENT_EVIDENCE`` reply is the second.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvidenceGate:
    threshold: float | None = None  # None: uncalibrated, the gate lets everything through
    signal: str = ""  # which relevance signal the threshold was calibrated for

    def allows(self, relevance: float | None, signal: str) -> bool:
        """True if the question should proceed to generation."""
        if self.threshold is None or relevance is None:
            return True
        if self.signal and signal != self.signal:
            return True  # a threshold for another model is meaningless here; fail open
        return relevance >= self.threshold

    @property
    def active(self) -> bool:
        return self.threshold is not None


def load_gate(path: Path) -> EvidenceGate:
    if not path.exists():
        return EvidenceGate()
    data = json.loads(path.read_text(encoding="utf-8"))
    return EvidenceGate(threshold=data.get("threshold"), signal=data.get("signal", ""))


def save_gate(path: Path, gate: EvidenceGate, details: dict[str, object] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"threshold": gate.threshold, "signal": gate.signal}
    payload.update(details or {})
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class Calibration:
    threshold: float
    recall_answerable: float  # share of answerable questions that pass the gate
    rejection_unanswerable: float  # share of unanswerable questions the gate stops
    auc: float  # how well the signal separates the two groups (0.5 = chance)


def _auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Probability that a random answerable score exceeds a random unanswerable one."""
    if not positive or not negative:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def calibrate_threshold(
    answerable: Sequence[float],
    unanswerable: Sequence[float],
    min_recall: float = 0.95,
) -> Calibration:
    """Pick the strictest threshold that still lets ``min_recall`` of answerable questions pass.

    Protecting answerable questions first is deliberate: wrongly refusing a question the library
    can answer is a worse failure for users than letting the model (which can still abstain) see
    a borderline one.
    """
    if not answerable:
        raise ValueError("Need at least one answerable question to calibrate the gate.")
    ordered = sorted(answerable, reverse=True)
    keep = max(1, math.ceil(min_recall * len(ordered)))
    cutoff = ordered[keep - 1]
    # Place the threshold just below the weakest answerable score that must be kept.
    below = [s for s in [*answerable, *unanswerable] if s < cutoff]
    threshold = (cutoff + max(below)) / 2 if below else cutoff - 1e-6
    recall = sum(s >= threshold for s in answerable) / len(answerable)
    rejection = (
        sum(s < threshold for s in unanswerable) / len(unanswerable)
        if unanswerable
        else float("nan")
    )
    return Calibration(threshold, recall, rejection, _auc(answerable, unanswerable))
