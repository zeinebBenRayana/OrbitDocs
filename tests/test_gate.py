import math

import pytest

from orbitdocs.generation.gate import EvidenceGate, calibrate_threshold, load_gate, save_gate


def test_uncalibrated_gate_lets_everything_through():
    assert EvidenceGate().allows(0.0, "rerank:m")
    assert EvidenceGate(threshold=0.5).allows(None, "rerank:m")


def test_gate_compares_with_threshold():
    gate = EvidenceGate(threshold=0.5, signal="rerank:m")
    assert gate.allows(0.7, "rerank:m")
    assert not gate.allows(0.3, "rerank:m")


def test_a_threshold_for_another_model_fails_open():
    gate = EvidenceGate(threshold=0.5, signal="rerank:old")
    assert gate.allows(0.0, "rerank:new")


def test_calibration_keeps_the_requested_share_of_answerable_questions():
    answerable = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    cal = calibrate_threshold(answerable, [0.0, 0.01], min_recall=0.9)
    assert cal.recall_answerable >= 0.9
    assert cal.rejection_unanswerable == 1.0


def test_threshold_sits_between_groups_when_they_separate():
    cal = calibrate_threshold([0.8, 0.9, 0.7], [0.1, 0.2, 0.3], min_recall=1.0)
    assert 0.3 < cal.threshold < 0.7
    assert cal.auc == 1.0


def test_overlapping_groups_report_weak_separation():
    cal = calibrate_threshold([0.5, 0.4, 0.6], [0.5, 0.4, 0.6])
    assert cal.auc == pytest.approx(0.5)


def test_no_unanswerable_examples_gives_nan_metrics():
    cal = calibrate_threshold([0.5, 0.6], [])
    assert math.isnan(cal.rejection_unanswerable) and math.isnan(cal.auc)


def test_calibration_needs_answerable_questions():
    with pytest.raises(ValueError, match="answerable"):
        calibrate_threshold([], [0.1])


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "idx" / "gate.json"
    save_gate(path, EvidenceGate(0.42, "rerank:m"), {"auc": 0.9})
    gate = load_gate(path)
    assert gate.threshold == 0.42 and gate.signal == "rerank:m"
    assert not load_gate(tmp_path / "missing.json").active
