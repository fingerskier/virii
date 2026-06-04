"""Evaluation metrics: macro-F1 over present classes, ECE range, confusion shape."""

import numpy as np

from capseq.eval.metrics import compute_metrics, expected_calibration_error


CLASSES = ["dsDNA", "ssDNA", "ssRNA(+)", "ssRNA(-)", "dsRNA", "ssRNA-RT", "dsDNA-RT"]


def test_perfect_prediction_macro_f1_is_one():
    y = ["dsDNA", "ssDNA", "ssRNA(+)"]
    m = compute_metrics(y, list(y), CLASSES)
    assert m["macro_f1"] == 1.0
    assert m["accuracy"] == 1.0


def test_macro_f1_uses_present_classes_only():
    # only 2 of 7 classes present; a perfect model must still score 1.0 (not ~2/7)
    y = ["ssDNA", "ssRNA(-)", "ssDNA"]
    m = compute_metrics(y, list(y), CLASSES)
    assert m["macro_f1"] == 1.0
    assert m["n_classes_present"] == 2


def test_confusion_matrix_spans_full_label_space():
    y = ["dsDNA", "ssDNA"]
    m = compute_metrics(y, ["dsDNA", "dsDNA"], CLASSES)
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (len(CLASSES), len(CLASSES))


def test_empty_split():
    m = compute_metrics([], [], CLASSES)
    assert m["n"] == 0


def test_ece_in_unit_range():
    y = ["dsDNA", "ssDNA", "ssDNA"]
    proba = np.array([[0.9, 0.1] + [0] * 5, [0.2, 0.8] + [0] * 5, [0.6, 0.4] + [0] * 5])
    ece = expected_calibration_error(y, proba, CLASSES, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_metrics_include_ece_when_proba_given():
    y = ["dsDNA", "ssDNA"]
    proba = np.array([[0.8, 0.2] + [0] * 5, [0.3, 0.7] + [0] * 5])
    m = compute_metrics(y, ["dsDNA", "ssDNA"], CLASSES, y_proba=proba)
    assert "ece" in m
