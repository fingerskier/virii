"""Evaluation metrics (PLAN.md Phase 3-6 evaluation spec).

Headline metric is **macro-F1** (imbalance-robust); we also report balanced
accuracy, per-class F1, confusion matrices, and ECE (calibration). Everything is
computed against the frozen class list for a target so that absent classes still
occupy a fixed index (and show up as zeros, not silently dropped).
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
    y_proba: np.ndarray | None = None,
    ece_bins: int = 10,
) -> dict:
    """Return a metrics dict for one target on one split.

    ``classes`` is the frozen label space (defines confusion-matrix axes). ``y_proba``
    (optional, shape [n, n_classes] aligned to ``classes``) enables ECE.
    """
    if len(y_true) == 0:
        return {"n": 0, "note": "empty split"}

    labels = list(classes)
    # Headline macro-F1 is computed over the classes actually present in y_true for
    # this split (the classes under test), NOT the full frozen label space. This is
    # identical across models on the same split (depends only on y_true) and avoids
    # absent classes — common on a novel clade with few Baltimore types — capping the
    # score (e.g. 2 present of 7 classes would ceil a perfect model at ~0.29). The
    # confusion matrix and per-class table below still span the full frozen space.
    present = [c for c in labels if c in set(y_true)]
    # Evaluating over a fixed/disjoint class space legitimately produces predictions
    # for classes absent from y_true; sklearn's resulting warnings are benign here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=UndefinedMetricWarning)
        macro_f1 = float(
            f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
        )
        bal_acc = _safe_balanced_accuracy(y_true, y_pred, labels)
        prec, rec, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
    accuracy = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
    per_class = {
        c: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, c in enumerate(labels)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    out = {
        "n": int(len(y_true)),
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": accuracy,
        "n_classes_present": len(present),
        "classes_present": present,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classes": labels,
    }
    if y_proba is not None:
        out["ece"] = expected_calibration_error(y_true, y_proba, labels, n_bins=ece_bins)
    return out


def _safe_balanced_accuracy(y_true, y_pred, labels) -> float:
    # balanced_accuracy_score ignores `labels`; restrict to classes present in y_true.
    present = [c for c in labels if c in set(y_true)]
    if not present:
        return 0.0
    try:
        return float(balanced_accuracy_score(y_true, y_pred))
    except ValueError:
        return 0.0


def expected_calibration_error(
    y_true: list[str], y_proba: np.ndarray, classes: list[str], n_bins: int = 10
) -> float:
    """Standard top-label ECE: |confidence - accuracy| averaged over confidence bins."""
    y_proba = np.asarray(y_proba)
    if y_proba.ndim != 2 or y_proba.shape[0] != len(y_true):
        return float("nan")
    class_index = {c: i for i, c in enumerate(classes)}
    conf = y_proba.max(axis=1)
    pred_idx = y_proba.argmax(axis=1)
    correct = np.array(
        [class_index.get(t, -1) == p for t, p in zip(y_true, pred_idx)], dtype=float
    )
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = conf[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def summarize_headline(metrics_by_model: dict) -> dict:
    """Extract the headline comparison: novel-clade macro-F1 per model/target.

    Input shape: metrics_by_model[model][target][split] = metrics dict.
    """
    headline: dict = {}
    for model, by_target in metrics_by_model.items():
        headline[model] = {}
        for target, by_split in by_target.items():
            headline[model][target] = {
                "seen_macro_f1": _get(by_split, "seen_test", "macro_f1"),
                "novel_macro_f1": _get(by_split, "novel_test", "macro_f1"),
            }
    return headline


def _get(by_split: dict, split: str, key: str):
    node = by_split.get(split) or {}
    return node.get(key)
