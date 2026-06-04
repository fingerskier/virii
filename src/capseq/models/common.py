"""Shared helpers for the model phases (baseline / lookup / probe / finetune).

Every model phase produces the same result shape so the report layer can treat
them uniformly:

    ModelRun.metrics[target][split]      -> metrics dict (see eval.metrics)
    ModelRun.predictions[target][split]  -> {accession, y_true, y_pred, y_proba}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from capseq.eval.metrics import compute_metrics

EVAL_SPLITS = ["seen_test", "novel_test"]


@dataclass
class ModelRun:
    name: str
    metrics: dict = field(default_factory=dict)       # target -> split -> metrics
    predictions: dict = field(default_factory=dict)   # target -> split -> arrays
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"name": self.name, "metrics": self.metrics, "extra": self.extra}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2))
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelRun":
        d = json.loads(Path(path).read_text())
        return cls(name=d["name"], metrics=d.get("metrics", {}), extra=d.get("extra", {}))


def record_target_split(
    run: ModelRun,
    target: str,
    split: str,
    accessions: list[str],
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
    y_proba: np.ndarray | None = None,
    ece_bins: int = 10,
) -> None:
    """Compute metrics for one (target, split) and stash predictions for the report."""
    run.metrics.setdefault(target, {})[split] = compute_metrics(
        y_true, y_pred, classes, y_proba=y_proba, ece_bins=ece_bins
    )
    run.predictions.setdefault(target, {})[split] = {
        "accession": list(accessions),
        "y_true": list(y_true),
        "y_pred": list(y_pred),
        "y_proba": None if y_proba is None else np.asarray(y_proba).tolist(),
    }


def proba_to_labels(proba: np.ndarray, classes: list[str]) -> list[str]:
    idx = np.asarray(proba).argmax(axis=1)
    return [classes[i] for i in idx]


def align_proba_columns(
    model_classes: list[str], full_classes: list[str], proba: np.ndarray
) -> np.ndarray:
    """Re-order/pad a classifier's probability columns to the frozen class space.

    sklearn only emits columns for classes seen in training; map them onto the full
    frozen label list (missing classes get probability 0) so every model's proba is
    directly comparable and ECE-aligned.
    """
    proba = np.asarray(proba)
    out = np.zeros((proba.shape[0], len(full_classes)), dtype=float)
    col = {c: i for i, c in enumerate(full_classes)}
    for j, c in enumerate(model_classes):
        if c in col:
            out[:, col[c]] = proba[:, j]
    return out
