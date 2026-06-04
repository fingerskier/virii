"""k-mer + logistic-regression / random-forest baseline (PLAN.md Phase 3).

The trivial alignment-free floor (VirFinder-style): k-mer frequency vectors fed to
a linear or tree classifier, one model per target. CPU-cheap. This is *not* the
baseline the learned model must beat by the most — that's the lookup baseline — but
it's the honest minimum bar and a useful representation-quality check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from capseq.features.kmer import kmer_frequencies
from capseq.models.common import (
    EVAL_SPLITS,
    ModelRun,
    align_proba_columns,
    proba_to_labels,
    record_target_split,
)


def _make_model(kind: str, seed: int):
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=seed, class_weight="balanced"
        )
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


def run_baseline(
    splits: dict[str, pd.DataFrame],
    targets: list[str],
    classes_for,
    *,
    k: int = 4,
    canonical: bool = True,
    model: str = "logreg",
    seed: int = 1337,
    ece_bins: int = 10,
) -> ModelRun:
    """Fit one classifier per target on train k-mers; evaluate on seen/novel test."""
    run = ModelRun(name=f"kmer_{model}")
    train = splits["train"]
    X_train, _ = kmer_frequencies(train["sequence"].tolist(), k=k, canonical=canonical)

    # Pre-featurize eval splits once.
    eval_feats = {}
    for split in EVAL_SPLITS:
        if split in splits and len(splits[split]) > 0:
            Xs, _ = kmer_frequencies(splits[split]["sequence"].tolist(), k=k, canonical=canonical)
            eval_feats[split] = Xs

    for target in targets:
        classes = classes_for(target)
        y_train = train[target].tolist()
        if len(set(y_train)) < 2:
            # Degenerate: a single class in train — predict it everywhere.
            for split, Xs in eval_feats.items():
                sub = splits[split]
                pred = [y_train[0]] * len(sub)
                proba = np.zeros((len(sub), len(classes)))
                if y_train[0] in classes:
                    proba[:, classes.index(y_train[0])] = 1.0
                record_target_split(
                    run, target, split, sub["accession"].tolist(),
                    sub[target].tolist(), pred, classes, proba, ece_bins,
                )
            continue

        clf = _make_model(model, seed)
        clf.fit(X_train, y_train)
        model_classes = list(clf.classes_)
        for split, Xs in eval_feats.items():
            sub = splits[split]
            proba_raw = clf.predict_proba(Xs)
            proba = align_proba_columns(model_classes, classes, proba_raw)
            pred = proba_to_labels(proba, classes)
            record_target_split(
                run, target, split, sub["accession"].tolist(),
                sub[target].tolist(), pred, classes, proba, ece_bins,
            )
    return run
