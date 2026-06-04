"""Linear / MLP probe on frozen embeddings (PLAN.md Phase 4 — DECISION GATE).

Trains a lightweight head per target on *frozen* backbone embeddings. This is the
cheap signal check: if the probe does **not** beat the k-mer baseline on the
novel-clade test, the backbone/representation carries no extra generalizable signal
and the plan says STOP before spending on fine-tuning. ``phase4_decision`` computes
exactly that comparison so the CLI/report can surface it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from capseq.features.embed import embed_sequences
from capseq.models.common import (
    EVAL_SPLITS,
    ModelRun,
    align_proba_columns,
    proba_to_labels,
    record_target_split,
)


def _make_head(kind: str, seed: int):
    if kind == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(256,), max_iter=300, early_stopping=False,
            random_state=seed,
        )
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


def run_probe(
    splits: dict[str, pd.DataFrame],
    targets: list[str],
    classes_for,
    *,
    backbone: str = "dnabert2",
    hf_id: str = "zhihan1996/DNABERT-2-117M",
    pooling: str = "mean",
    max_tokens: int = 512,
    head: str = "logreg",
    cache_dir: str | None = None,
    seed: int = 1337,
    ece_bins: int = 10,
    force_fallback: bool = False,
) -> ModelRun:
    # Embed train + eval splits (cached by accession).
    def emb_for(df: pd.DataFrame):
        return embed_sequences(
            df["accession"].tolist(), df["sequence"].tolist(),
            backbone=backbone, hf_id=hf_id, pooling=pooling, max_tokens=max_tokens,
            cache_dir=cache_dir, seed=seed, force_fallback=force_fallback,
        )

    train = splits["train"]
    X_train, backend = emb_for(train)
    run = ModelRun(name=f"probe_{backend}_{head}")
    run.extra["backend"] = backend

    eval_emb = {}
    for split in EVAL_SPLITS:
        if split in splits and len(splits[split]) > 0:
            eval_emb[split], _ = emb_for(splits[split])

    for target in targets:
        classes = classes_for(target)
        y_train = train[target].tolist()
        if len(set(y_train)) < 2:
            for split, Xs in eval_emb.items():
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
        clf = _make_head(head, seed)
        clf.fit(X_train, y_train)
        model_classes = list(clf.classes_)
        for split, Xs in eval_emb.items():
            sub = splits[split]
            proba = align_proba_columns(model_classes, classes, clf.predict_proba(Xs))
            pred = proba_to_labels(proba, classes)
            record_target_split(
                run, target, split, sub["accession"].tolist(),
                sub[target].tolist(), pred, classes, proba, ece_bins,
            )
    return run


def phase4_decision(probe_run: ModelRun, baseline_run: ModelRun, targets: list[str]) -> dict:
    """The Phase 4 gate: does the probe beat the k-mer baseline on novel-clade?

    Returns a structured decision (never auto-advances — the CLI surfaces it).
    """
    rows = []
    proceed = False
    for target in targets:
        probe_f1 = _novel_f1(probe_run, target)
        base_f1 = _novel_f1(baseline_run, target)
        beats = probe_f1 is not None and base_f1 is not None and probe_f1 > base_f1
        proceed = proceed or beats
        rows.append({
            "target": target,
            "probe_novel_macro_f1": probe_f1,
            "baseline_novel_macro_f1": base_f1,
            "probe_beats_baseline": beats,
        })
    return {
        "per_target": rows,
        "recommendation": "PROCEED to fine-tune" if proceed else "STOP — no signal beyond k-mers",
        "proceed": proceed,
        "note": (
            "Phase 4 is a hard decision checkpoint (PLAN.md). The probe must beat the "
            "k-mer baseline on the NOVEL-clade test on at least one target to justify "
            "fine-tuning. With the fallback featurizer this is expected to read STOP."
        ),
        "backend": probe_run.extra.get("backend"),
    }


def _novel_f1(run: ModelRun, target: str):
    node = run.metrics.get(target, {}).get("novel_test", {})
    return node.get("macro_f1")
