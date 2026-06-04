"""Nearest-known-relative lookup baseline (PLAN.md Phase 3 — the one to beat).

"Copy the capability of the closest known relative." For each test genome, find
the most similar *training* genome by MinHash-Jaccard and copy its label. This is
the alignment/lookup baseline (the role MMseqs2/Kraken2 play on real data): it
should dominate on the seen-clade test and **collapse on the novel-clade test**,
because by construction no near relative of a novel family exists in training.
That collapse — learned model holding up where lookup falls off — *is* the
experiment.

Pure-Python MinHash stands in for MMseqs2/Kraken2 so the baseline runs anywhere;
scripts/run_mmseqs2.sh and scripts/run_kraken2.sh provide the real-tool path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from capseq.features.kmer import jaccard, minhash_sketch
from capseq.models.common import EVAL_SPLITS, ModelRun, record_target_split


def _nearest(train_sketches: list[np.ndarray], query: np.ndarray) -> tuple[int, float]:
    best_i, best_s = 0, -1.0
    for i, sk in enumerate(train_sketches):
        s = jaccard(sk, query)
        if s > best_s:
            best_i, best_s = i, s
    return best_i, best_s


def run_lookup(
    splits: dict[str, pd.DataFrame],
    targets: list[str],
    classes_for,
    *,
    k: int = 12,
    num: int = 128,
    canonical: bool = True,
    ece_bins: int = 10,
) -> ModelRun:
    run = ModelRun(name="lookup_nearest")
    train = splits["train"].reset_index(drop=True)
    train_sketches = [
        minhash_sketch(s, k=k, num=num, canonical=canonical) for s in train["sequence"]
    ]

    # Confidence proxy = Jaccard similarity to the nearest neighbour (so calibration /
    # the seen→novel confidence drop is visible).
    for target in targets:
        classes = classes_for(target)
        cidx = {c: i for i, c in enumerate(classes)}
        train_labels = train[target].tolist()
        for split in EVAL_SPLITS:
            if split not in splits or len(splits[split]) == 0:
                continue
            sub = splits[split].reset_index(drop=True)
            preds, probas, sims = [], [], []
            for seq in sub["sequence"]:
                q = minhash_sketch(seq, k=k, num=num, canonical=canonical)
                j, sim = _nearest(train_sketches, q)
                label = train_labels[j]
                preds.append(label)
                row = np.full(len(classes), (1.0 - sim) / max(1, len(classes)))
                if label in cidx:
                    row[cidx[label]] = sim + (1.0 - sim) / max(1, len(classes))
                row = row / row.sum() if row.sum() > 0 else row
                probas.append(row)
                sims.append(sim)
            record_target_split(
                run, target, split, sub["accession"].tolist(),
                sub[target].tolist(), preds, classes, np.array(probas), ece_bins,
            )
            run.extra.setdefault("mean_nn_similarity", {})[split] = float(np.mean(sims))
    return run
