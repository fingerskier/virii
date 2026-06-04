"""Clade-aware train / val / seen_test / novel_test splits (PLAN.md Phase 2 — the crux).

The split design is the part most easily gotten wrong, so the contract is explicit:

  * **novel_test** holds out *entire ICTV families* — no sequence from a novel family
    appears anywhere in training. This is the generalization-to-unseen-clades test.
  * **seen_test** is random representatives drawn from *training* families — measures
    in-distribution performance (where lookup baselines should win).
  * **val** is carved from the training pool for early stopping / model selection.
  * **train** is everything else.

Splitting operates on **dedup representatives** (one per MinHash cluster) so redundant
strains can't leak across the boundary, and a leakage audit re-checks cluster integrity
over the *full* pre-dedup manifest. Splits are written to disk once and never recomputed
on the fly (reproducibility guardrail).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from capseq.data.dedup import audit_leakage, dedup_dataframe

SPLIT_NAMES = ["train", "val", "seen_test", "novel_test"]


@dataclass
class SplitResult:
    frame: pd.DataFrame          # dedup representatives with a 'split' column
    audit: dict                  # leakage audit over the full manifest
    coverage: dict               # per-split class coverage
    cluster_of: dict             # accession -> cluster id (full manifest)
    novel_families: list[str]


def _choose_novel_families(
    families: list[str], frac: float, rng: np.random.Generator
) -> set[str]:
    fams = sorted(set(families))
    rng.shuffle(fams)
    n_novel = int(round(frac * len(fams)))
    n_novel = max(1, min(n_novel, len(fams) - 1))  # keep ≥1 family for training
    return set(fams[:n_novel])


def _alloc(n: int, frac: float, want_min_one: bool) -> int:
    """How many of ``n`` items to allocate to a split at the given fraction.

    Rounds, but if ``want_min_one`` and the pool is big enough to spare one
    (n >= 3), guarantees at least 1 so seen_test / val don't silently vanish on
    small datasets.
    """
    k = int(round(frac * n))
    if want_min_one and frac > 0 and k == 0 and n >= 3:
        k = 1
    return k


def _assign_seen_pool(
    df_seen: pd.DataFrame,
    seen_test_frac: float,
    val_frac: float,
    rng: np.random.Generator,
    target: str = "baltimore",
) -> pd.Series:
    """Assign train/val/seen_test within seen families.

    Stratified by ``target`` so rare classes are less likely to vanish from a split;
    pool-level minimums then guarantee seen_test and val are non-empty when the seen
    pool is large enough (>=3 each). Returns a Series indexed like df_seen.
    """
    split = pd.Series(index=df_seen.index, dtype=object)
    strata = (
        df_seen[target] if target in df_seen.columns
        else pd.Series("_all", index=df_seen.index)
    )
    # First pass: stratified rounding (no per-stratum minimum — strata are tiny).
    for _, group_idx in df_seen.groupby(strata).groups.items():
        idx = list(group_idx)
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(seen_test_frac * n))
        n_val = int(round(val_frac * n))
        if n - n_test - n_val < 1 and n >= 1:  # keep >=1 train per stratum
            n_test = min(n_test, max(0, n - 1))
            n_val = min(n_val, max(0, n - 1 - n_test))
        for i, row_idx in enumerate(idx):
            split[row_idx] = "seen_test" if i < n_test else (
                "val" if i < n_test + n_val else "train"
            )
    # Second pass: enforce pool-level minimums by promoting spare train rows.
    n_pool = len(df_seen)
    for name, frac in (("seen_test", seen_test_frac), ("val", val_frac)):
        target_n = _alloc(n_pool, frac, want_min_one=True)
        have = int((split == name).sum())
        if have < target_n:
            spare = [i for i in df_seen.index if split[i] == "train"]
            rng.shuffle(spare)
            for i in spare[: target_n - have]:
                # don't strip the last training example
                if int((split == "train").sum()) <= 1:
                    break
                split[i] = name
    return split


def make_splits(
    manifest: pd.DataFrame,
    *,
    seed: int,
    holdout_level: str = "family",
    novel_test_frac: float = 0.20,
    seen_test_frac: float = 0.10,
    val_frac: float = 0.10,
    dedup_identity: float = 0.95,
    min_family_size: int = 1,
    minhash_k: int = 12,
    minhash_num: int = 128,
    targets: list[str] | None = None,
) -> SplitResult:
    """Compute clade-aware splits with dedup + leakage audit + coverage table."""
    targets = targets or ["baltimore", "host_domain"]
    rng = np.random.default_rng(seed)
    fam_col = "ictv_family" if holdout_level == "family" else "ictv_genus"

    # 1) Dedup → representatives + full cluster map.
    deduped, dd = dedup_dataframe(
        manifest, threshold=dedup_identity, k=minhash_k, num=minhash_num
    )

    # 2) Drop tiny families (computed on representatives).
    if min_family_size > 1:
        sizes = deduped[fam_col].value_counts()
        keep = set(sizes[sizes >= min_family_size].index)
        deduped = deduped[deduped[fam_col].isin(keep)].reset_index(drop=True)

    # 3) Hold out entire families as novel_test.
    novel_families = _choose_novel_families(
        deduped[fam_col].tolist(), novel_test_frac, rng
    )
    is_novel = deduped[fam_col].isin(novel_families)
    deduped = deduped.copy()
    deduped["split"] = pd.Series(index=deduped.index, dtype=object)
    deduped.loc[is_novel, "split"] = "novel_test"

    # 4) Within seen families, carve seen_test / val / train.
    seen_idx = deduped.index[~is_novel]
    seen_split = _assign_seen_pool(
        deduped.loc[seen_idx], seen_test_frac, val_frac, rng,
        target="baltimore" if "baltimore" in targets else targets[0],
    )
    deduped.loc[seen_idx, "split"] = seen_split

    # 5) Leakage audit over the FULL manifest: every original accession inherits the
    #    split of its cluster representative; assert no cluster spans train/test.
    rep_split = dict(zip(deduped["accession"], deduped["split"]))
    cluster_to_split = {}
    for acc, cid in dd.cluster_of.items():
        if acc in rep_split:
            cluster_to_split[cid] = rep_split[acc]
    split_of_all = {
        acc: cluster_to_split.get(cid)
        for acc, cid in dd.cluster_of.items()
    }
    split_of_all = {a: s for a, s in split_of_all.items() if s is not None}
    audit = audit_leakage(split_of_all, dd.cluster_of)

    # Family-disjointness cross-check (the generalization guarantee).
    train_like_fams = set(
        deduped.loc[deduped["split"].isin(["train", "val", "seen_test"]), fam_col]
    )
    fam_overlap = sorted(novel_families & train_like_fams)
    audit["holdout_level"] = holdout_level
    audit["novel_family_overlap_with_train"] = fam_overlap
    audit["family_disjoint"] = len(fam_overlap) == 0
    audit["clean"] = audit["clean"] and audit["family_disjoint"]
    audit["dedup_dropped"] = dd.n_dropped
    audit["n_clusters"] = dd.n_clusters

    # 6) Coverage table: which classes appear in each split (report gaps honestly).
    coverage = build_coverage(deduped, targets)

    return SplitResult(
        frame=deduped,
        audit=audit,
        coverage=coverage,
        cluster_of=dd.cluster_of,
        novel_families=sorted(novel_families),
    )


def build_coverage(frame: pd.DataFrame, targets: list[str]) -> dict:
    coverage: dict = {"counts": {}, "missing_classes": {}}
    for split in SPLIT_NAMES:
        sub = frame[frame["split"] == split]
        coverage["counts"][split] = {"n": int(len(sub))}
        for t in targets:
            if t in frame.columns:
                vc = sub[t].value_counts().to_dict()
                coverage["counts"][split][t] = {str(k): int(v) for k, v in vc.items()}
    # classes present overall but absent from a given split
    for t in targets:
        if t not in frame.columns:
            continue
        all_classes = set(frame[t].dropna().unique())
        coverage["missing_classes"][t] = {}
        for split in SPLIT_NAMES:
            present = set(frame.loc[frame["split"] == split, t].dropna().unique())
            missing = sorted(all_classes - present)
            if missing:
                coverage["missing_classes"][t][split] = missing
    return coverage


def write_splits(result: SplitResult, processed_dir: str | Path, reports_dir: str | Path) -> dict:
    """Persist the four split files + audit + coverage. Returns the written paths."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    splits_dir = processed_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for split in SPLIT_NAMES:
        sub = result.frame[result.frame["split"] == split].reset_index(drop=True)
        p = splits_dir / f"{split}.parquet"
        sub.to_parquet(p, index=False)
        paths[split] = str(p)
    # combined
    combined = splits_dir / "splits.parquet"
    result.frame.to_parquet(combined, index=False)
    paths["combined"] = str(combined)

    audit_path = reports_dir / "leakage_audit.json"
    audit_path.write_text(json.dumps(result.audit, indent=2))
    paths["leakage_audit"] = str(audit_path)

    cov_path = reports_dir / "coverage.json"
    cov_path.write_text(json.dumps(result.coverage, indent=2))
    paths["coverage"] = str(cov_path)
    return paths


def load_splits(processed_dir: str | Path) -> dict[str, pd.DataFrame]:
    splits_dir = Path(processed_dir) / "splits"
    out = {}
    for split in SPLIT_NAMES:
        p = splits_dir / f"{split}.parquet"
        if p.exists():
            out[split] = pd.read_parquet(p)
    return out
