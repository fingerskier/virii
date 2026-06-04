"""Dedup via MinHash clustering + leakage-audit primitives (PLAN.md Phase 2).

Clusters near-identical genomes so we can (a) drop redundant strains that would
otherwise let over-represented species swamp the tail, and (b) *audit* the
clade-aware splits: no MinHash cluster may straddle train and a test set above the
identity threshold, or "generalization" is an illusion.

Scalability: a full pairwise Jaccard is O(N^2). We use MinHash **LSH banding** to
propose candidate near-duplicate pairs in ~linear time, verify each candidate with
the bottom-m Jaccard estimate, and union the survivors. Pure Python, no sourmash /
MMseqs2 required — those plug in via scripts/ for production-scale runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from capseq.features.kmer import jaccard, minhash_sketch

_MASK64 = (1 << 64) - 1


def mash_ani(jac: float, k: int) -> float:
    """Convert a MinHash-Jaccard estimate to a Mash-style ANI (average nucleotide
    identity) estimate.

    MinHash-Jaccard over k-mers falls off steeply with divergence: two 99%-identical
    genomes share only ~J=0.8 of their 12-mers. The Mash distance D = -(1/k)·ln(2J/(1+J))
    inverts that, so a threshold expressed as *identity* (e.g. 0.95 ANI) means what a
    biologist expects. J=1 → ANI 1; J=0 → ANI 0.
    """
    if jac <= 0.0:
        return 0.0
    if jac >= 1.0:
        return 1.0
    d = -(1.0 / k) * math.log(2.0 * jac / (1.0 + jac))
    return max(0.0, min(1.0, 1.0 - d))


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass
class DedupResult:
    cluster_of: dict[str, int]        # accession -> cluster id
    representatives: list[str]         # one accession kept per cluster
    n_clusters: int
    n_dropped: int


def sketch_sequences(
    sequences: list[str], k: int = 12, num: int = 128, canonical: bool = True
) -> list[np.ndarray]:
    return [minhash_sketch(s, k=k, num=num, canonical=canonical) for s in sequences]


def _candidate_pairs(sketches: list[np.ndarray], bands: int) -> set[tuple[int, int]]:
    """LSH banding: sequences sharing any band signature are candidate near-dups."""
    n = len(sketches)
    if n == 0:
        return set()
    num = len(sketches[0])
    bands = max(1, min(bands, num))
    rows = max(1, num // bands)
    buckets: dict[tuple, list[int]] = {}
    for i, sk in enumerate(sketches):
        for b in range(bands):
            band = tuple(int(x) for x in sk[b * rows : (b + 1) * rows])
            buckets.setdefault((b, band), []).append(i)
    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for a in range(len(members)):
            for c in range(a + 1, len(members)):
                pairs.add((members[a], members[c]))
    return pairs


def cluster(
    accessions: list[str],
    sketches: list[np.ndarray],
    threshold: float,
    bands: int = 16,
    kmer_k: int = 12,
) -> dict[str, int]:
    """Single-linkage cluster accessions whose estimated ANI >= threshold.

    The threshold is an *identity* (ANI), so candidate-pair Jaccards are converted
    via :func:`mash_ani` before comparison. Returns accession -> dense cluster id.
    """
    n = len(accessions)
    uf = _UnionFind(n)
    for i, j in _candidate_pairs(sketches, bands):
        if mash_ani(jaccard(sketches[i], sketches[j]), kmer_k) >= threshold:
            uf.union(i, j)
    # densify cluster ids deterministically
    root_to_cid: dict[int, int] = {}
    cluster_of: dict[str, int] = {}
    for idx, acc in enumerate(accessions):
        root = uf.find(idx)
        if root not in root_to_cid:
            root_to_cid[root] = len(root_to_cid)
        cluster_of[acc] = root_to_cid[root]
    return cluster_of


def dedup_dataframe(
    df: pd.DataFrame,
    threshold: float,
    k: int = 12,
    num: int = 128,
    canonical: bool = True,
    bands: int = 16,
    seq_col: str = "sequence",
    id_col: str = "accession",
) -> tuple[pd.DataFrame, DedupResult]:
    """Cluster and keep one representative (the longest sequence) per cluster.

    Returns (deduped_df, DedupResult). The deduped frame gains a ``cluster`` column;
    the full cluster map (including dropped members) is in the result.
    """
    accessions = df[id_col].tolist()
    sequences = df[seq_col].tolist()
    sketches = sketch_sequences(sequences, k=k, num=num, canonical=canonical)
    cluster_of = cluster(accessions, sketches, threshold, bands=bands, kmer_k=k)

    df = df.copy()
    df["cluster"] = df[id_col].map(cluster_of)
    # representative = longest sequence in each cluster (ties broken by accession)
    df["_len"] = df[seq_col].str.len()
    reps = (
        df.sort_values(["cluster", "_len", id_col], ascending=[True, False, True])
        .groupby("cluster", as_index=False)
        .first()
    )
    rep_ids = set(reps[id_col])
    deduped = df[df[id_col].isin(rep_ids)].drop(columns="_len").reset_index(drop=True)

    result = DedupResult(
        cluster_of=cluster_of,
        representatives=sorted(rep_ids),
        n_clusters=len(set(cluster_of.values())),
        n_dropped=len(df) - len(deduped),
    )
    return deduped, result


def audit_leakage(
    split_of: dict[str, str],
    cluster_of: dict[str, int],
) -> dict:
    """Assert no cluster straddles train and any test split.

    ``split_of``: accession -> split name in {train,val,seen_test,novel_test}.
    Returns an audit dict; ``violations`` is empty iff the splits are clean.
    """
    by_cluster: dict[int, set[str]] = {}
    for acc, cid in cluster_of.items():
        sp = split_of.get(acc)
        if sp is None:
            continue
        by_cluster.setdefault(cid, set()).add(sp)

    test_splits = {"seen_test", "novel_test"}
    violations = []
    for cid, splits in by_cluster.items():
        if "train" in splits and (splits & test_splits):
            violations.append({"cluster": int(cid), "splits": sorted(splits)})
        # a cluster spanning both test sets is also leakage between evaluations
        if {"seen_test", "novel_test"} <= splits:
            violations.append({"cluster": int(cid), "splits": sorted(splits)})

    return {
        "n_clusters_audited": len(by_cluster),
        "n_violations": len(violations),
        "violations": violations,
        "clean": len(violations) == 0,
    }
