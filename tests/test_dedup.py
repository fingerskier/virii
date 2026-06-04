"""Phase 2 dedup: Mash-ANI clustering folds near-dups; leakage audit catches spans."""

import numpy as np

from capseq.data.dedup import (
    audit_leakage,
    cluster,
    dedup_dataframe,
    mash_ani,
    sketch_sequences,
)
from capseq.features.kmer import reverse_complement


def test_mash_ani_monotonic_and_bounded():
    assert mash_ani(1.0, 12) == 1.0
    assert mash_ani(0.0, 12) == 0.0
    # 99%-identical genomes share ~0.8 of 12-mers but ANI must read ~0.99
    assert mash_ani(0.8, 12) > 0.95


def test_dedup_folds_near_duplicates(manifest):
    # the synthetic fixture contains near-duplicates → some rows must collapse
    deduped, result = dedup_dataframe(manifest, threshold=0.95, k=12, num=128)
    assert result.n_dropped > 0
    assert len(deduped) == len(manifest) - result.n_dropped
    assert result.n_clusters == len(deduped)


def test_identical_sequences_cluster_together():
    seqs = ["ACGTGGCCAATT" * 30, "ACGTGGCCAATT" * 30, "TTTTAAAACCCC" * 30]
    accs = ["a", "b", "c"]
    sketches = sketch_sequences(seqs, k=12, num=128)
    cl = cluster(accs, sketches, threshold=0.95, kmer_k=12)
    assert cl["a"] == cl["b"]
    assert cl["c"] != cl["a"]


def test_audit_detects_clean_and_violation():
    # cluster 0 spans train+novel_test → violation; cluster 1 is clean
    cluster_of = {"x": 0, "y": 0, "z": 1, "w": 1}
    split_of = {"x": "train", "y": "novel_test", "z": "train", "w": "val"}
    audit = audit_leakage(split_of, cluster_of)
    assert not audit["clean"]
    assert audit["n_violations"] >= 1

    clean = audit_leakage({"x": "train", "y": "train"}, {"x": 0, "y": 0})
    assert clean["clean"]
