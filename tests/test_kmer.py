"""Feature primitives: k-mer frequencies, canonicalization, MinHash/Jaccard."""

import numpy as np

from capseq.features.kmer import (
    canonical_kmer,
    jaccard,
    kmer_frequencies,
    kmer_vocabulary,
    minhash_sketch,
    reverse_complement,
)


def test_reverse_complement():
    assert reverse_complement("ACGT") == "ACGT"
    assert reverse_complement("AAAA") == "TTTT"
    assert reverse_complement("GATTACA") == "TGTAATC"


def test_canonical_kmer():
    assert canonical_kmer("AAAA") == "AAAA"
    assert canonical_kmer("TTTT") == "AAAA"  # rc of AAAA
    assert canonical_kmer("ACGT") == "ACGT"  # self-rc


def test_kmer_vocabulary_canonical_smaller():
    full = kmer_vocabulary(4, canonical=False)
    canon = kmer_vocabulary(4, canonical=True)
    assert len(full) == 256
    assert len(canon) < len(full)


def test_kmer_frequencies_normalized():
    X, vocab = kmer_frequencies(["ACGTACGTACGT", "GGGGCCCCAAAA"], k=3)
    assert X.shape == (2, len(vocab))
    assert np.allclose(X.sum(axis=1), 1.0)


def test_kmer_handles_ambiguous_and_short():
    X, vocab = kmer_frequencies(["ACGTNNNNACGT", "AC"], k=4)
    assert X.shape[0] == 2
    assert X[1].sum() == 0.0  # "AC" shorter than k → all-zero row


def test_minhash_self_jaccard_is_one():
    s = "ACGTACGTTTGGCCAA" * 8
    sk = minhash_sketch(s, k=8, num=64)
    assert jaccard(sk, sk) == 1.0


def test_minhash_disjoint_low_jaccard():
    a = minhash_sketch("A" * 200, k=8, num=64)
    b = minhash_sketch("ACGTGGCC" * 50, k=8, num=64)
    assert jaccard(a, b) < 0.2


def test_minhash_similar_high_jaccard():
    import random

    rng = random.Random(0)
    base = "".join(rng.choice("ACGT") for _ in range(1000))  # varied, not repetitive
    near = list(base)
    for i in range(0, len(near), 200):  # ~0.5% point mutations
        near[i] = "A" if near[i] != "A" else "C"
    near = "".join(near)
    j = jaccard(minhash_sketch(base, k=8, num=128), minhash_sketch(near, k=8, num=128))
    assert j > 0.7  # near-identical sequences keep most shared k-mers
