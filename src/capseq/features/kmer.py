"""k-mer frequency features + MinHash sketches (PLAN.md Phase 2/3).

Two cheap, alignment-free sequence representations:

  * `kmer_frequencies` — fixed-length canonical k-mer frequency vectors, the
    classic VirFinder-style baseline featurization (CPU-cheap, no model needed).

  * `minhash_sketch` / `jaccard` — bottom-`m` MinHash over canonical k-mers, used
    both for dedup clustering and for the "nearest known relative" lookup baseline.
    This is a pure-Python stand-in for sourmash/MMseqs2 so the pipeline runs with
    no external bioinformatics tooling; the real tools plug in via scripts/.
"""

from __future__ import annotations

from itertools import product

import numpy as np

_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_VALID = set("ACGT")


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _clean(seq: str) -> str:
    """Uppercase and map any non-ACGT character (N, IUPAC ambiguity) to nothing.

    Ambiguous bases are dropped rather than imputed; for k-mer counting this just
    breaks the affected windows, which is the conventional cheap handling.
    """
    seq = seq.upper().replace("U", "T")
    if set(seq) <= _VALID:
        return seq
    return "".join(c for c in seq if c in _VALID)


def canonical_kmer(kmer: str) -> str:
    rc = kmer.translate(_COMPLEMENT)[::-1]
    return kmer if kmer <= rc else rc


def kmer_vocabulary(k: int, canonical: bool = True) -> list[str]:
    """Sorted list of (canonical) k-mers defining vector column order."""
    all_kmers = ("".join(p) for p in product("ACGT", repeat=k))
    if not canonical:
        return sorted(all_kmers)
    return sorted({canonical_kmer(km) for km in all_kmers})


def kmer_frequencies(
    sequences: list[str], k: int = 4, canonical: bool = True
) -> tuple[np.ndarray, list[str]]:
    """Return (X, vocab): row-normalized k-mer frequency matrix and column names.

    Each row sums to 1 (or is all-zero for sequences shorter than k after cleaning).
    """
    vocab = kmer_vocabulary(k, canonical)
    index = {km: i for i, km in enumerate(vocab)}
    X = np.zeros((len(sequences), len(vocab)), dtype=np.float32)
    for r, seq in enumerate(sequences):
        s = _clean(seq)
        if len(s) < k:
            continue
        for i in range(len(s) - k + 1):
            km = s[i : i + k]
            if canonical:
                km = canonical_kmer(km)
            j = index.get(km)
            if j is not None:
                X[r, j] += 1.0
        total = X[r].sum()
        if total > 0:
            X[r] /= total
    return X, vocab


# ---- MinHash (bottom-m sketch over canonical k-mers) -----------------------------

_MASK64 = (1 << 64) - 1


def _hash_kmer(kmer: str) -> int:
    # Deterministic 64-bit hash independent of PYTHONHASHSEED.
    h = 1469598103934665603
    for ch in kmer:
        h ^= ord(ch)
        h = (h * 1099511628211) & _MASK64
    return h


def minhash_sketch(seq: str, k: int = 12, num: int = 128, canonical: bool = True) -> np.ndarray:
    """Bottom-`num` MinHash sketch: the `num` smallest distinct k-mer hashes.

    Returns a sorted uint64 array (padded with max-uint64 if too few k-mers).
    """
    s = _clean(seq)
    hashes: set[int] = set()
    if len(s) >= k:
        for i in range(len(s) - k + 1):
            km = s[i : i + k]
            if canonical:
                km = canonical_kmer(km)
            hashes.add(_hash_kmer(km))
    smallest = sorted(hashes)[:num]
    if len(smallest) < num:
        smallest = smallest + [_MASK64] * (num - len(smallest))
    return np.array(smallest, dtype=np.uint64)


def jaccard(sketch_a: np.ndarray, sketch_b: np.ndarray) -> float:
    """Estimate Jaccard similarity from two equal-length bottom-m sketches.

    Uses the merged bottom-m estimator: take the m smallest hashes across the
    union, count how many are shared by both sketches.
    """
    m = len(sketch_a)
    set_a = set(int(x) for x in sketch_a if int(x) != _MASK64)
    set_b = set(int(x) for x in sketch_b if int(x) != _MASK64)
    if not set_a and not set_b:
        return 1.0
    union_sorted = sorted(set_a | set_b)[:m]
    if not union_sorted:
        return 0.0
    shared = sum(1 for h in union_sorted if h in set_a and h in set_b)
    return shared / len(union_sorted)
