"""Synthetic viral-genome fixture generator (PLAN.md Phase 0 smoke test).

Produces a small, fully deterministic dataset that exercises every phase of the
pipeline without any network access or real genomes. Crucially the synthetic
sequences carry *two independent kinds of structure* so the experiment is
meaningful even on toy data:

  1. **Capability signal** — Baltimore class and host domain bias the nucleotide
     composition (GC content) and seed class-specific k-mer motifs. A model *can*
     learn to predict the label from sequence.

  2. **Clade signal** — each sequence belongs to a synthetic family/genus with a
     shared family-specific motif. This is what clade-aware splits hold out, and
     what the lookup baseline keys on. Holding out whole families therefore
     removes the easy "copy the near-identical relative" shortcut, exactly as on
     real data.

The generator also emits a couple of near-duplicate sequences per family so the
dedup + leakage-audit machinery has something to catch.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from capseq import BALTIMORE_CLASSES, HOST_DOMAINS

_NUC = "ACGT"

# GC-content target per Baltimore class — a coarse, learnable composition signal,
# spread out so the five classes used by default_spec are separable.
_GC_BY_BALTIMORE = {
    "dsDNA": 0.66,
    "ssDNA": 0.40,
    "dsRNA": 0.58,
    "ssRNA(+)": 0.32,
    "ssRNA(-)": 0.50,
    "ssRNA-RT": 0.54,
    "dsDNA-RT": 0.62,
}

# A class-specific motif, inserted densely so it dominates the k-mer profile *for
# that class regardless of family* — i.e. a signal a learned/k-mer model can pick up
# and carry to an unseen family, but that a nearest-neighbour lookup can't reach
# once the whole family is held out.
_MOTIF_BY_BALTIMORE = {
    "dsDNA": "GCGCATGC",
    "ssDNA": "ATATTAAT",
    "dsRNA": "GATCAGGA",
    "ssRNA(+)": "TTATTTAA",
    "ssRNA(-)": "CTACTTAC",
    "ssRNA-RT": "GAGGACAG",
    "dsDNA-RT": "CCGTCCAT",
}

# A host-domain-specific motif — an independent learnable axis so host_domain is
# not a deterministic function of Baltimore class.
_MOTIF_BY_HOST = {
    "Bacteria": "AAGGTTCA",
    "Archaea": "TTCCAAGT",
    "Eukaryota": "GGAACCTA",
}


@dataclass
class SyntheticFamily:
    name: str
    genus: str
    baltimore: str
    host_domain: str
    n_members: int
    motif: str
    near_dup_members: int = 0  # how many members are near-duplicates of member 0


@dataclass
class SyntheticSpec:
    """Deterministic description of the toy dataset."""

    seed: int = 1337
    families: list[SyntheticFamily] = field(default_factory=list)
    min_len: int = 600
    max_len: int = 1400


def default_spec(seed: int = 1337) -> SyntheticSpec:
    """A ~50-sequence fixture spanning 5 Baltimore classes × 3 families each.

    Designed so the toy data actually exercises the *experiment*, not just the code:
      * Each Baltimore class spans **multiple families**, so holding out a whole
        family still leaves that class in training — the model must *generalize the
        capability to an unseen clade*, which is the whole point. (Contrast: if a
        class lived in a single family, holding it out would make it unlearnable and
        the test meaningless.)
      * Host domain is driven by its own motif, uncorrelated-enough with Baltimore
        class that it can't be trivially inferred from it.
      * Class signal (GC + dense class motif) is family-independent → learnable and
        transferable; family signal (a weak per-family motif) is what the lookup
        baseline keys on → collapses when the family is unseen.
      * A few near-duplicate sequences exist for the dedup / leakage audit.
    """
    rng = random.Random(seed)
    # baltimore class -> host domain for each of its 3 families. Hosts vary within a
    # class so host_domain != f(baltimore).
    class_hosts = {
        "dsDNA": ["Bacteria", "Bacteria", "Eukaryota"],
        "ssDNA": ["Bacteria", "Eukaryota", "Archaea"],
        "ssRNA(+)": ["Eukaryota", "Eukaryota", "Bacteria"],
        "ssRNA(-)": ["Eukaryota", "Eukaryota", "Archaea"],
        "dsRNA": ["Eukaryota", "Bacteria", "Eukaryota"],
    }
    families: list[SyntheticFamily] = []
    i = 0
    for balt, hosts in class_hosts.items():
        for fam_in_class, host in enumerate(hosts):
            n = rng.choice([3, 4, 4, 5])
            motif = "".join(rng.choice(_NUC) for _ in range(8))
            families.append(
                SyntheticFamily(
                    name=f"Synthoviridae{i:02d}",
                    genus=f"Synthovirus{i:02d}",
                    baltimore=balt,
                    host_domain=host,
                    n_members=n,
                    motif=motif,
                    near_dup_members=1 if n >= 4 else 0,
                )
            )
            i += 1
    return SyntheticSpec(seed=seed, families=families)


def _insert_motif(rng: random.Random, seq: list, motif: str, n_insert: int) -> None:
    if not motif:
        return
    for _ in range(n_insert):
        pos = rng.randint(0, max(0, len(seq) - len(motif)))
        seq[pos:pos + len(motif)] = list(motif)


def _biased_sequence(rng: random.Random, length: int, gc: float,
                     class_motif: str, host_motif: str, family_motif: str) -> str:
    """Generate a sequence with the requested GC bias and embedded motifs.

    Insertion densities encode the intended signal hierarchy:
      * class motif — dense (family-independent, transferable capability signal),
      * host  motif — medium (independent host-domain axis),
      * family motif — sparse (what the lookup baseline memorizes per clade).
    """
    g = c = gc / 2.0
    a = t = (1.0 - gc) / 2.0
    weights = [a, c, g, t]  # A,C,G,T
    seq = [rng.choices(_NUC, weights=weights)[0] for _ in range(length)]
    _insert_motif(rng, seq, class_motif, max(4, length // 120))
    _insert_motif(rng, seq, host_motif, max(2, length // 300))
    _insert_motif(rng, seq, family_motif, max(1, length // 500))
    return "".join(seq)


def _mutate(rng: random.Random, seq: str, rate: float) -> str:
    """Return a near-copy of seq with point mutations at the given rate."""
    out = list(seq)
    for i in range(len(out)):
        if rng.random() < rate:
            out[i] = rng.choice(_NUC)
    return "".join(out)


def generate(spec: SyntheticSpec | None = None) -> list[dict]:
    """Generate fixture records.

    Returns a list of dicts with keys:
        accession, family, genus, baltimore, host_domain, sequence, is_near_dup
    """
    spec = spec or default_spec()
    rng = random.Random(spec.seed)
    records: list[dict] = []
    acc_i = 0
    for fam in spec.families:
        gc = _GC_BY_BALTIMORE[fam.baltimore]
        class_motif = _MOTIF_BY_BALTIMORE[fam.baltimore]
        host_motif = _MOTIF_BY_HOST[fam.host_domain]
        # member 0 is the family "reference"
        ref_len = rng.randint(spec.min_len, spec.max_len)
        ref = _biased_sequence(rng, ref_len, gc, class_motif, host_motif, fam.motif)
        for m in range(fam.n_members):
            acc_i += 1
            accession = f"SYN{acc_i:05d}"
            is_dup = m > 0 and m <= fam.near_dup_members
            if is_dup:
                # near-duplicate of the reference (high identity → dedup should fold it)
                sequence = _mutate(rng, ref, rate=0.005)
            elif m == 0:
                sequence = ref
            else:
                length = rng.randint(spec.min_len, spec.max_len)
                sequence = _biased_sequence(rng, length, gc, class_motif, host_motif, fam.motif)
            records.append(
                {
                    "accession": accession,
                    "ictv_family": fam.name,
                    "ictv_genus": fam.genus,
                    "baltimore": fam.baltimore,
                    "host_domain": fam.host_domain,
                    "sequence": sequence,
                    "is_near_dup": is_dup,
                }
            )
    return records


def write_fixture(out_dir: str | Path, spec: SyntheticSpec | None = None) -> Path:
    """Write the fixture to disk: one multi-FASTA + a metadata TSV.

    Layout mirrors what `labels.py` expects from real downloads, so the same
    label-derivation code path is exercised by the smoke test.
    """
    spec = spec or default_spec()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = generate(spec)

    fasta_path = out_dir / "synthetic.fasta"
    meta_path = out_dir / "synthetic_metadata.tsv"
    with fasta_path.open("w") as fh:
        for r in records:
            fh.write(f">{r['accession']}\n")
            seq = r["sequence"]
            for i in range(0, len(seq), 70):
                fh.write(seq[i:i + 70] + "\n")
    cols = ["accession", "ictv_family", "ictv_genus", "baltimore", "host_domain", "is_near_dup"]
    with meta_path.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in records:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")

    manifest = {
        "kind": "synthetic_fixture",
        "seed": spec.seed,
        "n_sequences": len(records),
        "n_families": len(spec.families),
        "baltimore_classes": sorted({r["baltimore"] for r in records}),
        "host_domains": sorted({r["host_domain"] for r in records}),
        "fasta": fasta_path.name,
        "metadata": meta_path.name,
    }
    (out_dir / "FIXTURE.json").write_text(json.dumps(manifest, indent=2))
    return out_dir


# Sanity: keep the canonical label spaces wired in so a typo here is caught.
assert set(_GC_BY_BALTIMORE) == set(BALTIMORE_CLASSES)
assert set(_MOTIF_BY_BALTIMORE) == set(BALTIMORE_CLASSES)
assert set(HOST_DOMAINS) >= {"Bacteria", "Archaea", "Eukaryota"}
