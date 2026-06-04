"""Label derivation → data/processed/manifest.parquet (PLAN.md Phase 1).

Builds the single table that joins sequence → labels:

    [accession, fasta_path, baltimore, host_domain, ictv_family, ictv_genus,
     sequence, seq_len, source]

T1 (baltimore) is derived from the ICTV VMR "Genome composition" field; T2
(host_domain) from Virus-Host DB. Two source paths are supported and share the
same downstream contract:

  * ``from_synthetic`` — reads the toy fixture (no network), used by smoke tests.
  * ``from_real`` — parses real downloaded ICTV VMR + Virus-Host DB + FASTA.

Per-class counts are logged and saved (the Phase 1 exit gate).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from capseq import BALTIMORE_CLASSES, HOST_DOMAINS

MANIFEST_COLUMNS = [
    "accession",
    "fasta_path",
    "baltimore",
    "host_domain",
    "ictv_family",
    "ictv_genus",
    "sequence",
    "seq_len",
    "source",
]


# --- T1: ICTV "Genome composition" string → Baltimore class -----------------------
#
# ICTV VMR free-text composition values are messy ("ssRNA(+)", "ssRNA(+/-)",
# "dsDNA-RT", "ssDNA(+/-)" ...). Normalize to the 7 frozen classes. Order of the
# checks matters: RT and double/single-strand qualifiers are disambiguated first.

def baltimore_from_composition(comp: str | None) -> str | None:
    if comp is None:
        return None
    s = str(comp).strip().lower().replace(" ", "")
    if not s or s in {"nan", "none", "unknown"}:
        return None
    s = s.replace("‑", "-")  # non-ASCII hyphen seen in some VMR rows

    is_rna = "rna" in s
    is_dna = "dna" in s
    is_rt = "rt" in s or "reversetranscri" in s or "retro" in s
    is_ds = s.startswith("ds") or "double" in s
    is_ss = s.startswith("ss") or "single" in s

    if is_dna and is_rt:
        return "dsDNA-RT"
    if is_rna and is_rt:
        return "ssRNA-RT"
    if is_dna:
        if is_ds:
            return "dsDNA"
        if is_ss:
            return "ssDNA"
        return "dsDNA"  # bare "DNA" → assume ds (ICTV default for unspecified)
    if is_rna:
        if is_ds:
            return "dsRNA"
        # strand polarity for ssRNA
        neg = "(-)" in s or "(-/+)" in s or "negative" in s
        pos = "(+)" in s or "(+/-)" in s or "positive" in s or "messenger" in s
        if neg and not pos:
            return "ssRNA(-)"
        if pos and not neg:
            return "ssRNA(+)"
        if is_ss:
            # ambiguous polarity → default to (+) which dominates ICTV ssRNA
            return "ssRNA(+)"
        return "dsRNA"
    return None


# --- T2: Virus-Host DB lineage → host domain --------------------------------------

def host_domain_from_lineage(lineage: str | None) -> str | None:
    if lineage is None:
        return None
    s = str(lineage).strip()
    if not s or s.lower() in {"nan", "none"}:
        return None
    low = s.lower()
    if "archaea" in low:
        return "Archaea"
    if "bacteria" in low:
        return "Bacteria"
    if "eukaryota" in low or "eukarya" in low:
        return "Eukaryota"
    # Single-token host names: map common ones.
    if low.split(";")[0] in {"homo sapiens", "mammalia", "viridiplantae", "fungi", "metazoa"}:
        return "Eukaryota"
    return None


def class_count_table(df: pd.DataFrame, targets: list[str]) -> dict:
    """Per-class counts for each target (printed + saved at the Phase 1 gate)."""
    out: dict[str, dict[str, int]] = {}
    for t in targets:
        if t in df.columns:
            counts = df[t].value_counts(dropna=False).to_dict()
            out[t] = {str(k): int(v) for k, v in counts.items()}
    out["n_total"] = int(len(df))
    out["n_families"] = int(df["ictv_family"].nunique())
    return out


# --- Synthetic source -------------------------------------------------------------

def from_synthetic(fixture_dir: str | Path) -> pd.DataFrame:
    """Build a manifest DataFrame from the synthetic fixture directory."""
    from Bio import SeqIO

    fixture_dir = Path(fixture_dir)
    meta = pd.read_csv(fixture_dir / "synthetic_metadata.tsv", sep="\t")
    fasta_path = fixture_dir / "synthetic.fasta"
    seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(str(fasta_path), "fasta")}

    rows = []
    for _, m in meta.iterrows():
        acc = m["accession"]
        seq = seqs.get(acc, "")
        rows.append(
            {
                "accession": acc,
                "fasta_path": str(fasta_path),
                "baltimore": m["baltimore"],
                "host_domain": m["host_domain"],
                "ictv_family": m["ictv_family"],
                "ictv_genus": m["ictv_genus"],
                "sequence": seq,
                "seq_len": len(seq),
                "source": "synthetic",
            }
        )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# --- Real source ------------------------------------------------------------------

def _read_vmr(vmr_path: Path) -> pd.DataFrame:
    """Read the ICTV VMR spreadsheet into a tidy frame keyed by accession.

    The VMR ships as .xlsx with a 'Virus GENBANK accession' column and a
    'Genome composition' column. Column names drift between releases, so match
    them case/space-insensitively.
    """
    raw = pd.read_excel(vmr_path)
    cols = {re.sub(r"[^a-z]", "", c.lower()): c for c in raw.columns}

    def pick(*cands: str) -> str | None:
        for c in cands:
            key = re.sub(r"[^a-z]", "", c.lower())
            if key in cols:
                return cols[key]
        return None

    acc_col = pick("Virus GENBANK accession", "GENBANK accession", "accession")
    comp_col = pick("Genome composition", "Genomecomposition", "composition")
    fam_col = pick("Family")
    gen_col = pick("Genus")
    if acc_col is None or comp_col is None:
        raise ValueError(
            f"VMR missing accession/composition columns; saw {list(raw.columns)[:12]}..."
        )

    out = pd.DataFrame()
    # An accession cell may list several; explode on ';' and ','.
    raw = raw.copy()
    raw["_acc_list"] = raw[acc_col].astype(str).str.split(r"[;,]")
    raw = raw.explode("_acc_list")
    out["accession"] = (
        raw["_acc_list"].astype(str).str.strip().str.split(":").str[-1].str.strip()
    )
    out["baltimore"] = raw[comp_col].map(baltimore_from_composition)
    out["ictv_family"] = raw[fam_col] if fam_col else None
    out["ictv_genus"] = raw[gen_col] if gen_col else None
    out = out[out["accession"].astype(bool) & (out["accession"] != "nan")]
    return out.drop_duplicates("accession")


def _read_virushostdb(vhdb_path: Path) -> pd.DataFrame:
    """Read Virus-Host DB TSV → accession → host_domain."""
    vh = pd.read_csv(vhdb_path, sep="\t", dtype=str)
    cols = {c.lower().strip(): c for c in vh.columns}
    acc_col = cols.get("refseq id") or cols.get("virus refseq id") or cols.get("refseq")
    host_col = cols.get("host lineage") or cols.get("host lineage names") or cols.get("host")
    if acc_col is None or host_col is None:
        raise ValueError(f"Virus-Host DB missing expected columns; saw {list(vh.columns)[:12]}")
    rows = []
    for _, r in vh.iterrows():
        accs = str(r[acc_col]).split(",")
        dom = host_domain_from_lineage(r[host_col])
        for a in accs:
            a = a.strip()
            if a and a.lower() != "nan":
                rows.append({"accession": a, "host_domain": dom})
    return pd.DataFrame(rows).dropna(subset=["host_domain"]).drop_duplicates("accession")


def from_real(raw_dir: str | Path) -> pd.DataFrame:
    """Build a manifest from real downloads in ``raw_dir``.

    Expects (see data/download.py): ``vmr.xlsx``, ``virushostdb.tsv`` and one or
    more FASTA files under ``raw_dir/fasta/``. Only accessions with *both* labels
    and a sequence are retained (the Phase 1 contract requires both labels).
    """
    from Bio import SeqIO

    raw_dir = Path(raw_dir)
    vmr = _read_vmr(raw_dir / "vmr.xlsx")
    vhdb = _read_virushostdb(raw_dir / "virushostdb.tsv")
    merged = vmr.merge(vhdb, on="accession", how="inner")

    fasta_dir = raw_dir / "fasta"
    seqs: dict[str, tuple[str, str]] = {}
    for fa in sorted(fasta_dir.glob("*.fa*")) if fasta_dir.exists() else []:
        for rec in SeqIO.parse(str(fa), "fasta"):
            acc = rec.id.split(".")[0]
            seqs[acc] = (str(rec.seq), str(fa))
            seqs[rec.id] = (str(rec.seq), str(fa))

    rows = []
    for _, m in merged.iterrows():
        acc = m["accession"]
        seq_entry = seqs.get(acc) or seqs.get(acc.split(".")[0])
        if seq_entry is None:
            continue
        seq, fpath = seq_entry
        if not m["baltimore"] or not m["host_domain"]:
            continue
        rows.append(
            {
                "accession": acc,
                "fasta_path": fpath,
                "baltimore": m["baltimore"],
                "host_domain": m["host_domain"],
                "ictv_family": m.get("ictv_family"),
                "ictv_genus": m.get("ictv_genus"),
                "sequence": seq,
                "seq_len": len(seq),
                "source": "real",
            }
        )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# --- Orchestration ----------------------------------------------------------------

def derive_labels(
    df: pd.DataFrame,
    processed_dir: str | Path,
    targets: list[str],
) -> tuple[Path, dict]:
    """Validate, write manifest.parquet, and write/return the class-count table."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Drop rows missing any requested label.
    label_cols = [t for t in targets if t in df.columns]
    df = df.dropna(subset=label_cols).reset_index(drop=True)

    # Validate label values against frozen class spaces.
    bad_balt = set(df.get("baltimore", pd.Series(dtype=str)).dropna()) - set(BALTIMORE_CLASSES)
    bad_host = set(df.get("host_domain", pd.Series(dtype=str)).dropna()) - set(HOST_DOMAINS)
    if bad_balt:
        raise ValueError(f"unexpected baltimore labels: {bad_balt}")
    if bad_host:
        raise ValueError(f"unexpected host_domain labels: {bad_host}")

    manifest_path = processed_dir / "manifest.parquet"
    df.to_parquet(manifest_path, index=False)

    counts = class_count_table(df, targets)
    (processed_dir / "class_counts.json").write_text(json.dumps(counts, indent=2))
    return manifest_path, counts
