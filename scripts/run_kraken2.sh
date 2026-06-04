#!/usr/bin/env bash
# Kraken2 taxonomic-lookup baseline (PLAN.md Phase 3).
#
# Classify each TEST genome to its nearest known taxon, then map taxon → capability
# (Baltimore / host domain) via the manifest. This is the canonical "copy the
# closest known relative" baseline that should collapse on novel clades — the gap
# vs the learned model is the experiment.
#
# Usage:
#   scripts/run_kraken2.sh KRAKEN_DB TEST.fasta OUT_DIR
#
# Requires: kraken2 + a viral DB (kraken2-build --standard, or a custom viral DB).
set -euo pipefail

KRAKEN_DB="${1:?kraken2 db dir required}"
TEST_FASTA="${2:?test fasta required}"
OUT_DIR="${3:?output dir required}"

if ! command -v kraken2 >/dev/null 2>&1; then
  echo "ERROR: kraken2 not found. Install it (conda install -c bioconda kraken2)." >&2
  echo "       The pure-Python lookup baseline (capseq baseline) runs without it." >&2
  exit 127
fi

mkdir -p "$OUT_DIR"
kraken2 --db "$KRAKEN_DB" --output "$OUT_DIR/kraken_out.tsv" \
  --report "$OUT_DIR/kraken_report.txt" "$TEST_FASTA"
echo "Wrote $OUT_DIR/kraken_out.tsv (col 3 = assigned taxid)."
echo "Next: map taxid → ICTV family → Baltimore/host via manifest.parquet."
