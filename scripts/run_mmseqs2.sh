#!/usr/bin/env bash
# MMseqs2 "nearest known relative" lookup baseline (PLAN.md Phase 3).
#
# Production-scale replacement for capseq.models.lookup (pure-Python MinHash):
# search every TEST genome against a database of TRAIN genomes, take the top hit,
# and copy its capability label via the manifest. Expected to dominate on the
# seen-clade test and collapse on the novel-clade test.
#
# Usage:
#   scripts/run_mmseqs2.sh TRAIN.fasta TEST.fasta OUT_DIR
#
# Requires: mmseqs (https://github.com/soedinglab/MMseqs2). Map top hits → labels
# with the manifest in a downstream step (see reports/ tooling).
set -euo pipefail

TRAIN_FASTA="${1:?train fasta required}"
TEST_FASTA="${2:?test fasta required}"
OUT_DIR="${3:?output dir required}"

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "ERROR: mmseqs not found. Install MMseqs2 (conda install -c bioconda mmseqs2)." >&2
  echo "       The pure-Python lookup baseline (capseq baseline) runs without it." >&2
  exit 127
fi

mkdir -p "$OUT_DIR/tmp"
mmseqs createdb "$TRAIN_FASTA" "$OUT_DIR/trainDB"
mmseqs createdb "$TEST_FASTA"  "$OUT_DIR/testDB"
# search test vs train; --max-seqs 1 keeps the single best hit per query
mmseqs search "$OUT_DIR/testDB" "$OUT_DIR/trainDB" "$OUT_DIR/resDB" "$OUT_DIR/tmp" \
  --search-type 3 -s 7.5
mmseqs convertalis "$OUT_DIR/testDB" "$OUT_DIR/trainDB" "$OUT_DIR/resDB" \
  "$OUT_DIR/besthits.tsv" \
  --format-output "query,target,pident,evalue,bits"

# Keep best hit per query (highest bitscore).
sort -k1,1 -k5,5gr "$OUT_DIR/besthits.tsv" | sort -u -k1,1 > "$OUT_DIR/top1.tsv"
echo "Wrote top-1 hits → $OUT_DIR/top1.tsv (map target→label via manifest.parquet)."
