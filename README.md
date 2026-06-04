# capseq — viral capability prediction from genome sequence

> **Thesis.** Forward genome→taxonomy is solved (Kraken2, BERTax). The one defensible,
> useful niche is **generalization to the unseen**: can a *learned* model predict a
> virus's **capabilities** — Baltimore replication class and host domain — directly
> from raw sequence, on viral clades **entirely absent from training**, where
> k-mer/alignment lookup tools structurally fail?

This repo is a reproducible, gated proof-of-concept that answers that question Yes
or No **with numbers**. A clean negative result is a successful POC. See
[`VIRII_PLAN.md`](VIRII_PLAN.md) for the full plan and
[`docs/EXAMPLE_VERDICT.md`](docs/EXAMPLE_VERDICT.md) for a sample output.

## The decisive question (Definition of Done)

> On a test set of viral families **entirely absent from training**, does the learned
> model beat the strongest *lookup* baseline at predicting Baltimore class and host
> domain — by a margin large enough to matter?

The POC is **done** when `reports/VERDICT.md` answers this with a side-by-side
(baselines | probe | fine-tune) × (seen-clade | novel-clade) table.

## Prediction targets

| ID | Target | Classes | Source of truth |
|----|--------|---------|-----------------|
| **T1** | Baltimore class | 7 (dsDNA, ssDNA, dsRNA, ssRNA(+), ssRNA(−), ssRNA-RT, dsDNA-RT) | ICTV VMR genome-composition |
| **T2** | Host domain | 3 (Bacteria / Archaea / Eukaryota) | Virus-Host DB |
| T3 | Lifestyle | 2 (temperate/virulent) | *Stretch only — noisy, phage-subset* |

## Quickstart

```bash
# 1. Install (CPU-only; no GPU, no bioinformatics tools required)
uv venv && uv pip install -e ".[dev]"     # or: pip install -e ".[dev]"

# 2. Prove the whole pipeline runs end-to-end on a synthetic fixture (~10s)
capseq run-all            # synth → label → split → baseline → probe → finetune → report
#   → writes reports/VERDICT.md  (see docs/EXAMPLE_VERDICT.md for what it looks like)

# 3. See every phase command
capseq --help
```

`capseq run-all` uses **only offline backends** (a deterministic fallback featurizer
and a small-data k-mer-MLP learner), so it needs nothing beyond the core deps and
verifies that all six phases compose and produce a well-formed verdict.

## Running on real data

```bash
capseq download --vmr-url <current ICTV VMR .xlsx URL>   # ICTV VMR + Virus-Host DB + RefSeq viral
capseq label --source real                               # → data/processed/manifest.parquet
capseq split                                             # clade-aware dedup + splits + leakage audit
capseq baseline                                          # k-mer logreg/RF + nearest-relative lookup
capseq probe --no-force-fallback                         # frozen DNABERT-2 embeddings + Phase-4 gate
# ↑ Phase 4 is a DECISION GATE: if the probe doesn't beat the k-mer baseline on the
#   novel-clade test, STOP and reconsider the backbone before spending on fine-tuning.
capseq finetune                                          # learned model (char-CNN, or DNABERT-2 with .[ml])
capseq report                                            # → reports/VERDICT.md
```

Real data is **gitignored**; only `data/MANIFEST.json` (content hashes + download
dates) is committed for reproducibility.

## How the experiment avoids fooling itself

- **Family-level holdout.** Entire ICTV families are reserved as the `novel_test`
  set — no same-family sequence appears in training. This is the generalization test.
- **Dedup + leakage audit.** Sequences are MinHash-clustered (Jaccard → Mash-ANI) and
  near-duplicates dropped; an audit asserts **zero** clusters span train and any test
  set, and that novel families are disjoint from training. See `reports/leakage_audit.json`.
- **Seen vs novel, always separate.** A single blended number hides the only thing
  that matters; every metric is reported per split.
- **Macro-F1 over present classes.** Imbalance-robust, and not artificially capped when
  a novel clade contains only a few Baltimore types.
- **The lookup baseline is the bar.** "Copy the nearest known relative" (MinHash NN,
  or MMseqs2/Kraken2 via `scripts/`) should win on seen-clade and *collapse* on
  novel-clade. That gap is the experiment.

## Repository layout

```
config/default.yaml          single source of config truth (pydantic-validated)
src/capseq/
  config.py                  config schema + validation
  pipeline.py                phase logic as plain functions (CLI + tests share it)
  cli.py                     typer entrypoints (one per phase)
  data/   download labels dedup splits synthetic
  features/  kmer  embed
  models/  baseline lookup probe finetune common
  eval/    metrics report
scripts/   run_kraken2.sh  run_mmseqs2.sh     real-tool lookup baselines
tests/                       pytest — encodes each phase's exit gate
docs/EXAMPLE_VERDICT.md      captured sample verdict
```

## Phases & exit gates

| Phase | What | Exit gate |
|------|------|-----------|
| 0 | Scaffold, config, CLI, synthetic fixture | `capseq --help` lists all commands; bad config rejected; CI green |
| 1 | Download + label derivation | `manifest.parquet` with both labels; class-count table |
| 2 | Dedup + clade-aware splits | four split files; **zero** leakage; coverage table |
| 3 | Baselines (k-mer + lookup) | `baselines.json` macro-F1 + balanced-acc on both test sets |
| 4 | Embedding probe — **decision gate** | probe must beat k-mer baseline on novel-clade, else STOP |
| 5 | Fine-tune | learned-model metrics alongside probe + baselines |
| 6 | Report & verdict | `VERDICT.md` answers the decisive question with numbers + plots |

## Backbones

The probe/fine-tune backbone is configurable (`config/default.yaml → backbone`).
Default is DNABERT-2 (`pip install -e ".[ml]"`). **Without** the `[ml]` extra,
`embed.py` uses a deterministic fallback featurizer and `finetune.py` trains a
char-CNN, so the whole pipeline still runs on CPU with no model downloads.

## Development

```bash
pytest -q          # all phase-gate tests (CI runs this)
```

Reproducibility guardrails: fixed seed, pinned deps, hashed data version, splits
written to disk once and never recomputed on the fly.
