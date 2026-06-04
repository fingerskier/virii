# PLAN.md — `capseq`: Viral Capability Prediction from Genome Sequence (POC)

> **Codename:** `capseq` (capability-from-sequence). Repo name and codename are placeholders — change freely.

## Thesis

Train a sequence model that predicts a virus's **capabilities** (not its taxonomic name) directly from raw genome sequence, and prove — or disprove — that a *learned* model generalizes to viral clades it has never seen, where k-mer/alignment lookup tools structurally fail. Forward genome→taxonomy is already solved (Kraken2) and already done with transformers (BERTax, ViBE), so this project deliberately targets the one defensible niche: **generalization to the unseen**, on **clean, exhaustive capability labels** (Baltimore class, host domain), where viruses happen to be the easiest domain in biology.

## The decisive question (Definition of Done)

> On a test set of viral families **entirely absent from training**, does the learned model beat the strongest lookup baseline at predicting Baltimore class and host domain — by a margin large enough to matter?

The POC is **done** when `reports/VERDICT.md` answers this Yes/No with numbers, regardless of which way it lands. A clean negative result is a successful POC.

## Goals / Non-goals

**Goals**
- A reproducible pipeline: data → clade-aware splits → baselines → learned model → verdict.
- Honest evaluation that isolates *generalization* from *memorization*.
- Cheap first signal before any expensive training.

**Non-goals (explicitly out of scope for the POC)**
- Beating Kraken2 on *known* taxa (it will win; that's not the point).
- The generative `taxon→genome` direction (that's Evo 2 territory — see Stretch).
- Bacterial/eukaryotic extension (Stretch).
- Lifestyle prediction as a primary target (noisy, phage-only — Stretch).

## Prediction targets

| ID | Target | Classes | Source of truth | Why |
|----|--------|---------|-----------------|-----|
| **T1** | Baltimore class | 7 (dsDNA, ssDNA, dsRNA, +ssRNA, −ssRNA, ssRNA-RT, dsDNA-RT) | ICTV VMR genome-composition field | Primary. Clean, exhaustive, strongly sequence-determined, genuinely "capability" (determines replication strategy). |
| **T2** | Host domain | 3 (Bacteria / Archaea / Eukaryota) | Virus-Host DB | Phage-vs-eukaryotic-virus is meaningful and learnable. |
| **T3** | Lifestyle (temperate/virulent) | 2 | BACPHLIP / integrase presence | **Stretch only.** Phage-subset, noisy labels. |

## Data sources

| Resource | Use | URL |
|----------|-----|-----|
| ICTV VMR (Virus Metadata Resource) | Taxonomy + Baltimore class derivation | https://ictv.global/vmr |
| NCBI Virus / RefSeq Viral | Genome FASTA + metadata | https://www.ncbi.nlm.nih.gov/labs/virus/ |
| Virus-Host DB | Virus→host mapping (T2 labels) | https://www.genome.jp/virushostdb/ |
| IMG/VR (JGI) | Metagenomic UViGs for hardest novel-clade stress test (optional, account) | https://img.jgi.doe.gov/vr |
| BV-BRC | Integrated alternative source | https://www.bv-brc.org |

> **Note:** data lives under `data/` and is **gitignored**. Record a content hash + download date in `data/MANIFEST.json` for reproducibility.

## Repository layout

```
capseq/
├── README.md
├── PLAN.md
├── pyproject.toml              # pinned deps
├── config/
│   └── default.yaml            # single source of config truth
├── data/                       # gitignored
│   ├── raw/  └── processed/
├── src/capseq/
│   ├── config.py               # pydantic config loader + validation
│   ├── data/
│   │   ├── download.py         # fetch ICTV VMR, RefSeq viral, Virus-Host DB
│   │   ├── labels.py           # derive T1/T2/(T3); emit manifest.parquet
│   │   ├── dedup.py            # MinHash/ANI clustering + leakage audit
│   │   └── splits.py           # clade-aware train/val/seen_test/novel_test
│   ├── features/
│   │   ├── kmer.py             # k-mer frequency vectors (baseline)
│   │   └── embed.py            # frozen DNA-LM embeddings (probe)
│   ├── models/
│   │   ├── baseline.py         # logreg / random forest on k-mers
│   │   ├── probe.py            # linear/MLP head on frozen embeddings
│   │   └── finetune.py         # multitask fine-tune of backbone
│   ├── eval/
│   │   ├── metrics.py          # macro-F1, balanced acc, ECE, confusion
│   │   └── report.py           # seen-vs-novel breakdown, plots, VERDICT.md
│   └── cli.py                  # typer entrypoints: download|label|split|baseline|probe|finetune|report
├── scripts/
│   ├── run_kraken2.sh  └── run_mmseqs2.sh
├── tests/                      # pytest; gates each phase
└── reports/                    # generated artifacts incl. VERDICT.md
```

## Environment & dependencies

- Python 3.11, managed with `uv` or `pip`.
- Core: `torch`, `transformers`, `datasets`, `scikit-learn`, `biopython`, `pandas`, `pyarrow`, `numpy`, `typer`, `pydantic`, `pyyaml`, `matplotlib`.
- Dedup/baselines (via conda or system): `mmseqs2`, `kraken2`; `sourmash` (MinHash) or `cd-hit`.
- Optional labels: `bacphlip`.
- Backbones (start small, scale only if justified):
  - **Primary:** DNABERT-2 (117M, BPE) — tractable, short-seq friendly.
  - Alt: Nucleotide Transformer (50M–500M multispecies); HyenaDNA (small, longer context).
  - **Stretch:** Evo 2 (7B) frozen embeddings.

## Config (config/default.yaml — illustrative)

```yaml
seed: 1337
targets: [baltimore, host_domain]      # add 'lifestyle' only in Stretch
split:
  holdout_level: family                # hold out entire ICTV families
  novel_test_frac: 0.20                # fraction of families reserved as novel
  seen_test_frac: 0.10                 # random seqs from training families
  dedup_identity: 0.95                 # drop near-dups above this ANI
backbone:
  name: dnabert2
  max_tokens: 512
  pooling: mean
  freeze: true                         # Phase 4 probe; false for Phase 5
train:
  batch_size: 32
  lr: 3e-4                             # probe head; 2e-5 for fine-tune
  rc_augment: true                     # reverse-complement augmentation
  early_stop_metric: novel_val_macro_f1
```

---

## Phases

Each phase has a hard **exit gate**. Do not advance until it passes. Commit at each gate.

### Phase 0 — Scaffold & frozen decisions
- **Goal:** Repo, env, config schema, and the label + eval specs written down *before* touching data.
- **Tasks:** project skeleton; `config.py` with pydantic validation; stub `cli.py`; CI running `pytest`; a synthetic 50-sequence fixture for smoke tests.
- **Exit gate:** `capseq --help` lists all subcommands; `config.py` rejects an invalid config; smoke test green in CI.

### Phase 1 — Data acquisition & label derivation
- **Goal:** A single `data/processed/manifest.parquet` joining sequence → labels.
- **Tasks:** `download.py` (ICTV VMR, RefSeq viral, Virus-Host DB; cache + hash to `MANIFEST.json`); `labels.py` derives T1 from VMR genome-composition, T2 from Virus-Host DB, attaches `ictv_family`/`ictv_genus`; log per-class counts.
- **Exit gate:** manifest has columns `[accession, fasta_path, baltimore, host_domain, ictv_family, ictv_genus]`; ≥ ~5k genomes with both labels; class-count table printed and saved.

### Phase 2 — Dedup & clade-aware splits  *(the crux)*
- **Goal:** Splits that make "generalization" measurable and prevent self-deception.
- **Tasks:**
  - `dedup.py`: cluster all sequences (sourmash MinHash or MMseqs2); drop near-duplicates above `dedup_identity`.
  - `splits.py`: reserve **entire families** as the **novel-clade test** (no same-family sequence in train); carve a **seen-clade test** of random sequences from training families; rest → train/val.
  - **Leakage audit:** assert no sequence cluster spans train and either test set above the identity threshold; emit `reports/leakage_audit.json`.
  - Coverage table: which Baltimore classes / host domains appear in each split (some classes may be absent from novel-clade — report it, don't hide it).
- **Exit gate:** four split files exist; leakage audit shows **zero** cross-split high-identity clusters; coverage table saved.

### Phase 3 — Baselines  *(set the bar)*
- **Goal:** The numbers the learned model must beat — especially the *lookup* baseline.
- **Tasks:**
  - `kmer.py` + `baseline.py`: k-mer frequency → logistic regression / random forest (VirFinder-style, CPU-cheap).
  - `run_kraken2.sh` / `run_mmseqs2.sh`: predict nearest known taxon, then map taxon→capability via the label table. **This is the "copy the closest known relative" baseline — the one that should collapse on novel clades.**
  - Optionally run BERTax as an existing-transformer comparison.
- **Exit gate:** `reports/baselines.json` with macro-F1 + balanced accuracy for every target on **both** test sets.

### Phase 4 — Embedding probe  *(cheap signal check — DECISION GATE)*
- **Goal:** Is there learnable signal *before* spending on fine-tuning?
- **Tasks:** `embed.py` (frozen backbone → mean-pooled embedding, cached); `probe.py` (linear/MLP head per target).
- **Exit gate / DECISION:** if the frozen-embedding probe **does not beat the k-mer baseline on the novel-clade test**, **STOP** and reconsider backbone/representation before fine-tuning. Do not auto-proceed.

### Phase 5 — Fine-tune  *(conditional on Phase 4 signal)*
- **Goal:** Best learned model.
- **Tasks:** `finetune.py` — unfreeze backbone, multitask heads (T1+T2), reverse-complement augmentation, class-weighted loss, early-stop on `novel_val_macro_f1`.
- **Exit gate:** fine-tune metrics recorded alongside probe + baselines on both test sets.

### Phase 6 — Report & verdict
- **Goal:** The deliverable.
- **Tasks:** `report.py` builds `reports/VERDICT.md`: side-by-side table (baselines | probe | fine-tune) × (seen-clade | novel-clade), per-class F1, confusion matrices, calibration (ECE), and the explicit Yes/No answer to the decisive question.
- **Exit gate:** `VERDICT.md` exists and answers the decisive question with numbers + plots.

---

## Baselines to honestly beat

1. **k-mer + logistic regression / random forest** — the trivial floor.
2. **MMseqs2 / Kraken2 lookup → capability map** — "copy the nearest known relative." Expected to dominate on seen-clade and collapse on novel-clade. This gap *is* the experiment.
3. **BERTax** — existing transformer, sanity comparison.

## Evaluation spec

- **Primary metric:** macro-F1 (imbalance-robust). Also: balanced accuracy, per-class F1.
- **The headline number:** novel-clade macro-F1, learned model vs lookup baseline.
- Always report **seen-clade and novel-clade separately**. A single blended number hides the only thing that matters.
- Secondary: ECE (calibration), confusion matrices, per-Baltimore-class breakdown.

## Guardrails & failure modes

- **Phylogeny shortcut** (the recurring trap): mitigated by family-level holdout + leakage audit. If novel-clade ≈ seen-clade with no train-family overlap, that's real generalization; if novel-clade collapses to baseline, the model was memorizing.
- **Class imbalance:** dsDNA/+ssRNA dominate; SARS-CoV-2/flu/common phages swamp the tail. Use macro-F1, class weights, and dedup to blunt over-represented strains.
- **Label noise:** T1/T2 from authoritative sources (ICTV, Virus-Host DB); keep T3 out of the primary loop.
- **Sequence length / tokenization:** most viral genomes fit a modest context; for the few large ones, chunk with a sliding window and aggregate. Decide genome-level vs gene-level pooling in Phase 0 and keep it fixed.
- **Compute:** start DNABERT-2/NT-small; Evo 2 only if the probe shows strong signal and budget allows.
- **Reproducibility:** fixed seed, pinned deps, hashed data version, splits saved to disk (never re-split on the fly).

## Stretch goals (post-POC)

- **Novel-clade stress test** with IMG/VR metagenomic "viral dark matter" — the hardest, most valuable generalization test.
- **Generative direction** (`capability/taxon → sequence`): conditional generation — Evo 2 territory; large lift.
- **Bacterial extension** using the dense label layer (GO / KEGG KO / EC) instead of viral capability.
- **Active learning** loop: surface low-confidence novel-clade predictions for curation.

## Claude Code execution notes

- Treat each phase as a discrete, gated unit of work; commit at every exit gate. `tests/` should encode the exit gates as assertions where feasible.
- **Phase 4 is a hard human/decision checkpoint** — the agent must surface the probe-vs-baseline novel-clade comparison and pause, not auto-spend on fine-tuning.
- Suggested decomposition mirrors the phase list as a TODO; consider a worktree/session per phase.
- Reasonable split of labor: heavier planning model for Phase 0 (interfaces) and Phase 2 (split design — the part most easily gotten wrong); execution model for Phases 1, 3, 4, 5; either for Phase 6.
- First instruction to give Claude Code: *"Read PLAN.md. Execute Phase 0 only. Stop at the exit gate and report."*
