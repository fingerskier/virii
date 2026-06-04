"""Phase logic as plain functions (no typer), shared by the CLI and tests.

Keeping the orchestration here (rather than inside the typer command callbacks)
means ``run-all`` and the tests call real functions with real defaults — not typer
``OptionInfo`` sentinels — and every phase is unit-testable without a CLI runner.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from capseq.config import Config


def do_synth(cfg: Config, out: Path | None = None, seed: int | None = None) -> Path:
    from capseq.data.synthetic import default_spec, write_fixture

    out = Path(out) if out is not None else Path(cfg.paths.raw_dir) / "synthetic"
    return write_fixture(out, default_spec(seed if seed is not None else cfg.seed))


def do_label(
    cfg: Config, source: str = "synthetic", fixture_dir: Path | None = None
) -> tuple[Path, dict]:
    from capseq.data import labels as lab

    if source == "synthetic":
        fixture_dir = Path(fixture_dir) if fixture_dir else Path(cfg.paths.raw_dir) / "synthetic"
        if not (fixture_dir / "synthetic_metadata.tsv").exists():
            do_synth(cfg, out=fixture_dir)
        df = lab.from_synthetic(fixture_dir)
    elif source == "real":
        df = lab.from_real(cfg.paths.raw_dir)
    else:
        raise ValueError("source must be 'synthetic' or 'real'")
    return lab.derive_labels(df, cfg.paths.processed_dir, cfg.targets)


def do_split(cfg: Config):
    from capseq.data.splits import make_splits, write_splits

    manifest_path = Path(cfg.paths.processed_dir) / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing {manifest_path}; run label first")
    manifest = pd.read_parquet(manifest_path)
    result = make_splits(
        manifest, seed=cfg.seed, holdout_level=cfg.split.holdout_level,
        novel_test_frac=cfg.split.novel_test_frac, seen_test_frac=cfg.split.seen_test_frac,
        val_frac=cfg.split.val_frac, dedup_identity=cfg.split.dedup_identity,
        min_family_size=cfg.split.min_family_size, minhash_num=cfg.features.minhash_num,
        targets=cfg.targets,
    )
    paths = write_splits(result, cfg.paths.processed_dir, cfg.paths.reports_dir)
    return result, paths


def _runs_dir(cfg: Config) -> Path:
    p = Path(cfg.paths.reports_dir) / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def do_baseline(cfg: Config, model: str = "logreg"):
    from capseq.data.splits import load_splits
    from capseq.models.baseline import run_baseline
    from capseq.models.lookup import run_lookup

    splits = load_splits(cfg.paths.processed_dir)
    if "train" not in splits:
        raise FileNotFoundError("missing splits; run split first")
    base = run_baseline(
        splits, cfg.targets, cfg.classes_for, k=cfg.features.kmer_k,
        canonical=cfg.features.canonical, model=model, seed=cfg.seed,
        ece_bins=cfg.eval.ece_bins,
    )
    look = run_lookup(
        splits, cfg.targets, cfg.classes_for, num=cfg.features.minhash_num,
        canonical=cfg.features.canonical, ece_bins=cfg.eval.ece_bins,
    )
    rd = _runs_dir(cfg)
    base.save(rd / "kmer_baseline.json")
    look.save(rd / "lookup.json")
    return base, look


def do_probe(cfg: Config, head: str = "logreg", force_fallback: bool = False):
    import json

    from capseq.data.splits import load_splits
    from capseq.models.common import ModelRun
    from capseq.models.probe import phase4_decision, run_probe

    splits = load_splits(cfg.paths.processed_dir)
    if "train" not in splits:
        raise FileNotFoundError("missing splits; run split first")
    pr = run_probe(
        splits, cfg.targets, cfg.classes_for, backbone=cfg.backbone.name,
        hf_id=cfg.backbone.hf_id, pooling=cfg.backbone.pooling,
        max_tokens=cfg.backbone.max_tokens, head=head, cache_dir=str(cfg.paths.cache_dir),
        seed=cfg.seed, ece_bins=cfg.eval.ece_bins, force_fallback=force_fallback,
    )
    rd = _runs_dir(cfg)
    pr.save(rd / "probe.json")

    decision = None
    base_path = rd / "kmer_baseline.json"
    if base_path.exists():
        base = ModelRun.from_json(base_path)
        decision = phase4_decision(pr, base, cfg.targets)
        (Path(cfg.paths.reports_dir) / "phase4_decision.json").write_text(
            json.dumps(decision, indent=2)
        )
    return pr, decision


def do_finetune(cfg: Config, force_no_torch: bool = False):
    from capseq.data.splits import load_splits
    from capseq.models.finetune import run_finetune

    splits = load_splits(cfg.paths.processed_dir)
    if "train" not in splits:
        raise FileNotFoundError("missing splits; run split first")
    ft = run_finetune(
        splits, cfg.targets, cfg.classes_for, k=cfg.features.kmer_k,
        canonical=cfg.features.canonical, seed=cfg.seed, ece_bins=cfg.eval.ece_bins,
        rc_augment=cfg.train.rc_augment, class_weighted=cfg.train.class_weighted,
        epochs=cfg.train.epochs, lr=cfg.train.finetune_lr,
        weight_decay=cfg.train.weight_decay, batch_size=cfg.train.batch_size,
        patience=cfg.train.early_stop_patience, force_no_torch=force_no_torch,
    )
    ft.save(_runs_dir(cfg) / "finetune.json")
    return ft


def do_report(cfg: Config) -> Path:
    import json

    from capseq.eval.report import build_verdict
    from capseq.models.common import ModelRun

    rd = _runs_dir(cfg)
    runs: dict[str, ModelRun] = {}
    for fname in ("kmer_baseline.json", "lookup.json", "probe.json", "finetune.json"):
        p = rd / fname
        if p.exists():
            run = ModelRun.from_json(p)
            runs[run.name] = run
    if not runs:
        raise FileNotFoundError("no runs found; run baseline/probe/finetune first")

    learned_name = None
    for fname in ("finetune.json", "probe.json"):
        p = rd / fname
        if p.exists():
            learned_name = ModelRun.from_json(p).name
            break

    phase4 = None
    p4 = Path(cfg.paths.reports_dir) / "phase4_decision.json"
    if p4.exists():
        phase4 = json.loads(p4.read_text())

    # Surface whether this verdict came from real data or the synthetic smoke fixture.
    data_source = "unknown"
    manifest_path = Path(cfg.paths.processed_dir) / "manifest.parquet"
    if manifest_path.exists():
        src = pd.read_parquet(manifest_path, columns=["source"])["source"]
        data_source = src.iloc[0] if len(src) else "unknown"

    return build_verdict(
        runs, cfg.targets, cfg.paths.reports_dir, learned_name=learned_name,
        lookup_name="lookup_nearest", phase4_decision=phase4, data_source=data_source,
        context={"backbone": cfg.backbone.name, "seed": cfg.seed,
                 "targets": ",".join(cfg.targets), "data_source": data_source},
    )


def run_all(cfg: Config, force_fallback: bool = True, force_no_torch: bool = True) -> Path:
    """Full synthetic pipeline: synth→label→split→baseline→probe→finetune→report.

    Defaults to the offline backends (fallback embeddings, no-torch k-mer-MLP
    learner) so the smoke test is stable and dependency-light. A from-scratch
    char-CNN underfits 50 toy sequences; it's the right tool only on real data, so
    pass ``force_no_torch=False`` (with torch installed) to exercise it here.
    """
    do_synth(cfg)
    do_label(cfg, source="synthetic")
    do_split(cfg)
    do_baseline(cfg)
    do_probe(cfg, force_fallback=force_fallback)
    do_finetune(cfg, force_no_torch=force_no_torch)
    return do_report(cfg)
