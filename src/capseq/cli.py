"""capseq command-line interface (PLAN.md Phase 0 — typer entrypoints).

Subcommands mirror the phases:

    synth      generate the synthetic smoke-test fixture (no network)
    download   fetch ICTV VMR + Virus-Host DB + RefSeq viral (Phase 1)
    label      derive T1/T2 labels → data/processed/manifest.parquet (Phase 1)
    split      clade-aware dedup + train/val/seen_test/novel_test splits (Phase 2)
    baseline   k-mer logreg/RF + nearest-relative lookup baselines (Phase 3)
    probe      frozen-embedding probe + Phase-4 decision gate (Phase 4)
    finetune   train the learned sequence model (Phase 5)
    report     build reports/VERDICT.md (Phase 6)
    run-all    end-to-end on the synthetic fixture (smoke / demo)

Run `capseq --help` to list everything; each subcommand has its own `--help`.
The heavy lifting lives in capseq.pipeline; these callbacks only parse args + echo.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from capseq import __version__
from capseq import pipeline
from capseq.config import load_config

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="capseq — viral capability prediction from genome sequence (POC).",
)


def _echo_json(obj: dict) -> None:
    typer.echo(json.dumps(obj, indent=2))


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def _echo_run(run, targets) -> None:
    for t in targets:
        s = run.metrics.get(t, {}).get("seen_test", {}).get("macro_f1")
        n = run.metrics.get(t, {}).get("novel_test", {}).get("macro_f1")
        typer.echo(f"  {run.name:>26} · {t:<12} seen_macroF1={_fmt(s)} novel_macroF1={_fmt(n)}")


@app.command()
def version() -> None:
    """Print the capseq version."""
    typer.echo(__version__)


@app.command()
def synth(
    out: Path = typer.Option(Path("data/raw/synthetic"), help="fixture output dir"),
    seed: int = typer.Option(1337, help="generation seed"),
    config: Path = typer.Option(Path("config/default.yaml")),
) -> None:
    """Generate the deterministic synthetic fixture (no network)."""
    cfg = load_config(config)
    path = pipeline.do_synth(cfg, out=out, seed=seed)
    typer.echo(f"Wrote synthetic fixture → {path}")
    _echo_json(json.loads((path / "FIXTURE.json").read_text()))


@app.command()
def download(
    config: Path = typer.Option(Path("config/default.yaml")),
    vmr_url: str = typer.Option(None, help="override ICTV VMR spreadsheet URL"),
    skip_refseq: bool = typer.Option(False, help="skip the large RefSeq FASTA download"),
    force: bool = typer.Option(False, help="re-download even if cached"),
) -> None:
    """Fetch real data sources and record provenance in data/MANIFEST.json (Phase 1)."""
    from capseq.data import download as dl

    cfg = load_config(config)
    kwargs = dict(
        data_dir=cfg.paths.data_dir, raw_dir=cfg.paths.raw_dir,
        skip_refseq=skip_refseq, force=force,
    )
    if vmr_url:
        kwargs["vmr_url"] = vmr_url
    _echo_json(dl.download_all(**kwargs))


@app.command()
def label(
    config: Path = typer.Option(Path("config/default.yaml")),
    source: str = typer.Option("synthetic", help="synthetic | real"),
    fixture_dir: Path = typer.Option(Path("data/raw/synthetic")),
) -> None:
    """Derive labels → data/processed/manifest.parquet (Phase 1)."""
    cfg = load_config(config)
    try:
        manifest_path, counts = pipeline.do_label(cfg, source=source, fixture_dir=fixture_dir)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    typer.echo(f"Wrote manifest → {manifest_path}  ({counts['n_total']} sequences, "
               f"{counts['n_families']} families)")
    _echo_json(counts)


@app.command()
def split(config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Dedup + clade-aware splits + leakage audit + coverage (Phase 2)."""
    cfg = load_config(config)
    try:
        result, paths = pipeline.do_split(cfg)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))
    counts = result.frame["split"].value_counts().to_dict()
    typer.echo("Split sizes: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    typer.echo(f"Leakage audit clean: {result.audit['clean']}  "
               f"(violations={result.audit['n_violations']}, "
               f"dedup_dropped={result.audit['dedup_dropped']})")
    typer.echo(f"Novel families held out: {result.novel_families}")
    _echo_json(paths)
    if not result.audit["clean"]:
        raise typer.Exit(code=1)


@app.command()
def baseline(
    config: Path = typer.Option(Path("config/default.yaml")),
    model: str = typer.Option("logreg", help="logreg | random_forest"),
) -> None:
    """k-mer logreg/RF + nearest-relative lookup baselines (Phase 3)."""
    cfg = load_config(config)
    try:
        base, look = pipeline.do_baseline(cfg, model=model)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))
    _echo_run(base, cfg.targets)
    _echo_run(look, cfg.targets)


@app.command()
def probe(
    config: Path = typer.Option(Path("config/default.yaml")),
    head: str = typer.Option("logreg", help="logreg | mlp"),
    force_fallback: bool = typer.Option(
        False, help="force the deterministic fallback featurizer (no backbone download)"
    ),
) -> None:
    """Frozen-embedding probe + Phase-4 decision gate (Phase 4)."""
    cfg = load_config(config)
    try:
        pr, decision = pipeline.do_probe(cfg, head=head, force_fallback=force_fallback)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))
    _echo_run(pr, cfg.targets)
    if decision is None:
        typer.echo("(run `capseq baseline` first to evaluate the Phase 4 decision gate)")
        return
    typer.echo("=" * 64)
    typer.echo("PHASE 4 DECISION GATE (probe vs k-mer baseline, novel-clade)")
    typer.echo(f"  backend       : {decision['backend']}")
    for r in decision["per_target"]:
        typer.echo(
            f"  {r['target']:<12} probe={_fmt(r['probe_novel_macro_f1'])} "
            f"baseline={_fmt(r['baseline_novel_macro_f1'])} "
            f"-> {'PROBE WINS' if r['probe_beats_baseline'] else 'no gain'}"
        )
    typer.echo(f"  RECOMMENDATION: {decision['recommendation']}")
    typer.echo(f"  {decision['note']}")
    typer.echo("=" * 64)


@app.command()
def finetune(
    config: Path = typer.Option(Path("config/default.yaml")),
    force_no_torch: bool = typer.Option(False, help="force the no-torch k-mer MLP fallback"),
) -> None:
    """Train the learned sequence model (Phase 5)."""
    cfg = load_config(config)
    try:
        ft = pipeline.do_finetune(cfg, force_no_torch=force_no_torch)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))
    typer.echo(f"Trained learned model: {ft.name} (backend={ft.extra.get('backend')})")
    _echo_run(ft, cfg.targets)


@app.command()
def report(config: Path = typer.Option(Path("config/default.yaml"))) -> None:
    """Build reports/VERDICT.md from saved runs (Phase 6)."""
    cfg = load_config(config)
    try:
        verdict = pipeline.do_report(cfg)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))
    typer.echo(f"Wrote {verdict}")
    vjson = Path(cfg.paths.reports_dir) / "verdict.json"
    if vjson.exists():
        _echo_json(json.loads(vjson.read_text()))


@app.command(name="run-all")
def run_all_cmd(
    config: Path = typer.Option(Path("config/default.yaml")),
    force_fallback: bool = typer.Option(True, help="use fallback embeddings (no download)"),
    force_no_torch: bool = typer.Option(
        True, help="use the stable k-mer-MLP learner; --no-force-no-torch for the char-CNN"
    ),
) -> None:
    """End-to-end on the synthetic fixture: synth→label→split→baseline→probe→finetune→report."""
    cfg = load_config(config)
    steps = ["synth", "label", "split", "baseline", "probe", "finetune", "report"]
    for i, name in enumerate(steps, 1):
        typer.echo(f"[{i}/{len(steps)}] {name}")
    verdict = pipeline.run_all(cfg, force_fallback=force_fallback, force_no_torch=force_no_torch)
    typer.echo(f"\nWrote {verdict}")
    vjson = Path(cfg.paths.reports_dir) / "verdict.json"
    if vjson.exists():
        _echo_json(json.loads(vjson.read_text()))


if __name__ == "__main__":
    app()
