"""End-to-end smoke test (PLAN.md Phase 6): the whole pipeline yields a verdict.

Runs synth→label→split→baseline→probe→finetune→report on the synthetic fixture
with the offline backends (fallback embeddings, no-torch finetune) and asserts the
deliverables exist and are well-formed. This is the CI gate that the phases compose.
"""

import json

from capseq import pipeline


def test_run_all_produces_verdict(cfg):
    verdict_path = pipeline.run_all(cfg, force_fallback=True, force_no_torch=True)
    assert verdict_path.exists()
    text = verdict_path.read_text()
    assert "Decisive question" in text
    assert "macro-F1" in text

    # machine-readable verdict answers Yes/No
    vjson = json.loads((cfg.paths.reports_dir / "verdict.json").read_text())
    assert vjson["answer"] in ("YES", "NO")
    assert len(vjson["per_target"]) == len(cfg.targets)

    # all phase artifacts present
    assert (cfg.paths.processed_dir / "manifest.parquet").exists()
    assert (cfg.paths.reports_dir / "leakage_audit.json").exists()
    assert (cfg.paths.reports_dir / "coverage.json").exists()
    assert (cfg.paths.reports_dir / "baselines.json").exists()
    assert (cfg.paths.reports_dir / "phase4_decision.json").exists()

    # four model runs recorded
    runs_dir = cfg.paths.reports_dir / "runs"
    for fname in ("kmer_baseline.json", "lookup.json", "probe.json", "finetune.json"):
        assert (runs_dir / fname).exists()


def test_leakage_clean_end_to_end(cfg):
    pipeline.do_synth(cfg)
    pipeline.do_label(cfg, source="synthetic")
    result, _ = pipeline.do_split(cfg)
    assert result.audit["clean"] is True
