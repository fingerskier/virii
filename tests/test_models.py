"""Phase 3-5 models: baseline, lookup, probe (fallback), finetune (no-torch)."""

from capseq.models.baseline import run_baseline
from capseq.models.finetune import run_finetune
from capseq.models.lookup import run_lookup
from capseq.models.probe import phase4_decision, run_probe


def _has_metrics(run, targets):
    for t in targets:
        for split in ["seen_test", "novel_test"]:
            node = run.metrics.get(t, {}).get(split, {})
            assert "macro_f1" in node
            assert 0.0 <= node["macro_f1"] <= 1.0


def test_baseline_runs(splits, cfg):
    run = run_baseline(splits, cfg.targets, cfg.classes_for, k=cfg.features.kmer_k, seed=cfg.seed)
    _has_metrics(run, cfg.targets)
    assert run.name.startswith("kmer_")


def test_lookup_runs_and_reports_similarity(splits, cfg):
    run = run_lookup(splits, cfg.targets, cfg.classes_for, num=cfg.features.minhash_num)
    _has_metrics(run, cfg.targets)
    assert "mean_nn_similarity" in run.extra


def test_probe_fallback_runs(splits, cfg):
    run = run_probe(
        splits, cfg.targets, cfg.classes_for, cache_dir=str(cfg.paths.cache_dir),
        seed=cfg.seed, force_fallback=True,
    )
    assert run.extra["backend"] == "fallback"
    _has_metrics(run, cfg.targets)


def test_probe_embedding_cache(splits, cfg):
    # second run should hit the on-disk cache without error
    for _ in range(2):
        run_probe(splits, cfg.targets, cfg.classes_for,
                  cache_dir=str(cfg.paths.cache_dir), seed=cfg.seed, force_fallback=True)
    assert any(cfg.paths.cache_dir.glob("emb_fallback_*.npz"))


def test_phase4_decision_structure(splits, cfg):
    base = run_baseline(splits, cfg.targets, cfg.classes_for, k=cfg.features.kmer_k, seed=cfg.seed)
    probe = run_probe(splits, cfg.targets, cfg.classes_for,
                      cache_dir=str(cfg.paths.cache_dir), seed=cfg.seed, force_fallback=True)
    decision = phase4_decision(probe, base, cfg.targets)
    assert decision["recommendation"] in (
        "PROCEED to fine-tune", "STOP — no signal beyond k-mers"
    )
    assert "proceed" in decision
    assert len(decision["per_target"]) == len(cfg.targets)


def test_finetune_no_torch_runs(splits, cfg):
    run = run_finetune(
        splits, cfg.targets, cfg.classes_for, k=cfg.features.kmer_k, seed=cfg.seed,
        rc_augment=True, force_no_torch=True,
    )
    assert run.extra["backend"] == "kmer_mlp_fallback"
    _has_metrics(run, cfg.targets)


def test_finetune_charcnn_runs_if_torch(splits, cfg):
    import pytest

    pytest.importorskip("torch")
    run = run_finetune(
        splits, cfg.targets, cfg.classes_for, seed=cfg.seed, epochs=5, max_len=1500,
    )
    assert run.extra["backend"] == "charcnn"
    _has_metrics(run, cfg.targets)
