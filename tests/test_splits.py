"""Phase 2 exit gate: clade-aware splits, zero leakage, coverage, family-disjointness."""

from capseq.data.splits import SPLIT_NAMES, load_splits, write_splits


def test_four_splits_present_and_nonempty(split_result):
    frame = split_result.frame
    sizes = frame["split"].value_counts().to_dict()
    for name in SPLIT_NAMES:
        assert sizes.get(name, 0) > 0, f"split {name} is empty"


def test_leakage_audit_clean(split_result):
    assert split_result.audit["clean"] is True
    assert split_result.audit["n_violations"] == 0


def test_novel_families_disjoint_from_training(split_result):
    frame = split_result.frame
    novel_fams = set(frame.loc[frame["split"] == "novel_test", "ictv_family"])
    train_fams = set(frame.loc[frame["split"].isin(["train", "val", "seen_test"]), "ictv_family"])
    assert novel_fams.isdisjoint(train_fams)
    assert split_result.audit["family_disjoint"] is True


def test_seen_test_families_are_training_families(split_result):
    frame = split_result.frame
    seen_fams = set(frame.loc[frame["split"] == "seen_test", "ictv_family"])
    train_fams = set(frame.loc[frame["split"] == "train", "ictv_family"])
    # seen-clade test must come from families that are also in training
    assert seen_fams <= train_fams


def test_coverage_reports_present_classes(split_result):
    cov = split_result.coverage
    assert "counts" in cov and "missing_classes" in cov
    for name in SPLIT_NAMES:
        assert name in cov["counts"]


def test_write_and_load_splits(split_result, cfg):
    paths = write_splits(split_result, cfg.paths.processed_dir, cfg.paths.reports_dir)
    for name in SPLIT_NAMES:
        assert name in paths
    assert (cfg.paths.reports_dir / "leakage_audit.json").exists()
    assert (cfg.paths.reports_dir / "coverage.json").exists()
    loaded = load_splits(cfg.paths.processed_dir)
    assert set(loaded) == set(SPLIT_NAMES)


def test_dedup_runs_before_split(split_result):
    # dedup must have removed the synthetic near-duplicates
    assert split_result.audit["dedup_dropped"] > 0
