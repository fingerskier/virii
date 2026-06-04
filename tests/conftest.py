"""Shared pytest fixtures: a tmp-rooted config and the synthetic manifest/splits."""

from __future__ import annotations

import pandas as pd
import pytest

from capseq.config import load_config


@pytest.fixture
def cfg(tmp_path):
    """Default config with all paths rooted in a tmp dir (no repo-dir writes)."""
    c = load_config("config/default.yaml")
    c.paths.data_dir = tmp_path / "data"
    c.paths.raw_dir = tmp_path / "data/raw"
    c.paths.processed_dir = tmp_path / "data/processed"
    c.paths.cache_dir = tmp_path / "data/cache"
    c.paths.reports_dir = tmp_path / "reports"
    return c


@pytest.fixture
def fixture_dir(tmp_path):
    """A written synthetic fixture directory."""
    from capseq.data.synthetic import default_spec, write_fixture

    return write_fixture(tmp_path / "fixture", default_spec(1337))


@pytest.fixture
def manifest(fixture_dir) -> pd.DataFrame:
    from capseq.data.labels import from_synthetic

    return from_synthetic(fixture_dir)


@pytest.fixture
def split_result(manifest, cfg):
    from capseq.data.splits import make_splits

    return make_splits(
        manifest, seed=cfg.seed, holdout_level=cfg.split.holdout_level,
        novel_test_frac=cfg.split.novel_test_frac, seen_test_frac=cfg.split.seen_test_frac,
        val_frac=cfg.split.val_frac, dedup_identity=cfg.split.dedup_identity,
        minhash_num=cfg.features.minhash_num, targets=cfg.targets,
    )


@pytest.fixture
def splits(split_result) -> dict[str, pd.DataFrame]:
    frame = split_result.frame
    return {s: frame[frame["split"] == s].reset_index(drop=True)
            for s in ["train", "val", "seen_test", "novel_test"]}
