"""Phase 0 exit gate: config loads, validates, and rejects bad configs."""

import pytest
import yaml
from pydantic import ValidationError

from capseq.config import Config, load_config


def test_default_config_loads():
    cfg = load_config("config/default.yaml")
    assert cfg.seed == 1337
    assert "baltimore" in cfg.targets
    assert cfg.split.holdout_level == "family"
    assert cfg.classes_for("baltimore")[0] == "dsDNA"
    assert len(cfg.classes_for("host_domain")) == 3


def test_rejects_unknown_target():
    with pytest.raises(ValidationError):
        Config.model_validate({"targets": ["baltimore", "not_a_target"]})


def test_rejects_empty_targets():
    with pytest.raises(ValidationError):
        Config.model_validate({"targets": []})


def test_rejects_duplicate_targets():
    with pytest.raises(ValidationError):
        Config.model_validate({"targets": ["baltimore", "baltimore"]})


def test_rejects_out_of_range_fraction():
    with pytest.raises(ValidationError):
        Config.model_validate({"split": {"novel_test_frac": 1.5}})


def test_rejects_fracs_leaving_no_train():
    with pytest.raises(ValidationError):
        Config.model_validate({"split": {"seen_test_frac": 0.6, "val_frac": 0.6}})


def test_rejects_unknown_key():
    with pytest.raises(ValidationError):
        Config.model_validate({"this_key_is_not_in_schema": 1})


def test_rejects_bad_holdout_level():
    with pytest.raises(ValidationError):
        Config.model_validate({"split": {"holdout_level": "kingdom"}})


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("config/does_not_exist.yaml")


def test_invalid_yaml_file_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"backbone": {"pooling": "not_a_pooling"}}))
    with pytest.raises(ValidationError):
        load_config(p)
