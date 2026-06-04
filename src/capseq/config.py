"""Pydantic config loader + validation (PLAN.md Phase 0).

`config/default.yaml` is the single source of config truth. Everything downstream
reads a validated `Config` object; nothing re-parses the YAML or hard-codes these
values. Invalid configs are rejected loudly at load time — that rejection is part
of the Phase 0 exit gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from capseq import TARGET_CLASSES

VALID_TARGETS = tuple(TARGET_CLASSES.keys())
PRIMARY_TARGETS = ("baltimore", "host_domain")


class _Base(BaseModel):
    # Reject unknown keys so typos in YAML fail fast instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Base):
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    reports_dir: Path = Path("reports")


class SplitConfig(_Base):
    holdout_level: Literal["family", "genus"] = "family"
    novel_test_frac: float = Field(0.20, gt=0.0, lt=1.0)
    seen_test_frac: float = Field(0.10, ge=0.0, lt=1.0)
    val_frac: float = Field(0.10, ge=0.0, lt=1.0)
    dedup_identity: float = Field(0.95, gt=0.0, le=1.0)
    min_family_size: int = Field(1, ge=1)

    @model_validator(mode="after")
    def _fracs_leave_room_for_train(self) -> "SplitConfig":
        # novel families are removed first; then seen_test + val are carved from the
        # remaining (seen) pool. Guard the seen-pool fractions, and make sure novel
        # cannot swallow everything.
        if self.seen_test_frac + self.val_frac >= 1.0:
            raise ValueError(
                "seen_test_frac + val_frac must be < 1.0 (need sequences left for training); "
                f"got {self.seen_test_frac} + {self.val_frac}"
            )
        if self.novel_test_frac >= 1.0:
            raise ValueError("novel_test_frac must be < 1.0")
        return self


class FeaturesConfig(_Base):
    kmer_k: int = Field(4, ge=1, le=8)
    canonical: bool = True
    minhash_num: int = Field(128, ge=16)


class BackboneConfig(_Base):
    name: str = "dnabert2"
    hf_id: str = "zhihan1996/DNABERT-2-117M"
    max_tokens: int = Field(512, ge=16)
    pooling: Literal["mean", "cls", "max"] = "mean"
    freeze: bool = True


class TrainConfig(_Base):
    batch_size: int = Field(32, ge=1)
    epochs: int = Field(30, ge=1)
    lr: float = Field(3.0e-4, gt=0.0)
    finetune_lr: float = Field(2.0e-5, gt=0.0)
    weight_decay: float = Field(0.01, ge=0.0)
    rc_augment: bool = True
    class_weighted: bool = True
    early_stop_metric: str = "novel_val_macro_f1"
    early_stop_patience: int = Field(5, ge=1)


class EvalConfig(_Base):
    primary_metric: Literal["macro_f1", "balanced_accuracy"] = "macro_f1"
    ece_bins: int = Field(10, ge=2)


class Config(_Base):
    seed: int = 1337
    targets: list[str] = Field(default_factory=lambda: ["baltimore", "host_domain"])
    paths: PathsConfig = Field(default_factory=PathsConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @field_validator("targets")
    @classmethod
    def _targets_valid(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("targets must be non-empty")
        unknown = [t for t in v if t not in VALID_TARGETS]
        if unknown:
            raise ValueError(
                f"unknown target(s) {unknown}; valid targets are {list(VALID_TARGETS)}"
            )
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate targets in {v}")
        return v

    def classes_for(self, target: str) -> list[str]:
        """Frozen class list for a target (order defines label indices)."""
        return TARGET_CLASSES[target]


def load_config(path: str | Path = "config/default.yaml") -> Config:
    """Load and validate a YAML config. Raises on any invalid field.

    The raising behaviour is intentional and tested: a malformed config must not
    silently fall back to defaults.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config root must be a mapping, got {type(raw).__name__}")
    return Config.model_validate(raw)
