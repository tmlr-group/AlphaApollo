"""Operator bindings for the frozen PerturbHD ranking workflow."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SPLITS = ("split-1", "split-2", "split-3")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Artifact(Settings):
    path: NonEmpty
    sha256: Digest

    def resolve(self, root: Path) -> Path:
        path = (root / self.path).resolve()
        if sha256(path) != self.sha256:
            raise ValueError(f"artifact SHA-256 mismatch: {path}")
        return path


class Split(Settings):
    candidate_index: Artifact
    mapper: Artifact
    database_weight: float = Field(default=0, ge=0, le=1, strict=True)
    legacy_predictions: Artifact | None = None


class Runtime(Settings):
    model: NonEmpty = "qwen-gateway/qwen3.8-27b-fp8"
    pi_version: Literal["1.5.0"] = "1.5.0"
    reasoning_effort: Literal["medium"] = "medium"
    concurrency: int = Field(default=32, ge=1, le=128, strict=True)
    timeout_s: float = Field(default=240, gt=0, strict=True)
    max_tool_attempts: int = Field(default=8, ge=3, le=32, strict=True)
    audit: bool = Field(default=True, strict=True)

    @model_validator(mode="after")
    def check_model(self) -> Runtime:
        if self.model.count("/") != 1 or not all(self.model.split("/")):
            raise ValueError("runtime.model must contain a Pi provider and model ID")
        return self


class Evaluation(Settings):
    effects: Artifact
    parquet_member: NonEmpty | None = None
    scorer_sha256: Digest = "b67cb9374b291811ab9434b5a48d8b3e7233761ffd8c4b819935bdcfc1053a92"
    hit_fraction: float = Field(default=0.02, gt=0, le=1, strict=True)
    budget_fraction: float = Field(default=0.05, gt=0, le=1, strict=True)
    fdr_target: float = Field(default=0.20, ge=0, le=1, strict=True)
    tie_permutations: int = Field(default=100, ge=1, strict=True)
    tie_seed: int = Field(default=0, ge=0, strict=True)
    diana_results_dir: NonEmpty | None = None


class FrozenRankingConfig(Settings):
    version: Literal[1] = 1
    workflow: Literal["frozen_ranking"] = "frozen_ranking"
    dataset: Literal["replogle_k562_essential_full"] = "replogle_k562_essential_full"
    evidence: Artifact
    training_manifest: Artifact
    evo2_enabled: Literal[False] = False
    splits: dict[str, Split]
    runtime: Runtime = Field(default_factory=Runtime)
    evaluation: Evaluation
    output_directory: NonEmpty

    @model_validator(mode="after")
    def check_splits(self) -> FrozenRankingConfig:
        if set(self.splits) != set(SPLITS):
            raise ValueError("splits must bind split-1, split-2 and split-3")
        if len({s.legacy_predictions is not None for s in self.splits.values()}) != 1:
            raise ValueError("legacy predictions must bind all three splits or be omitted")
        return self


def load_config(path: Path) -> FrozenRankingConfig:
    return FrozenRankingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
