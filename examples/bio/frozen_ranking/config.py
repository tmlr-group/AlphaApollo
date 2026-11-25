"""Operator bindings for the frozen PerturbHD ranking workflow."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from examples.bio.pi_backend import pi_model_provider

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SPLITS = ("split-1", "split-2", "split-3")
ReasoningEffort = Literal["off", "minimal", "low", "medium", "high", "xhigh"]
MembershipSource = Literal["official", "artifact-derived"]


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
    sha256: Digest | None = None

    def resolve(self, root: Path, *, manifest_digest: str | None = None) -> Path:
        path = (root / Path(self.path).expanduser()).resolve()
        expected = self.sha256 if manifest_digest is None else manifest_digest
        if expected is None or self.sha256 not in (None, expected) or sha256(path) != expected:
            raise ValueError(f"artifact SHA-256 mismatch: {path}")
        return path


class PinnedArtifact(Artifact):
    sha256: Digest


class Split(Settings):
    candidate_index: PinnedArtifact
    mapper: Artifact
    database_weight: float = Field(default=0, ge=0, le=1, strict=True)


class Runtime(Settings):
    model: NonEmpty
    pi_settings: NonEmpty
    pi_models: NonEmpty
    served_checkpoint_revision: NonEmpty | None = None
    pi_version: Literal["1.5.0"] = "1.5.0"
    reasoning_effort: ReasoningEffort = "medium"
    concurrency: int = Field(default=32, ge=1, le=128, strict=True)
    timeout_s: float = Field(default=240, gt=0, strict=True)
    max_tool_attempts: int = Field(default=8, ge=3, le=32, strict=True)
    audit: bool = Field(default=True, strict=True)

    @model_validator(mode="after")
    def check_model(self) -> Runtime:
        pi_model_provider("pi", self.model)
        return self


class ScoringProtocol(Settings):
    hit_fraction: float = Field(default=0.02, gt=0, le=1, strict=True)
    budget_fraction: float = Field(default=0.05, gt=0, le=1, strict=True)
    fdr_target: float = Field(default=0.20, ge=0, le=1, strict=True)
    tie_permutations: int = Field(default=100, ge=1, strict=True)
    tie_seed: int = Field(default=0, ge=0, strict=True)


class Evaluation(ScoringProtocol):
    effects: PinnedArtifact | None = None
    parquet_member: NonEmpty | None = None
    scorer_sha256: Digest | None = None
    diana_results_dir: NonEmpty | None = None


class FrozenRankingConfig(Settings):
    version: Literal[1] = 1
    workflow: Literal["frozen_ranking"] = "frozen_ranking"
    dataset: Literal["replogle_k562_essential_full"] = "replogle_k562_essential_full"
    membership_source: MembershipSource = "official"
    evidence: Artifact
    training_manifest: PinnedArtifact
    evo2_enabled: Literal[False] = False
    splits: dict[str, Split]
    runtime: Runtime
    evaluation: Evaluation = Field(default_factory=Evaluation)
    output_directory: NonEmpty

    @property
    def scoring_protocol(self) -> ScoringProtocol:
        return ScoringProtocol.model_validate(
            self.evaluation.model_dump(include=set(ScoringProtocol.model_fields))
        )

    @model_validator(mode="after")
    def check_splits(self) -> FrozenRankingConfig:
        if set(self.splits) != set(SPLITS):
            raise ValueError("splits must bind split-1, split-2 and split-3")
        return self


def load_config(path: Path) -> FrozenRankingConfig:
    return FrozenRankingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
