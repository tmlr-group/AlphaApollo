"""Operator bindings for the frozen PerturbHD ranking workflow."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from examples.bio.pi_backend import pi_model_provider

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SPLITS = ("split-1", "split-2", "split-3")
SplitName = Literal["split-1", "split-2", "split-3"]
HALLMARK = re.compile(r"HALLMARK_[A-Z0-9_]+")
HALLMARKS_PER_SPLIT = 50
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


class Subset(Settings):
    """A smoke-test selection of splits and Hallmarks; absent means all 150 tasks."""

    splits: tuple[SplitName, ...] = Field(default=SPLITS, min_length=1)
    hallmarks: tuple[NonEmpty, ...] | None = Field(default=None, min_length=1)
    max_hallmarks: int | None = Field(default=None, ge=1, le=HALLMARKS_PER_SPLIT, strict=True)

    @field_validator("splits")
    @classmethod
    def order_splits(cls, splits: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(splits)) != len(splits):
            raise ValueError("subset.splits must not repeat a split")
        return tuple(split for split in SPLITS if split in splits)

    @model_validator(mode="after")
    def check_hallmarks(self) -> Subset:
        if self.hallmarks is not None:
            if self.max_hallmarks is not None:
                raise ValueError("set subset.hallmarks or subset.max_hallmarks, not both")
            if len(set(self.hallmarks)) != len(self.hallmarks):
                raise ValueError("subset.hallmarks must not repeat a Hallmark")
            invalid = [item for item in self.hallmarks if not HALLMARK.fullmatch(item)]
            if invalid:
                raise ValueError(f"subset.hallmarks contains invalid identifiers: {invalid}")
        return self

    def select(self, split: str, axis: tuple[str, ...]) -> tuple[str, ...]:
        """Return the selected Hallmarks in the split's sorted axis order."""
        if self.hallmarks is not None:
            missing = sorted(set(self.hallmarks) - set(axis))
            if missing:
                raise ValueError(f"{split} has no Hallmark named {', '.join(missing)}")
            return tuple(item for item in axis if item in self.hallmarks)
        return axis[: self.max_hallmarks]


def add_subset_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("smoke-test subset (default: all 3 splits x 50 Hallmarks)")
    group.add_argument("--splits", nargs="+", choices=SPLITS, help="bind only these splits")
    hallmarks = group.add_mutually_exclusive_group()
    hallmarks.add_argument("--max-hallmarks", type=int, help="first N Hallmarks of each split")
    hallmarks.add_argument("--hallmarks", nargs="+", help="named Hallmarks of each split")


def subset_from_args(args: argparse.Namespace) -> Subset | None:
    values = {
        key: value
        for key in ("splits", "hallmarks", "max_hallmarks")
        if (value := getattr(args, key)) is not None
    }
    return Subset.model_validate(values) if values else None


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
    subset: Subset | None = None
    output_directory: NonEmpty

    @property
    def selected_splits(self) -> tuple[str, ...]:
        return SPLITS if self.subset is None else self.subset.splits

    def select_hallmarks(self, split: str, axis: tuple[str, ...]) -> tuple[str, ...]:
        return axis if self.subset is None else self.subset.select(split, axis)

    def sealed(self) -> dict:
        """The resolved configuration a prediction seal binds; a full run omits `subset`."""
        exclude = {"evaluation"} if self.subset is not None else {"evaluation", "subset"}
        return {
            **self.model_dump(mode="json", exclude=exclude),
            "scoring_protocol": self.scoring_protocol.model_dump(mode="json"),
        }

    @property
    def scoring_protocol(self) -> ScoringProtocol:
        return ScoringProtocol.model_validate(
            self.evaluation.model_dump(include=set(ScoringProtocol.model_fields))
        )

    @model_validator(mode="after")
    def check_splits(self) -> FrozenRankingConfig:
        if self.subset is None:
            if set(self.splits) != set(SPLITS):
                raise ValueError("splits must bind split-1, split-2 and split-3")
        elif not set(self.subset.splits) <= set(self.splits) <= set(SPLITS):
            raise ValueError(
                "splits must bind every subset split and only split-1, split-2 or split-3"
            )
        return self


def load_config(path: Path) -> FrozenRankingConfig:
    return FrozenRankingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
