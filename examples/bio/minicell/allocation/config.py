"""Strict run identity and task matrix for the allocation-only study."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.domains.bio.tools.database_retrieval import DatabaseRetrievalConfig
from alphaapollo.prompts import prompt_resource
from examples.bio.minicell.assets import frozen, sha
from examples.bio.tool_config import AnalysisToolConfig


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class Planner(Strict):
    model: str = Field(min_length=1)
    reasoning_effort: Literal["medium", "high"] = "medium"
    provider_identity: str = Field(min_length=1)
    max_total_tokens: int = Field(gt=0)
    max_request_tokens: int = Field(gt=0)
    timeout_s: int = Field(default=600, ge=1, le=1800)

    @model_validator(mode="after")
    def limits(self):
        if self.max_request_tokens > self.max_total_tokens:
            raise ValueError("request reservation exceeds total token budget")
        return self


class Allocation(Strict):
    repeat_to_rng_group: list[int] = Field(default_factory=lambda: [0, 1, 2])
    max_tool_attempts: int = Field(default=20, ge=3, le=20)
    mapper_atol: float = Field(default=1e-12, gt=0, le=1e-10)
    bootstrap_seed: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def repeat_binding(self):
        if sorted(self.repeat_to_rng_group) != [0, 1, 2] or any(
            type(x) is not int for x in self.repeat_to_rng_group
        ):
            raise ValueError("repeats must bijectively map to the three RNG groups")
        return self


class Config(Allocation):
    schema_version: Literal[1] = 1
    protocol: Literal["minicell_allocation_v1"] = "minicell_allocation_v1"
    mode: Literal["purchased_block_replay"] = "purchased_block_replay"
    bank_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    prompt_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pilot_phenotypes: list[str] = Field(min_length=5, max_length=5)
    pilot_selection_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    allocation_rounds: Literal[10] = 10
    candidates_per_allocation: Literal[5] = 5
    cells_per_candidate: Literal[8] = 8
    planner: Planner
    analysis: AnalysisToolConfig | None = None
    retrieval: DatabaseRetrievalConfig | None = None
    active_database_sources: list[str] = Field(default_factory=list)
    retrieval_snapshot_sha256: str | None = None
    final_ranking_owner: Literal["coordinator_frozen_mapper"] = "coordinator_frozen_mapper"
    train_context: Literal["all_1353_train_examples"] = "all_1353_train_examples"
    initial_llm_prior: Literal["none"] = "none"

    engineering_acceptance: Literal["tool_integration_v1"] | None = None
    acceptance_prompt_sha256: str | None = None

    @model_validator(mode="after")
    def identities(self):
        if self.engineering_acceptance:
            if (
                self.acceptance_prompt_sha256
                != hashlib.sha256(
                    prompt_resource(
                        "domains.bio.minicell.tool_acceptance", suffix=".txt"
                    ).read_bytes()
                ).hexdigest()
            ):
                raise ValueError("engineering acceptance prompt changed")
        elif self.acceptance_prompt_sha256 is not None:
            raise ValueError("acceptance prompt requires an engineering profile")
        if len(set(self.pilot_phenotypes)) != 5 or not set(self.pilot_phenotypes) <= set(
            frozen()["phenotype_ids"]
        ):
            raise ValueError("pilot requires five unique frozen Hallmarks")
        if self.retrieval:
            if self.retrieval.mode != "replay" or not self.active_database_sources:
                raise ValueError("allocation requires frozen offline database replay")
            if len(set(self.active_database_sources)) != len(self.active_database_sources):
                raise ValueError("duplicate active database source")
            if any(
                s not in self.retrieval.sources or self.retrieval.source_unavailable_reason(s)
                for s in self.active_database_sources
            ):
                raise ValueError("active database source is not admitted")
            if not self.retrieval_snapshot_sha256 or len(self.retrieval_snapshot_sha256) != 64:
                raise ValueError("missing retrieval snapshot digest")
        elif self.active_database_sources or self.retrieval_snapshot_sha256:
            raise ValueError("database identities without retrieval binding")
        return self

    def identity(self):
        value = self.model_dump(mode="json")
        # Preserve identities of pre-existing JSON scientific configurations.
        if self.engineering_acceptance is None:
            value.pop("engineering_acceptance")
            value.pop("acceptance_prompt_sha256")
        return digest(value)

    def require_arm(self, arm):
        if arm not in {"F", "G", "A", "T", "A_analysis", "A_database"}:
            raise ValueError("unknown allocation arm")
        if arm in {"T", "A_analysis"} and self.analysis is None:
            raise ValueError("analysis grant requires its sandbox binding")
        if arm in {"T", "A_database"} and self.retrieval is None:
            raise ValueError("database grant requires a frozen retrieval binding")


def load_config(path):
    from .yaml_config import load_yaml

    return Config.model_validate(
        load_yaml(path) if Path(path).suffix in {".yaml", ".yml"} else read(path)
    )


def task_matrix(config, stage):
    if stage not in {"pilot", "main", "ablation"}:
        raise ValueError("unknown stage")
    phenotypes = config.pilot_phenotypes if stage == "pilot" else frozen()["phenotype_ids"]
    arms = ["A_analysis", "A_database"] if stage == "ablation" else ["F", "G", "A", "T"]
    return [
        {"phenotype": p, "repeat": r, "arm": a} for p in phenotypes for r in range(3) for a in arms
    ]


def select_pilot(train, output):
    """TRAIN-only variance quintiles; fixed rule, never a TEST performance filter."""
    import numpy as np
    import pandas as pd

    frame = pd.read_parquet(train)
    if set(frame["split-1"]) != {"train"}:
        raise ValueError("pilot selector accepts a TRAIN-only export")
    ids = frozen()["candidate_ids"]
    if set(frame.pert) & set(ids) or frame.duplicated(["pert", "pheno"]).any():
        raise ValueError("invalid TRAIN axis")
    if not np.isfinite(frame.mean_diff).all():
        raise ValueError("nonfinite TRAIN evidence")
    if (
        set(frame.pheno) != set(frozen()["phenotype_ids"])
        or not (frame.groupby("pheno").size() == 1353).all()
    ):
        raise ValueError("expected 1353 TRAIN examples for each of 50 Hallmarks")
    variation = frame.groupby("pheno").mean_diff.var().sort_index().sort_values(kind="stable")
    result = {
        "rule": "TRAIN variance sorted ascending, canonical ties, positions 0/12/24/36/49",
        "train_sha256": sha(train),
        "phenotypes": [variation.index[i] for i in [0, 12, 24, 36, 49]],
        "test_labels_read": False,
    }
    save(output, result)
    return result


class Inputs(Strict):
    state_source: str
    historical_assets: str
    train_parquet: str
    hallmark_gmt: str
    analysis_image: str


class Execution(Strict):
    task_limit: int = Field(gt=0)
    provider_endpoint: str


class Study(Strict):
    version: Literal[1]
    checkout: str
    run_root: str
    inputs: Inputs
    planner: Planner
    allocation: Allocation
    retrieval: DatabaseRetrievalConfig
    execution: Execution


def load_study(path):
    from .runtime import bootstrap
    from .yaml_config import bind_environment, load_yaml

    value = bind_environment(load_yaml(path))
    bootstrap(value["checkout"])
    # Cache storage is assigned by the script; YAML must not define a second location.
    if "cache_dir" in value["retrieval"]:
        raise ValueError("retrieval.cache_dir is owned by run_root/database-cache")
    value["retrieval"]["cache_dir"] = str(Path(value["run_root"]).resolve() / "database-cache")
    study = Study.model_validate(value)
    bound_paths = [study.checkout, study.run_root]
    bound_paths += [
        getattr(study.inputs, name)
        for name in ("state_source", "historical_assets", "train_parquet", "hallmark_gmt")
    ]
    if not all(Path(p).is_absolute() for p in bound_paths):
        raise ValueError("checkout, run_root and input file paths must be absolute")
    if study.retrieval.mode != "live":
        raise ValueError(
            "study retrieval is the acquisition recipe; prepare creates offline replay"
        )
    return study
