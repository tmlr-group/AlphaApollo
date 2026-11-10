"""Experiment recipes, immutable file bindings, and exact config validation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

CELLS = {
    "K562": "replogle_k562_essential_full",
    "RPE1": "replogle_rpe1_essential_full",
    "HepG2": "nadig_hepg2_essential_full",
    "Jurkat": "nadig_jurkat_essential_full",
}
COMMON_TOOLS = [
    "artifact_get",
    "bio_database_retrieve",
    "response_matrix_inspect",
    "feature_lookup",
    "anndata_qc",
    "differential_expression",
    "pathway_enrich",
]
STATE_TOOLS = ["state_predict", "response_analyze", "effect_to_hit_rank"]


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def save(path, value):
    # Atomic publication: a killed process must not leave a valid-looking receipt.
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Dataset(Strict):
    cells: list[str]
    official_split: int = Field(ge=1, le=3)
    hallmarks: str
    candidates: str
    repeat_seed: int = Field(ge=0)


class Agent(Strict):
    model: str = Field(min_length=1)
    output_token_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    request_options: dict[str, JsonValue] = Field(default_factory=dict)
    max_episode_tokens: int = Field(gt=0)
    max_request_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_llm_requests: int = Field(gt=0)
    timeout_seconds: int = Field(gt=0)
    train_examples: int = Field(gt=0)

    @model_validator(mode="after")
    def request_contract(self):
        protected = {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "stream",
            "n",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
        }
        require(
            not protected.intersection(self.request_options),
            "request_options cannot override messages, tools, model, "
            "response count or token limits",
        )
        require(self.model == self.model.strip(), "model must not contain surrounding whitespace")
        json.dumps(self.request_options, allow_nan=False)
        return self


class Execution(Strict):
    episode_workers: int = Field(gt=0)
    llm_max_inflight: int = Field(gt=0)
    state_max_inflight_per_gpu: int = Field(gt=0)
    parallel_tool_calls: bool


class Tools(Strict):
    max_attempts: int = Field(gt=0)
    common: list[str]
    state_extra: list[str]
    count_failures_and_cache_hits: bool
    max_observation_bytes: int = Field(gt=0)
    analysis_top_n: int = Field(gt=0, le=5)


class State(Strict):
    train: bool
    basal_cells: int = Field(gt=0)
    scout_cells_per_candidate: int = Field(gt=0)
    append_rounds: int = Field(gt=0)
    append_candidates: int = Field(gt=0)
    append_cells_per_candidate: int = Field(gt=0)
    controls_per_call: int = Field(gt=0)
    readout: str
    refit: bool
    cache: str


class Database(Strict):
    mode: str
    sources: list[str]
    max_candidates: int = Field(gt=0, le=20)
    max_records: int = Field(gt=0, le=20)
    allow_live_fallback: bool


class Evaluation(Strict):
    budget_fraction: float
    fdr_target: float
    online_calls: int
    grade_after_all_predictions_lock: bool


class Recipe(Strict):
    schema_version: int
    experiment_id: str
    dataset: Dataset
    methods: list[str]
    agent: Agent
    execution: Execution
    tools: Tools
    state: State
    database: Database
    evaluation: Evaluation

    @model_validator(mode="after")
    def scientific_contract(self):
        require(
            self.schema_version == 3,
            "use recipe version 3 with saved readout admission and 64-cell STATE sampling",
        )
        require(
            self.dataset.cells
            and len(set(self.dataset.cells)) == len(self.dataset.cells)
            and set(self.dataset.cells) <= set(CELLS),
            "invalid cells",
        )
        require(
            self.dataset.hallmarks == "all_frozen_50"
            and self.dataset.candidates == "full_frozen_index",
            "retain all Hallmarks and every official frozen candidate",
        )
        require(self.methods == ["agent_only", "agent_state"], "exactly two methods are required")
        require(
            self.tools.common == COMMON_TOOLS and self.tools.state_extra == STATE_TOOLS,
            "public grants must match between methods",
        )
        require(
            self.tools.max_attempts == 50 and self.tools.count_failures_and_cache_hits,
            "both methods have 50 counted tool attempts",
        )
        require(
            not self.state.train
            and not self.state.refit
            and self.state.readout == "frozen_existing_head",
            "this entry point runs inference without fitting",
        )
        require(self.state.cache == "disabled", "this measured runner uses fresh STATE calls")
        require(
            self.state.scout_cells_per_candidate == self.state.append_cells_per_candidate == 64,
            "the formal readout precheck requires a fixed 64-cell sampling quantum",
        )
        require(
            self.state.basal_cells == self.state.controls_per_call == 64,
            "formal assets require 64 basal/control cells",
        )
        require(
            self.state.append_rounds == 10 and self.state.append_candidates == 5,
            "formal STATE budget is ten append calls of at most five candidates",
        )
        require(
            not self.execution.parallel_tool_calls
            and self.execution.state_max_inflight_per_gpu == 1,
            "tools are serial per episode; STATE is serial per GPU",
        )
        require(
            self.agent.max_output_tokens
            < self.agent.max_request_tokens
            <= self.agent.max_episode_tokens,
            "token budget hierarchy is invalid",
        )
        require(
            self.agent.max_llm_requests == self.tools.max_attempts + 1,
            "reserve one final answer after 50 single-tool responses",
        )
        require(
            self.database.mode == "replay" and not self.database.allow_live_fallback,
            "episode database retrieval must be offline",
        )
        require(
            len(set(self.database.sources)) == len(self.database.sources),
            "duplicate database source",
        )
        require(
            self.evaluation.online_calls == 0 and self.evaluation.grade_after_all_predictions_lock,
            "TEST grading occurs after both complete outputs lock",
        )
        require(
            self.evaluation.budget_fraction == 0.05 and self.evaluation.fdr_target == 0.20,
            "retain official benchmark metrics",
        )
        return self

    @property
    def episodes(self):
        return len(self.dataset.cells) * 50 * 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_recipe(path):
    return Recipe.model_validate(read_yaml(path))


def chat_completions_url(api_base):
    require(isinstance(api_base, str), "api_base must be an HTTP(S) API base URL")
    url = urlsplit(api_base)
    require(
        api_base == api_base.strip()
        and not any(c.isspace() for c in api_base)
        and url.scheme in {"http", "https"}
        and url.hostname
        and url.username is None
        and url.password is None
        and not url.query
        and not url.fragment,
        "api_base must be an HTTP(S) base URL without credentials, query or fragment",
    )
    # Accessing port also validates malformed or out-of-range port values.
    _ = url.port
    require(
        not url.path.rstrip("/").endswith("/chat/completions"),
        "api_base is the base URL, not the full /chat/completions endpoint",
    )
    return api_base.rstrip("/") + "/chat/completions"


def bound_file(binding, base):
    require(set(binding) == {"path", "sha256"}, "file binding requires path and sha256")
    path = (Path(base) / binding["path"]).resolve()
    require(
        path.is_file() and sha(path) == binding["sha256"], f"missing or changed bound file: {path}"
    )
    return path


def validate_scores(scores, candidates):
    require(
        isinstance(scores, dict) and set(scores) == set(candidates),
        "final scores must cover all candidates",
    )
    require(
        all(type(v) in (int, float) and math.isfinite(v) for v in scores.values()),
        "final scores must be finite numbers",
    )
    return {gene: float(scores[gene]) for gene in candidates}
