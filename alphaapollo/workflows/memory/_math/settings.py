"""Search-policy mapping, option/composition validation, and branch state containers."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from alphaapollo.domains.math.search import (
    CIRCLE_PACKING_SYSTEM_PROMPT as _CIRCLE_PACKING_SYSTEM_PROMPT,
)
from alphaapollo.domains.math.search import (
    circle_packing_prompt_builder as _load_skydiscover_prompt_builder,
)
from alphaapollo.reasoning.search.population import (
    SampledContext as _SampledContext,
)
from alphaapollo.reasoning.search.population import (
    _validated_skydiscover_database_config,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowResumeStep
from alphaapollo.workflows.config import MemoryConfig, WorkflowConfig

_FACADE_MODULE_NAME = "alphaapollo.workflows.memory.math"
_T = TypeVar("_T")

_SEARCH_BY_WORKFLOW = {
    "math_topk": "topk",
    "math_best_of_n": "best_of_n",
    "math_beam_search": "beam_search",
    "math_openevolve_native": "openevolve_native",
    "math_adaevolve": "adaevolve",
}
_ROOT_OPTION_KEYS = frozenset(
    {
        "candidate_budget",
        "database",
        "initial_program_path",
        "max_context_chars",
        "num_context_programs",
        "random_seed",
        "retry_times",
    }
)
_INITIAL_PROGRAM_STEP_ID = "initial_program"
_OPTIMIZER_ROLE_ID = "optimizer"


def _facade_override(name: str, default: _T) -> _T:
    """Resolve an attribute via the facade module when loaded so test overrides apply."""

    facade = sys.modules.get(_FACADE_MODULE_NAME)
    return getattr(facade, name, default) if facade is not None else default


def math_search_name(workflow_name: str) -> str:
    """Return the sole search-policy name authorized by a Math workflow."""

    try:
        return _SEARCH_BY_WORKFLOW[workflow_name]
    except KeyError as exc:
        raise ValueError(
            f"{workflow_name!r} is not a supported Math workflow; expected one of "
            f"{sorted(_SEARCH_BY_WORKFLOW)}"
        ) from exc


def validate_math_memory_composition(
    config: MemoryConfig,
    *,
    workflow: WorkflowConfig,
    environment_type: str,
) -> None:
    """Reject an unusable MathMemory recipe before resources are constructed."""

    if environment_type != "circle_packing":
        raise ValueError("MathMemory requires environment.type='circle_packing'")
    non_agent_steps = [step.id for step in workflow.steps if step.kind != "agent"]
    if non_agent_steps:
        raise ValueError(
            f"MathMemory requires an agent-only workflow; incompatible steps: {non_agent_steps}"
        )
    settings = _validated_math_memory_settings(config, workflow_name=workflow.name)
    validate_db_config = _facade_override(
        "_validated_skydiscover_database_config",
        _validated_skydiscover_database_config,
    )
    validate_db_config(
        settings.search_name,
        settings.database_options,
        Path("."),
    )


@dataclass(frozen=True, slots=True)
class _MathMemorySettings:
    search_name: str
    options: Mapping[str, Any]
    database_options: Mapping[str, Any]
    initial_program_path: Path
    initial_program: str


@dataclass(frozen=True, slots=True)
class _SessionConfig:
    workflow_name: str
    search_name: str
    candidate_budget: int
    num_context_programs: int
    random_seed: int
    retry_times: int
    max_context_chars: int
    database_options: Mapping[str, Any]
    initial_program: str
    initial_program_path: Path
    initial_program_sha256: str
    checkpoint_config_sha256: str


@dataclass(slots=True)
class _SearchState:
    database: object
    program_type: type
    checkpoint_path: Path
    random_state: object
    pending: _SampledContext | None = None
    pending_attempts: int = 0
    logical_iteration: int = 0
    evaluations: int = 0
    results: dict[str, Any] | None = None
    rewards: dict[str, float] | None = None
    program_sources: dict[str, str] | None = None
    last_error: str | None = None
    failed_attempts: list[dict[str, object]] | None = None
    finalized_id: str | None = None
    ada_seeded: bool = False
    initial_candidate_id: str | None = None
    recovered_steps: tuple[WorkflowResumeStep, ...] = ()
    pending_recovered: bool = False
    recovered_pending_step_id: str | None = None

    def __post_init__(self) -> None:
        self.results = {} if self.results is None else self.results
        self.rewards = {} if self.rewards is None else self.rewards
        self.program_sources = {} if self.program_sources is None else self.program_sources
        self.failed_attempts = [] if self.failed_attempts is None else self.failed_attempts


def _build_session_config(
    config: MemoryConfig,
    *,
    workflow_name: str,
) -> _SessionConfig:
    settings = _validated_math_memory_settings(config, workflow_name=workflow_name)
    options = settings.options
    candidate_budget = int(options.get("candidate_budget", 10))
    num_context_programs = int(options.get("num_context_programs", 4))
    random_seed = int(options.get("random_seed", 0))
    retry_times = int(options.get("retry_times", 3))
    max_context_chars = int(options.get("max_context_chars", 400_000))
    initial_program_sha256 = hashlib.sha256(settings.initial_program.encode("utf-8")).hexdigest()
    checkpoint_config = {
        "workflow_name": workflow_name,
        "search_name": settings.search_name,
        "candidate_budget": candidate_budget,
        "num_context_programs": num_context_programs,
        "random_seed": random_seed,
        "retry_times": retry_times,
        "max_context_chars": max_context_chars,
        "database": settings.database_options,
        "initial_program_sha256": initial_program_sha256,
    }
    checkpoint_config_sha256 = hashlib.sha256(
        json.dumps(
            checkpoint_config,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return _SessionConfig(
        workflow_name=workflow_name,
        search_name=settings.search_name,
        candidate_budget=candidate_budget,
        num_context_programs=num_context_programs,
        random_seed=random_seed,
        retry_times=retry_times,
        max_context_chars=max_context_chars,
        database_options=settings.database_options,
        initial_program=settings.initial_program,
        initial_program_path=settings.initial_program_path,
        initial_program_sha256=initial_program_sha256,
        checkpoint_config_sha256=checkpoint_config_sha256,
    )


def _validated_math_memory_settings(
    config: MemoryConfig,
    *,
    workflow_name: str,
) -> _MathMemorySettings:
    if config.adapter != "math":
        raise ValueError("MathMemory requires memory.adapter='math'")
    if config.cross_run:
        raise ValueError(
            "MathMemory does not support memory.cross_run=true; set memory.cross_run=false. "
            "Same-run checkpoints, resume, persistent evidence writes, and scratchpads "
            "remain supported."
        )
    search_name = math_search_name(workflow_name)
    options = _validated_options(config.options)
    database_options = options["database"]
    if search_name == "adaevolve":
        ada_attempts = (
            1 + int(database_options.get("max_error_retries", 2))
            if bool(database_options.get("enable_error_retry", True))
            else 1
        )
        if options.get("retry_times", 3) != ada_attempts:
            raise ValueError(
                "memory.options.retry_times must equal AdaEvolve's native total "
                f"attempt count ({ada_attempts})"
            )
    initial_program_path = Path(options["initial_program_path"])
    try:
        initial_program = initial_program_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"could not read Math initial program {initial_program_path}: {exc}"
        ) from exc
    if not initial_program.strip():
        raise ValueError("Math initial program must be non-empty")
    return _MathMemorySettings(
        search_name=search_name,
        options=options,
        database_options=database_options,
        initial_program_path=initial_program_path,
        initial_program=initial_program,
    )


def _validated_options(value: Mapping[str, object]) -> dict[str, Any]:
    options = _thaw_json(value)
    unknown = sorted(set(options) - _ROOT_OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown MathMemory options: {unknown}")
    for key, default, minimum, maximum in (
        ("candidate_budget", 10, 1, 1_000),
        ("num_context_programs", 4, 0, 64),
        ("max_context_chars", 400_000, 1_000, 2_000_000),
        ("retry_times", 3, 1, 10),
    ):
        item = options.get(key, default)
        if isinstance(item, bool) or not isinstance(item, int) or not minimum <= item <= maximum:
            raise ValueError(f"memory.options.{key} must be an int in [{minimum}, {maximum}]")
    seed = options.get("random_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("memory.options.random_seed must be an int")
    database = options.get("database", {})
    if not isinstance(database, Mapping):
        raise ValueError("memory.options.database must be a mapping")
    options["database"] = dict(database)
    initial_program_path = options.get("initial_program_path")
    if not isinstance(initial_program_path, str) or not initial_program_path.strip():
        raise ValueError("memory.options.initial_program_path must be a non-empty path")
    return options


__all__ = [
    "_CIRCLE_PACKING_SYSTEM_PROMPT",
    "_INITIAL_PROGRAM_STEP_ID",
    "_OPTIMIZER_ROLE_ID",
    "_MathMemorySettings",
    "_SearchState",
    "_SessionConfig",
    "_build_session_config",
    "_facade_override",
    "_load_skydiscover_prompt_builder",
    "_validated_math_memory_settings",
    "_validated_options",
    "math_search_name",
    "validate_math_memory_composition",
]
