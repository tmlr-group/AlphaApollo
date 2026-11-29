# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pure preparation and scheduling of profile-resolved robot Episodes.

Workflows adapt loaded dataset rows into :class:`PreparedRobotRow`, assemble an
:class:`EvaluationPlanRequest`, and call :func:`build_episode_plan`.  This
module performs no I/O, starts no resource, and imports no Workflow record.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from alphacore.environments.robotics.schemas import RobotAction, RobotTask

from alphaapollo.domains.robotics.planning.controller import EpisodeSpec
from alphaapollo.domains.robotics.planning.profile import (
    PROFILE_OWNED_OPTION_KEYS,
    RobotEvaluationProfile,
    evaluation_profile_digest,
)
from alphaapollo.reasoning._immutable import _freeze_json_mapping
from alphaapollo.records._json import _thaw_json

__all__ = [
    "EpisodePlanningError",
    "EvaluationCoverage",
    "EvaluationPlanRequest",
    "PlanConfigurationError",
    "PreparedRobotRow",
    "PreparedRobotRowError",
    "RobotTaskValidator",
    "build_episode_plan",
]


RobotTaskValidator: TypeAlias = Callable[[RobotTask], None]
TaskSelection: TypeAlias = Literal["all"] | tuple[str, ...]
RolloutSelection: TypeAlias = Literal["all"] | tuple[int, ...]


class EpisodePlanningError(ValueError):
    """Base class for failures before an Episode can be executed."""


class PlanConfigurationError(EpisodePlanningError):
    """The requested Profile coverage cannot form a valid Episode plan."""


class PreparedRobotRowError(EpisodePlanningError):
    """Prepared task rows cannot be interpreted as the requested Profile."""


def _non_empty_string(value: object, *, where: str, error: type[EpisodePlanningError]) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error(f"{where} must be a non-empty string")
    return value


def _string_tuple(value: object, *, where: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise PlanConfigurationError(f"{where} must be a list of strings")
    result = tuple(value)
    for item in result:
        _non_empty_string(item, where=where, error=PlanConfigurationError)
    return result  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class EvaluationCoverage:
    """Ordered Suite, Task, and rollout selection for one evaluation."""

    suites: tuple[str, ...]
    tasks: TaskSelection = "all"
    rollouts: RolloutSelection = "all"

    def __post_init__(self) -> None:
        suites = _string_tuple(self.suites, where="execution.coverage.suites")
        if not suites or len(set(suites)) != len(suites):
            raise PlanConfigurationError("execution.coverage.suites must be non-empty and unique")
        object.__setattr__(self, "suites", suites)

        if self.tasks != "all":
            tasks = _string_tuple(self.tasks, where="execution.coverage.tasks")
            if not tasks or len(set(tasks)) != len(tasks):
                raise PlanConfigurationError(
                    "execution.coverage.tasks must be 'all' or a non-empty unique list"
                )
            object.__setattr__(self, "tasks", tasks)

        if self.rollouts == "all":
            return
        if not isinstance(self.rollouts, (tuple, list)):
            raise PlanConfigurationError(
                "execution.coverage.rollouts must be 'all' or a non-empty unique list "
                "of non-negative integers"
            )
        rollouts = tuple(self.rollouts)
        if (
            not rollouts
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in rollouts
            )
            or len(set(rollouts)) != len(rollouts)
        ):
            raise PlanConfigurationError(
                "execution.coverage.rollouts must be 'all' or a non-empty unique list "
                "of non-negative integers"
            )
        object.__setattr__(self, "rollouts", rollouts)


@dataclass(frozen=True, slots=True)
class PreparedRobotRow:
    """One prepared Initial State or benchmark scenario consumed by planning.

    LIBERO rows identify fixed initial states. RoboCasa rows identify tasks;
    consecutive resets of one task environment sample their episode scenes.
    """

    input_id: str
    problem: str
    instruction: str
    benchmark: str
    environment_version: str
    backend_metadata: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        for name in (
            "input_id",
            "problem",
            "instruction",
            "benchmark",
            "environment_version",
        ):
            _non_empty_string(
                getattr(self, name),
                where=f"prepared robotics row.{name}",
                error=PreparedRobotRowError,
            )
        try:
            metadata = _freeze_json_mapping(
                self.backend_metadata,
                where="prepared robotics row.backend_metadata",
            )
        except (TypeError, ValueError) as exc:
            raise PreparedRobotRowError(str(exc)) from exc
        object.__setattr__(self, "backend_metadata", metadata)

    @classmethod
    def from_task_payload(
        cls,
        *,
        input_id: str,
        problem: str,
        task_payload: Mapping[str, Any],
        row_index: int,
    ) -> PreparedRobotRow:
        """Project one loaded private payload onto the explicit Reasoning DTO."""

        if isinstance(row_index, bool) or not isinstance(row_index, int) or row_index < 0:
            raise PreparedRobotRowError("row_index must be a non-negative int")
        if not isinstance(task_payload, Mapping):
            raise PreparedRobotRowError(
                f"prepared robotics row {row_index} task_payload must be a mapping"
            )
        required = ("instruction", "benchmark", "environment_version", "backend_metadata")
        for name in required:
            if name not in task_payload:
                raise PreparedRobotRowError(
                    f"prepared robotics row {row_index} is missing task payload field {name!r}"
                )
        metadata = task_payload["backend_metadata"]
        if not isinstance(metadata, Mapping):
            raise PreparedRobotRowError(
                f"prepared robotics row {row_index} backend_metadata must be a mapping"
            )
        try:
            return cls(
                input_id=input_id,
                problem=problem,
                instruction=task_payload["instruction"],  # type: ignore[arg-type]
                benchmark=task_payload["benchmark"],  # type: ignore[arg-type]
                environment_version=task_payload["environment_version"],  # type: ignore[arg-type]
                backend_metadata=metadata,
            )
        except PreparedRobotRowError as exc:
            raise PreparedRobotRowError(
                f"invalid prepared robotics row {row_index}: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationPlanRequest:
    """All immutable values and pure validation needed to schedule Episodes."""

    run_id: str
    requested_scope: Literal["diagnostic", "formal"]
    profile: RobotEvaluationProfile
    coverage: EvaluationCoverage
    rows: tuple[PreparedRobotRow, ...] | Sequence[PreparedRobotRow]
    driver_identity: str
    run_manifest_digest: str = "0" * 64
    formal_execution: bool = False
    task_validator: RobotTaskValidator | None = field(default=None, repr=False, compare=False)
    robodojo_resume_layout_cursor: int | None = None

    def __post_init__(self) -> None:
        _non_empty_string(
            self.run_id,
            where="evaluation plan run_id",
            error=PlanConfigurationError,
        )
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise PlanConfigurationError(
                "evaluation plan requested_scope must be 'diagnostic' or 'formal'"
            )
        if not isinstance(self.profile, RobotEvaluationProfile):
            raise PlanConfigurationError("evaluation plan profile must be a RobotEvaluationProfile")
        if not isinstance(self.coverage, EvaluationCoverage):
            raise PlanConfigurationError("evaluation plan coverage must be an EvaluationCoverage")
        if isinstance(self.rows, (str, bytes, bytearray)) or not isinstance(self.rows, Sequence):
            raise PlanConfigurationError(
                "evaluation plan rows must be a sequence of PreparedRobotRow values"
            )
        rows = tuple(self.rows)
        if any(not isinstance(row, PreparedRobotRow) for row in rows):
            raise PlanConfigurationError(
                "evaluation plan rows must contain PreparedRobotRow values"
            )
        object.__setattr__(self, "rows", rows)
        _non_empty_string(
            self.driver_identity,
            where="evaluation plan driver_identity",
            error=PlanConfigurationError,
        )
        if (
            not isinstance(self.run_manifest_digest, str)
            or len(self.run_manifest_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.run_manifest_digest)
        ):
            raise PlanConfigurationError(
                "evaluation plan run_manifest_digest must be a lowercase SHA-256 digest"
            )
        if not isinstance(self.formal_execution, bool):
            raise PlanConfigurationError("evaluation plan formal_execution must be a bool")
        if self.task_validator is not None and not callable(self.task_validator):
            raise PlanConfigurationError("evaluation plan task_validator must be callable or None")


@dataclass(frozen=True, slots=True)
class _PreparedEpisode:
    """Resolved simulator inputs for one sample, independent of task aggregation."""

    task: RobotTask
    initial_state_index: int
    reset_seed: int
    policy_horizon: int


@dataclass(frozen=True, slots=True)
class _PreparedRobotTask:
    suite: str
    task_uid: str
    task_index: int
    task_name: str
    samples: tuple[_PreparedEpisode, ...]


_ROBOCASA_LEGACY_FIELDS = frozenset(
    {
        "scenario_index",
        "scenario_generator_seed",
        "layout_id",
        "style_id",
        "obj_instance_split",
    }
)


def _parse_row_identity(
    request: EvaluationPlanRequest,
    row: PreparedRobotRow,
    row_index: int,
) -> tuple[str, int, str, int] | None:
    """Validate row header and extract ``(suite, task_index, task_name, initial_state_index)``.

    Returns ``None`` when the row belongs to a valid suite outside requested coverage.
    """
    profile = request.profile
    if row.instruction != row.problem:
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} public problem does not match its "
            "private task instruction"
        )
    if row.benchmark != profile.benchmark:
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} benchmark {row.benchmark!r} does not "
            f"match Profile benchmark {profile.benchmark!r}"
        )

    metadata = row.backend_metadata
    source_revision = metadata.get("source_revision")
    if source_revision != profile.benchmark_revision:
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} source_revision {source_revision!r} "
            "does not match Profile benchmark_revision "
            f"{profile.benchmark_revision!r}"
        )
    task_order_index = metadata.get("task_order_index")
    if request.requested_scope == "formal" and (
        isinstance(task_order_index, bool)
        or not isinstance(task_order_index, int)
        or task_order_index != profile.task_order_index
    ):
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} task_order_index "
            f"{task_order_index!r} does not match Profile task_order_index "
            f"{profile.task_order_index}"
        )
    suite = metadata.get("suite")
    task_index = metadata.get("task_index")
    task_name = metadata.get("task_name")
    sample_index_key = "initial_state_index"
    task_stream = profile.initial_state_selection == "task_stream"
    initial_state_index = 0 if task_stream else metadata.get(sample_index_key)
    if not isinstance(suite, str) or not suite:
        raise PreparedRobotRowError(f"prepared robotics row {row_index} has invalid suite")
    # A prepared dataset can cover more suites than this evaluation.
    # Resolve suite-specific Profile budgets only for requested coverage;
    # build_episode_plan already checks that coverage belongs to the Profile.
    if suite not in request.coverage.suites:
        return None
    if isinstance(task_index, bool) or not isinstance(task_index, int) or task_index < 0:
        raise PreparedRobotRowError(f"prepared robotics row {row_index} has invalid task_index")
    if not isinstance(task_name, str) or not task_name:
        raise PreparedRobotRowError(f"prepared robotics row {row_index} has invalid task_name")
    if (
        isinstance(initial_state_index, bool)
        or not isinstance(initial_state_index, int)
        or initial_state_index < 0
    ):
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} has invalid {sample_index_key}; "
            "rebuild prepared data if it predates this planning contract"
        )
    return suite, task_index, task_name, initial_state_index


def _validate_task_stream_metadata(
    request: EvaluationPlanRequest,
    metadata: Mapping[str, Any],
    *,
    suite: str,
    default_horizon: int,
) -> int:
    """Validate OpenPI task-stream row metadata and return the resolved policy horizon."""
    profile = request.profile
    legacy_fields = {"initial_state_index", "simulator_seed"}.intersection(metadata)
    if profile.benchmark == "robocasa":
        legacy_fields.update(_ROBOCASA_LEGACY_FIELDS.intersection(metadata))
    if legacy_fields:
        raise PreparedRobotRowError(
            f"{profile.benchmark} OpenPI task rows cannot contain "
            f"{sorted(legacy_fields)}; "
            "regenerate legacy prepared scenarios"
        )
    if metadata.get("protocol") != "openpi":
        raise PreparedRobotRowError(f"{profile.benchmark} task rows require protocol=openpi")

    policy_horizon = default_horizon
    if profile.benchmark in {"libero", "liberopro"}:
        initial_state_count = metadata.get("initial_state_count")
        if type(initial_state_count) is not int or initial_state_count < profile.rollouts_per_task:
            raise PreparedRobotRowError(
                f"{profile.benchmark} initial_state_count must cover all Profile rollouts"
            )
    elif profile.benchmark == "robocasa":
        extra = metadata.get("extra_episode_steps", 0)
        if type(extra) is not int or extra < 0:
            raise PreparedRobotRowError("RoboCasa extra_episode_steps must be nonnegative")
        if request.requested_scope == "formal" and extra:
            raise PreparedRobotRowError("formal RoboCasa evaluation requires official horizons")
        policy_horizon = metadata.get("max_episode_steps")
        if (
            type(policy_horizon) is not int
            or not 0 < policy_horizon <= profile.suite(suite).policy_horizon
        ):
            raise PreparedRobotRowError(
                "RoboCasa max_episode_steps must be positive and within the Profile suite ceiling"
            )
        if request.requested_scope == "formal" and metadata.get("split") != "pretrain":
            raise PreparedRobotRowError("formal RoboCasa evaluation requires the pretrain split")
    return policy_horizon


def _resolve_row_metadata_and_horizon(
    request: EvaluationPlanRequest,
    metadata: Mapping[str, Any],
    *,
    suite: str,
    initial_state_index: int,
    row_index: int,
) -> tuple[dict[str, Any], int]:
    """Thaw backend metadata, enforce benchmark horizon rules, and reject Profile-owned keys."""
    profile = request.profile
    task_stream = profile.initial_state_selection == "task_stream"
    # Prepared rows freeze JSON arrays into tuples; RobotTask needs their
    # original JSON shape, including CALVIN's instruction sequences.
    semantic_metadata = _thaw_json(metadata)
    policy_horizon = profile.suite(suite).policy_horizon
    if task_stream:
        policy_horizon = _validate_task_stream_metadata(
            request, metadata, suite=suite, default_horizon=policy_horizon
        )
    else:
        semantic_metadata.pop("initial_state_index", None)

    if profile.benchmark == "vlabench":
        policy_horizon = metadata.get("max_episode_steps")
        if (
            type(policy_horizon) is not int
            or not 0 < policy_horizon <= profile.suite(suite).policy_horizon
        ):
            raise PreparedRobotRowError(
                "VLABench horizon must be positive and within the Profile suite ceiling"
            )
    if profile.benchmark == "robodojo":
        case = metadata.get("case")
        if not isinstance(case, Mapping) or type(metadata.get("max_episode_steps")) is not int:
            raise PreparedRobotRowError("RoboDojo requires a case and native horizon")
        if (
            case.get("eval_seed") != profile.simulator_seed
            or case.get("rollout_index") != initial_state_index
        ):
            raise PreparedRobotRowError(
                "RoboDojo prepared layout group/rollout disagrees with Profile"
            )
        if (
            metadata.get("extra_episode_steps", 0)
            and metadata["max_episode_steps"] > policy_horizon
        ):
            raise PreparedRobotRowError(
                "RoboDojo extended horizon exceeds the Profile suite ceiling"
            )
        policy_horizon = min(policy_horizon, metadata["max_episode_steps"])

    # Formal planning validates task_order_index against the Profile, while
    # the LIBERO Backend still needs the prepared copy to resolve its Task.
    allowed_profile_keys = (
        {"task_order_index", "max_episode_steps"}
        if (task_stream and profile.benchmark == "robocasa")
        or profile.benchmark in {"robodojo", "vlabench"}
        else {"task_order_index"}
    )
    profile_owned = sorted(
        PROFILE_OWNED_OPTION_KEYS.difference(allowed_profile_keys).intersection(semantic_metadata)
    )
    if profile_owned:
        raise PreparedRobotRowError(
            f"prepared robotics row {row_index} backend_metadata contains "
            f"Profile-owned field(s) {profile_owned}"
        )
    return semantic_metadata, policy_horizon


def _build_validated_task(
    request: EvaluationPlanRequest,
    row: PreparedRobotRow,
    semantic_metadata: dict[str, Any],
    *,
    row_index: int,
) -> RobotTask:
    """Construct a ``RobotTask`` from a prepared row and run any optional validator."""
    try:
        task = RobotTask(
            task_id=row.input_id,
            benchmark=row.benchmark,
            instruction=row.instruction,
            environment_version=row.environment_version,
            backend_metadata=semantic_metadata,
        )
        if request.task_validator is not None:
            request.task_validator(task)
    except (TypeError, ValueError) as exc:
        raise PreparedRobotRowError(f"invalid prepared robotics row {row_index}: {exc}") from exc
    return task


def _task_metadata_signature(
    row: PreparedRobotRow,
    semantic_metadata: Mapping[str, Any],
    *,
    benchmark: str,
    policy_horizon: int,
) -> str:
    """Return a canonical JSON digest for cross-checking rows belonging to one Task."""
    signature_metadata = dict(semantic_metadata)
    if benchmark == "robodojo":
        # Cases 3..5 of three tasks use their native random variant. The
        # per-case payload remains intact in RobotTask and the schedule.
        for field_name in ("case", "native_task"):
            signature_metadata.pop(field_name, None)
    return json.dumps(
        {
            "instruction": row.instruction,
            "benchmark": row.benchmark,
            "environment_version": row.environment_version,
            "backend_metadata": signature_metadata,
            "policy_horizon": policy_horizon,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _finalize_prepared_tasks(
    groups: Mapping[tuple[str, int, str], Mapping[int, _PreparedEpisode]],
) -> tuple[_PreparedRobotTask, ...]:
    """Verify contiguous zero-based state indexes per task and assemble immutable groups."""
    tasks: list[_PreparedRobotTask] = []
    for (suite, task_index, task_name), states in groups.items():
        indexes = sorted(states)
        if indexes != list(range(len(indexes))):
            raise PreparedRobotRowError(
                f"Initial State indexes for {suite}/{task_index} must be contiguous from zero"
            )
        tasks.append(
            _PreparedRobotTask(
                suite=suite,
                task_uid=f"{suite}:{task_index}:{task_name}",
                task_index=task_index,
                task_name=task_name,
                samples=tuple(states[index] for index in indexes),
            )
        )
    return tuple(tasks)


def _group_prepared_tasks(request: EvaluationPlanRequest) -> tuple[_PreparedRobotTask, ...]:
    profile = request.profile
    groups: dict[tuple[str, int, str], dict[int, _PreparedEpisode]] = defaultdict(dict)
    task_signatures: dict[tuple[str, int, str], str] = {}
    task_names_by_index: dict[tuple[str, int], str] = {}

    for row_index, row in enumerate(request.rows):
        identity = _parse_row_identity(request, row, row_index)
        if identity is None:
            continue
        suite, task_index, task_name, initial_state_index = identity
        previous_name = task_names_by_index.setdefault((suite, task_index), task_name)
        if previous_name != task_name:
            raise PreparedRobotRowError(
                f"prepared rows disagree on Task name for {suite}/{task_index}: "
                f"{previous_name!r} vs {task_name!r}"
            )
        key = (suite, task_index, task_name)
        metadata = row.backend_metadata
        semantic_metadata, policy_horizon = _resolve_row_metadata_and_horizon(
            request,
            metadata,
            suite=suite,
            initial_state_index=initial_state_index,
            row_index=row_index,
        )
        task = _build_validated_task(request, row, semantic_metadata, row_index=row_index)
        signature = _task_metadata_signature(
            row,
            semantic_metadata,
            benchmark=profile.benchmark,
            policy_horizon=policy_horizon,
        )
        if task_signatures.setdefault(key, signature) != signature:
            raise PreparedRobotRowError(
                f"prepared Initial States disagree on Task metadata for {suite}/{task_index}"
            )
        if initial_state_index in groups[key]:
            raise PreparedRobotRowError(
                f"duplicate Initial State {initial_state_index} for {suite}/{task_index}"
            )
        groups[key][initial_state_index] = _PreparedEpisode(
            task=task,
            initial_state_index=(
                metadata["case"]["layout_id"]
                if profile.benchmark == "robodojo"
                else initial_state_index
            ),
            reset_seed=profile.simulator_seed,
            policy_horizon=policy_horizon,
        )

    return _finalize_prepared_tasks(groups)


def _select_tasks(
    request: EvaluationPlanRequest,
    tasks: Sequence[_PreparedRobotTask],
) -> dict[str, list[_PreparedRobotTask]]:
    profile = request.profile
    coverage = request.coverage
    requested_suites = set(coverage.suites)

    selected_tasks = None if coverage.tasks == "all" else set(coverage.tasks)
    if selected_tasks is not None:
        selectable_task_uids = {task.task_uid for task in tasks if task.suite in requested_suites}
        missing = sorted(selected_tasks - selectable_task_uids)
        if missing:
            raise PlanConfigurationError(
                "coverage selects Task UIDs that are unknown or outside the requested Suites: "
                f"{missing}"
            )

    by_suite: dict[str, list[_PreparedRobotTask]] = defaultdict(list)
    for task in tasks:
        if task.suite in requested_suites and (
            selected_tasks is None or task.task_uid in selected_tasks
        ):
            by_suite[task.suite].append(task)
    empty_suites = sorted(suite for suite in requested_suites if not by_suite.get(suite))
    if empty_suites:
        raise PlanConfigurationError(
            f"robotics evaluation coverage selects Suites with no prepared Tasks: {empty_suites}"
        )

    if request.requested_scope == "formal":
        for suite_name in profile.formal_suite_names:
            expected = list(range(profile.suite(suite_name).task_count))
            actual = sorted(task.task_index for task in by_suite.get(suite_name, ()))
            if actual != expected:
                raise PlanConfigurationError(
                    f"formal robotics evaluation requires every Profile Task in {suite_name}; "
                    f"expected indexes {expected}, got {actual}"
                )
    return by_suite


def _validate_plan_suite_coverage(request: EvaluationPlanRequest) -> None:
    if (
        request.requested_scope == "formal"
        and request.coverage.suites != request.profile.formal_suite_names
    ):
        raise PlanConfigurationError(
            "formal robotics evaluation requires exactly the Profile's formal Suites in "
            f"canonical order; expected {request.profile.formal_suite_names}, "
            f"got {request.coverage.suites}"
        )
    unknown_suites = sorted(set(request.coverage.suites) - set(request.profile.suite_names))
    if unknown_suites:
        raise PlanConfigurationError(
            f"coverage selects Suites absent from the Profile: {unknown_suites}"
        )


def _resolve_selected_rollouts(request: EvaluationPlanRequest) -> set[int] | None:
    profile = request.profile
    coverage = request.coverage
    selected_rollouts = None if coverage.rollouts == "all" else set(coverage.rollouts)
    if selected_rollouts is not None:
        invalid_rollouts = sorted(
            index for index in selected_rollouts if index >= profile.rollouts_per_task
        )
        if invalid_rollouts:
            raise PlanConfigurationError(
                "coverage selects rollout indexes outside the Profile's rollouts_per_task: "
                f"{invalid_rollouts}"
            )
    if profile.initial_state_selection == "task_stream":
        start = profile.task_stream_start
        if start and selected_rollouts is None:
            raise PlanConfigurationError("task_stream_start requires explicit rollout coverage")
        if selected_rollouts is not None and sorted(selected_rollouts) != list(
            range(start, start + len(selected_rollouts))
        ):
            raise PlanConfigurationError(
                "task_stream rollouts must be a contiguous prefix starting at zero"
                if start == 0
                else "task_stream rollouts must be contiguous from the declared task_stream_start"
            )
    return selected_rollouts


def _build_episode_spec(
    request: EvaluationPlanRequest,
    *,
    profile_digest: str,
    settling_action: RobotAction,
    suite_name: str,
    formal_suite: bool,
    task: _PreparedRobotTask,
    rollout_index: int,
    sample: _PreparedEpisode,
) -> EpisodeSpec:
    profile = request.profile
    return EpisodeSpec(
        episode_id=f"{request.run_id}:{suite_name}:{task.task_index:03d}:{rollout_index:03d}",
        profile_id=profile.profile_id,
        profile_digest=profile_digest,
        suite=suite_name,
        task_uid=task.task_uid,
        task_index=task.task_index,
        rollout_index=rollout_index,
        initial_state_index=(
            rollout_index
            if profile.initial_state_selection == "task_stream"
            else sample.initial_state_index
        ),
        reset_seed=sample.reset_seed,
        simulator_seed_scope=profile.simulator_seed_scope,
        settling_action=settling_action,
        settling_steps=profile.settling_steps,
        prediction_horizon=profile.prediction_horizon,
        replan_steps=profile.replan_steps,
        policy_horizon=sample.policy_horizon,
        episode_timeout_s=profile.episode_timeout_s,
        episode_timeout_excludes_model_calls=profile.episode_timeout_excludes_model_calls,
        requested_scope=request.requested_scope,
        formal_scope=(
            formal_suite and request.formal_execution and request.requested_scope == "formal"
        ),
        run_manifest_digest=request.run_manifest_digest,
        driver_identity=request.driver_identity,
        task=sample.task,
    )


def _schedule_episodes(
    request: EvaluationPlanRequest,
    by_suite: Mapping[str, Sequence[_PreparedRobotTask]],
    selected_rollouts: set[int] | None,
) -> list[EpisodeSpec]:
    profile = request.profile
    profile_digest = evaluation_profile_digest(profile)
    settling_action = RobotAction(
        kind="continuous",
        arguments={"values": list(profile.settling_action)},
        provenance={"evaluation_profile_id": profile.profile_id},
    )
    requested_suites = set(request.coverage.suites)
    episodes: list[EpisodeSpec] = []
    for suite_name in profile.suite_names:
        if suite_name not in requested_suites:
            continue
        suite_profile = profile.suite(suite_name)
        for task in sorted(by_suite.get(suite_name, ()), key=lambda value: value.task_index):
            if task.task_index >= suite_profile.task_count:
                raise PreparedRobotRowError(
                    f"Task index {task.task_index} exceeds Profile task_count for {suite_name}"
                )
            if (
                profile.initial_state_selection in {"rollout_index"}
                and len(task.samples) < profile.rollouts_per_task
            ):
                raise PreparedRobotRowError(
                    f"{task.task_uid} has {len(task.samples)} Initial States or scenarios; "
                    f"Profile requires {profile.rollouts_per_task}"
                )
            for rollout_index in range(profile.rollouts_per_task):
                if selected_rollouts is not None and rollout_index not in selected_rollouts:
                    continue
                state_index = (
                    rollout_index
                    if profile.initial_state_selection in {"rollout_index"}
                    else rollout_index % len(task.samples)
                )
                episodes.append(
                    _build_episode_spec(
                        request,
                        profile_digest=profile_digest,
                        settling_action=settling_action,
                        suite_name=suite_name,
                        formal_suite=suite_profile.formal_score,
                        task=task,
                        rollout_index=rollout_index,
                        sample=task.samples[state_index],
                    )
                )
    if not episodes:
        raise PlanConfigurationError("robotics evaluation coverage schedules no Episodes")
    return episodes


def _validate_robodojo_schedule(
    request: EvaluationPlanRequest, episodes: Sequence[EpisodeSpec]
) -> None:
    resume_cursor = request.robodojo_resume_layout_cursor
    if resume_cursor is not None and (request.requested_scope != "diagnostic" or resume_cursor < 0):
        raise PlanConfigurationError(
            "RoboDojo resume requires diagnostic scope and a nonnegative cursor"
        )
    next_layout: dict[tuple[Any, Any], int] = {}
    previous_task: tuple[Any, Any] | None = None
    for episode in episodes:
        case = episode.task.backend_metadata["case"]
        task_key = (case["runtime_task"], case["eval_seed"])
        first_layout = 0
        if resume_cursor is not None and task_key not in next_layout:
            first_layout = case["layout_id"]
            if first_layout > resume_cursor:
                raise PlanConfigurationError("RoboDojo resume cursor precedes selected rollout")
        if (task_key != previous_task and task_key in next_layout) or case[
            "layout_id"
        ] != next_layout.get(task_key, first_layout):
            raise PlanConfigurationError(
                "RoboDojo task streams require contiguous layouts from zero, "
                "without returning to an earlier task"
            )
        next_layout[task_key] = case["layout_id"] + 1
        previous_task = task_key


def build_episode_plan(request: EvaluationPlanRequest) -> tuple[EpisodeSpec, ...]:
    """Validate prepared rows and schedule deterministic ``EpisodeSpec`` values."""

    if not isinstance(request, EvaluationPlanRequest):
        raise TypeError("request must be an EvaluationPlanRequest")
    _validate_plan_suite_coverage(request)
    tasks = _group_prepared_tasks(request)
    by_suite = _select_tasks(request, tasks)
    selected_rollouts = _resolve_selected_rollouts(request)
    episodes = _schedule_episodes(request, by_suite, selected_rollouts)
    if request.profile.benchmark == "robodojo":
        _validate_robodojo_schedule(request, episodes)
    return tuple(episodes)
