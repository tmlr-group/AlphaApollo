"""Robotics application configuration, independent of ordinary Workflow runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from alphaapollo.domains.robotics.planning.profile import (
    ProfileError,
    RobotEvaluationProfile,
    RobotSuiteProfile,
    validate_reserved_robot_evaluation_profile,
)
from alphaapollo.domains.robotics.planning.profile import (
    evaluation_profile_digest as _reasoning_evaluation_profile_digest,
)
from alphaapollo.domains.robotics.planning.profile import (
    is_canonical_robot_evaluation_profile as _is_canonical_robot_evaluation_profile,
)
from alphaapollo.workflows.config import (
    ConfigError,
    DatasetConfig,
    MemoryConfig,
    OutputConfig,
    ResourceConfig,
    WorkflowConfig,
    _mapping,
    _parse_dataset,
    _parse_memory,
    _parse_output,
    _parse_resource,
    _parse_resources,
    _raw_int,
    _raw_string,
    _raw_string_tuple,
    _reject_in_loop_grading,
    _reject_unknown,
    _require_keys,
    _require_non_empty_string,
    _require_positive_int,
    _resolve_path,
    _resource_mapping,
    _sequence,
    _string_tuple,
    compose_config_mapping,
    load_workflow_config,
    parse_workflow_config,
)

ROBOTICS_CONFIG_VERSION = 2
_ROBOTICS_EXECUTION_SCOPES = frozenset({"diagnostic", "formal"})
_CANONICAL_ROBOT_EVALUATION_PROFILE_RESOURCES = MappingProxyType(
    {
        "openpi_pi05_libero_v1": ("domains/robotics/profiles/libero/openpi_pi05_v1.yaml"),
        "liberopro_native_v1": ("domains/robotics/profiles/liberopro_native_v1.yaml"),
        "libero_lifelong_v1": ("domains/robotics/profiles/libero/libero_lifelong_v1.yaml"),
        "robocasa365_v1": ("domains/robotics/profiles/robocasa/robocasa365_v1.yaml"),
        "robodojo_panel60_v1": ("domains/robotics/profiles/robodojo/panel60_v1.yaml"),
        "robodojo_official_v1": ("domains/robotics/profiles/robodojo/official_v1.yaml"),
        "robopaint_standard_v1": ("domains/robotics/profiles/robopaint/standard_v1.yaml"),
        "vlabench_track1_openpi_v1": ("domains/robotics/profiles/vlabench/track1_openpi_v1.yaml"),
    }
)


class RobotSuiteProfileConfig(RobotSuiteProfile):
    """Workflow boundary name for the Reasoning-owned Suite profile."""

    __slots__ = ()

    def __post_init__(self) -> None:
        try:
            super().__post_init__()
        except ProfileError as exc:
            raise ConfigError(str(exc)) from exc


class RobotEvaluationProfileConfig(RobotEvaluationProfile):
    """Workflow boundary name for the Reasoning-owned evaluation Profile."""

    __slots__ = ()

    def __post_init__(self) -> None:
        try:
            super().__post_init__()
        except ProfileError as exc:
            raise ConfigError(str(exc)) from exc
        if any(not isinstance(item, RobotSuiteProfileConfig) for item in self.suites):
            raise ConfigError(
                "evaluation_profile.suites must contain RobotSuiteProfileConfig values"
            )

    def suite(self, name: str) -> RobotSuiteProfileConfig:
        try:
            suite = super().suite(name)
        except ProfileError as exc:
            raise ConfigError(str(exc)) from exc
        if not isinstance(suite, RobotSuiteProfileConfig):  # protected by __post_init__
            raise ConfigError(
                "evaluation_profile.suites must contain RobotSuiteProfileConfig values"
            )
        return suite


@dataclass(frozen=True, slots=True)
class CoverageConfig:
    """Ordered Suite and Task selection for a robotics evaluation run."""

    suites: tuple[str, ...]
    tasks: str | tuple[str, ...] = "all"
    rollouts: str | tuple[int, ...] = "all"

    def __post_init__(self) -> None:
        suites = _string_tuple(self.suites, where="execution.coverage.suites")
        if not suites or len(set(suites)) != len(suites):
            raise ConfigError("execution.coverage.suites must be non-empty and unique")
        object.__setattr__(self, "suites", suites)
        if self.tasks != "all":
            tasks = _string_tuple(self.tasks, where="execution.coverage.tasks")
            if not tasks or len(set(tasks)) != len(tasks):
                raise ConfigError(
                    "execution.coverage.tasks must be 'all' or a non-empty unique list"
                )
            object.__setattr__(self, "tasks", tasks)

        if self.rollouts == "all":
            return
        if not isinstance(self.rollouts, (tuple, list)):
            raise ConfigError(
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
            raise ConfigError(
                "execution.coverage.rollouts must be 'all' or a non-empty unique list "
                "of non-negative integers"
            )
        object.__setattr__(self, "rollouts", rollouts)


def parse_robot_evaluation_profile(value: Any) -> RobotEvaluationProfileConfig:
    """Parse a Profile and enforce the packaged authority of reserved IDs."""

    profile = _parse_robot_evaluation_profile_record(value)
    _validate_reserved_robot_evaluation_profile(profile)
    return profile


def _parse_robot_evaluation_profile_record(value: Any) -> RobotEvaluationProfileConfig:
    where = "run.evaluation_profile"
    raw = _mapping(value, where)
    allowed = {
        "profile_id",
        "authority_revision",
        "benchmark",
        "benchmark_revision",
        "task_order_index",
        "task_stream_start",
        "episode_timeout_s",
        "episode_timeout_excludes_model_calls",
        "rollouts_per_task",
        "numpy_seed",
        "simulator_seed",
        "simulator_seed_scope",
        "camera_height",
        "camera_width",
        "settling_action",
        "settling_steps",
        "prediction_horizon",
        "replan_steps",
        "invalid_episode_retries",
        "initial_state_selection",
        "suites",
        "success_metric",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(
        raw,
        allowed
        - {
            "task_order_index",
            "task_stream_start",
            "episode_timeout_s",
            "episode_timeout_excludes_model_calls",
        },
        where,
    )
    suites_raw = _sequence(raw["suites"], f"{where}.suites")
    suites: list[RobotSuiteProfileConfig] = []
    for index, value in enumerate(suites_raw):
        suite_where = f"{where}.suites[{index}]"
        suite = _mapping(value, suite_where)
        _reject_unknown(
            suite, {"name", "task_count", "policy_horizon", "formal_score"}, suite_where
        )
        _require_keys(suite, {"name", "task_count", "policy_horizon"}, suite_where)
        suites.append(
            RobotSuiteProfileConfig(
                name=_raw_string(suite["name"], f"{suite_where}.name"),
                task_count=_raw_int(suite["task_count"], f"{suite_where}.task_count"),
                policy_horizon=_raw_int(suite["policy_horizon"], f"{suite_where}.policy_horizon"),
                formal_score=suite.get("formal_score", True),
            )
        )
    action_raw = _sequence(raw["settling_action"], f"{where}.settling_action")
    action: list[float] = []
    for index, item in enumerate(action_raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ConfigError(f"{where}.settling_action[{index}] must be numeric")
        action.append(float(item))
    return RobotEvaluationProfileConfig(
        profile_id=_raw_string(raw["profile_id"], f"{where}.profile_id"),
        authority_revision=_raw_string(raw["authority_revision"], f"{where}.authority_revision"),
        benchmark=_raw_string(raw["benchmark"], f"{where}.benchmark"),
        benchmark_revision=_raw_string(raw["benchmark_revision"], f"{where}.benchmark_revision"),
        task_order_index=_raw_int(
            raw.get("task_order_index", 0),
            f"{where}.task_order_index",
        ),
        task_stream_start=_raw_int(raw.get("task_stream_start", 0), f"{where}.task_stream_start"),
        episode_timeout_s=raw.get("episode_timeout_s"),
        episode_timeout_excludes_model_calls=raw.get("episode_timeout_excludes_model_calls", False),
        rollouts_per_task=_raw_int(raw["rollouts_per_task"], f"{where}.rollouts_per_task"),
        numpy_seed=(
            None
            if raw["numpy_seed"] is None
            else _raw_int(raw["numpy_seed"], f"{where}.numpy_seed")
        ),
        simulator_seed=_raw_int(raw["simulator_seed"], f"{where}.simulator_seed"),
        simulator_seed_scope=_raw_string(
            raw["simulator_seed_scope"], f"{where}.simulator_seed_scope"
        ),
        camera_height=_raw_int(raw["camera_height"], f"{where}.camera_height"),
        camera_width=_raw_int(raw["camera_width"], f"{where}.camera_width"),
        settling_action=tuple(action),
        settling_steps=_raw_int(raw["settling_steps"], f"{where}.settling_steps"),
        prediction_horizon=_raw_int(raw["prediction_horizon"], f"{where}.prediction_horizon"),
        replan_steps=_raw_int(raw["replan_steps"], f"{where}.replan_steps"),
        invalid_episode_retries=_raw_int(
            raw["invalid_episode_retries"], f"{where}.invalid_episode_retries"
        ),
        initial_state_selection=_raw_string(
            raw["initial_state_selection"], f"{where}.initial_state_selection"
        ),
        suites=tuple(suites),
        success_metric=_raw_string(raw["success_metric"], f"{where}.success_metric"),
    )


@cache
def _canonical_robot_evaluation_profile(profile_id: str) -> RobotEvaluationProfileConfig:
    relative_path = _CANONICAL_ROBOT_EVALUATION_PROFILE_RESOURCES[profile_id]
    source = resources.files("alphaapollo.configs").joinpath(relative_path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - broken package installation
        raise ConfigError(f"could not read packaged evaluation profile {source}: {exc}") from exc
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - packaging/install failure
        raise ConfigError("PyYAML is required to load packaged evaluation profiles") from exc
    try:
        raw = yaml.safe_load(text)
    except Exception as exc:  # pragma: no cover - broken package installation
        raise ConfigError(f"could not parse packaged evaluation profile {source}: {exc}") from exc
    if not isinstance(raw, Mapping):  # pragma: no cover - broken package installation
        raise ConfigError(f"packaged evaluation profile {source} must contain a mapping")
    profile = _parse_robot_evaluation_profile_record(raw)
    if profile.profile_id != profile_id:  # pragma: no cover - broken package installation
        raise ConfigError(
            f"packaged evaluation profile {source} declares profile_id "
            f"{profile.profile_id!r}, expected {profile_id!r}"
        )
    return profile


def is_canonical_robot_evaluation_profile(profile: RobotEvaluationProfileConfig) -> bool:
    """Return whether ``profile`` exactly matches a reserved packaged Profile."""

    if not isinstance(profile, RobotEvaluationProfileConfig):
        raise TypeError("profile must be a RobotEvaluationProfileConfig")
    if profile.profile_id not in _CANONICAL_ROBOT_EVALUATION_PROFILE_RESOURCES:
        return False
    return _is_canonical_robot_evaluation_profile(
        profile,
        _canonical_robot_evaluation_profile(profile.profile_id),
    )


def _validate_reserved_robot_evaluation_profile(
    profile: RobotEvaluationProfileConfig,
) -> None:
    if profile.profile_id not in _CANONICAL_ROBOT_EVALUATION_PROFILE_RESOURCES:
        return
    canonical = _canonical_robot_evaluation_profile(profile.profile_id)
    try:
        validate_reserved_robot_evaluation_profile(profile, canonical)
    except ProfileError as exc:
        raise ConfigError(str(exc)) from exc


def evaluation_profile_digest(profile: RobotEvaluationProfileConfig) -> str:
    """Return the full stable SHA-256 identity of benchmark semantics."""

    if not isinstance(profile, RobotEvaluationProfileConfig):
        raise TypeError("profile must be a RobotEvaluationProfileConfig")
    return _reasoning_evaluation_profile_digest(profile)


@dataclass(frozen=True, slots=True)
class RoboticsExecutionConfig:
    """Controller scheduling; model and physical budgets live in their owners."""

    run_id: str
    coverage: CoverageConfig
    scope: str
    concurrency: int = 1
    resume: bool = False
    task_timeout_s: float | None = None
    parallel_unit: str = "task"
    worker_timeout_s: float | None = None
    episode_assignment: str = "contiguous"
    engine: str = "alphaapollo"
    harness_endpoint: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.run_id, "execution.run_id")
        if self.engine not in {"harness", "alphaapollo"}:
            raise ConfigError("execution.engine must be 'harness' or 'alphaapollo'")
        if self.harness_endpoint is not None:
            from urllib.parse import urlparse

            _require_non_empty_string(self.harness_endpoint, "execution.harness_endpoint")
            try:
                endpoint = urlparse(self.harness_endpoint)
                valid = (
                    endpoint.scheme in {"ws", "wss"} and endpoint.hostname and not endpoint.fragment
                )
                _ = endpoint.port  # Validate malformed or out-of-range ports during preflight.
            except ValueError:
                valid = False
            if not valid:
                raise ConfigError("execution.harness_endpoint must be a ws:// or wss:// URL")
            if self.engine != "harness":
                raise ConfigError("execution.harness_endpoint requires engine='harness'")
        if self.scope not in _ROBOTICS_EXECUTION_SCOPES:
            raise ConfigError("execution requires scope='diagnostic' or 'formal'")
        if not isinstance(self.coverage, CoverageConfig):
            raise ConfigError("execution.coverage must be a CoverageConfig")
        _require_positive_int(self.concurrency, "execution.concurrency")
        if not isinstance(self.resume, bool):
            raise ConfigError("execution.resume must be a bool")
        if self.parallel_unit not in {"task", "episode"}:
            raise ConfigError("execution.parallel_unit must be 'task' or 'episode'")
        if self.parallel_unit == "episode" and self.concurrency == 1:
            raise ConfigError("execution.parallel_unit='episode' requires concurrency>1")
        if self.episode_assignment not in {"contiguous", "shuffled"}:
            raise ConfigError("execution.episode_assignment must be 'contiguous' or 'shuffled'")
        if self.episode_assignment != "contiguous" and self.parallel_unit != "episode":
            raise ConfigError(
                "execution.episode_assignment='shuffled' requires parallel_unit='episode'"
            )
        for unit, field in (("task", "task_timeout_s"), ("episode", "worker_timeout_s")):
            timeout = getattr(self, field)
            if timeout is None:
                continue
            import math

            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ConfigError(f"execution.{field} must be finite and positive")
            if self.concurrency == 1:
                raise ConfigError(f"execution.{field} requires execution.concurrency>1")
            if self.parallel_unit != unit:
                raise ConfigError(f"execution.{field} requires parallel_unit='{unit}'")

    @property
    def job_timeout_s(self) -> float | None:
        return self.task_timeout_s if self.parallel_unit == "task" else self.worker_timeout_s


@dataclass(frozen=True, slots=True)
class RoboticsScoringConfig:
    """Report settings for Robotics episode measurements."""

    version: str = "v1"
    report_name: str = "report.json"
    type: str = "robotics_episode"

    def __post_init__(self) -> None:
        if self.type != "robotics_episode":
            raise ConfigError("Robotics scoring.type must be robotics_episode")
        _require_non_empty_string(self.version, "scoring.version")
        _require_non_empty_string(self.report_name, "scoring.report_name")
        if Path(self.report_name).name != self.report_name:
            raise ConfigError("scoring.report_name must be a filename, not a path")


@dataclass(frozen=True, slots=True)
class RoboticsRunConfig:
    """Independent Robotics application configuration for controller-owned episodes."""

    version: int
    workflow: WorkflowConfig | None
    dataset: DatasetConfig
    runtimes: Mapping[str, ResourceConfig]
    verifiers: Mapping[str, ResourceConfig]
    environment: ResourceConfig
    output: OutputConfig
    execution: RoboticsExecutionConfig
    scoring: RoboticsScoringConfig | None = None
    evaluation_profile: RobotEvaluationProfileConfig | None = None
    policy: ResourceConfig | None = None
    deployment: ResourceConfig | None = None
    driver: ResourceConfig | None = None
    memory: MemoryConfig | None = None

    def __post_init__(self) -> None:
        runtimes, verifiers = self._validate_core_fields()
        driver_type = self._validate_driver_and_workflow(runtimes, verifiers)
        self._validate_memory_constraints(driver_type)

    def _validate_core_fields(
        self,
    ) -> tuple[Mapping[str, ResourceConfig], Mapping[str, ResourceConfig]]:
        if self.version != ROBOTICS_CONFIG_VERSION:
            raise ConfigError(
                f"unsupported run config version {self.version!r}; "
                f"expected {ROBOTICS_CONFIG_VERSION}"
            )
        if self.workflow is not None and not isinstance(self.workflow, WorkflowConfig):
            raise ConfigError("run.workflow must resolve to a WorkflowConfig or null")
        if not isinstance(self.dataset, DatasetConfig):
            raise ConfigError("run.dataset must be a DatasetConfig")
        if not isinstance(self.environment, ResourceConfig):
            raise ConfigError("run.environment must be a ResourceConfig")
        if not isinstance(self.output, OutputConfig):
            raise ConfigError("run.output must be an OutputConfig")
        if not isinstance(self.execution, RoboticsExecutionConfig):
            raise ConfigError("run.execution must be an RoboticsExecutionConfig")
        if self.scoring is not None and not isinstance(self.scoring, RoboticsScoringConfig):
            raise ConfigError("run.scoring must be a RoboticsScoringConfig")
        if self.evaluation_profile is not None and not isinstance(
            self.evaluation_profile, RobotEvaluationProfileConfig
        ):
            raise ConfigError("run.evaluation_profile must be a RobotEvaluationProfileConfig")
        if self.evaluation_profile is not None:
            _validate_reserved_robot_evaluation_profile(self.evaluation_profile)
        for name in ("deployment", "driver", "policy"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, ResourceConfig):
                raise ConfigError(f"run.{name} must be a ResourceConfig or null")
        if self.policy is not None and self.deployment is not None:
            raise ConfigError("policy and deployment are mutually exclusive")
        if self.policy is not None and self.execution.scope != "diagnostic":
            raise ConfigError("operator-owned policy is diagnostic-only")
        if self.memory is not None and not isinstance(self.memory, MemoryConfig):
            raise ConfigError("run.memory must be a MemoryConfig")
        runtimes = _resource_mapping(self.runtimes, "runtimes")
        verifiers = _resource_mapping(self.verifiers, "verifiers")
        object.__setattr__(self, "runtimes", runtimes)
        object.__setattr__(self, "verifiers", verifiers)
        return runtimes, verifiers

    def _validate_driver_and_workflow(
        self,
        runtimes: Mapping[str, ResourceConfig],
        verifiers: Mapping[str, ResourceConfig],
    ) -> str:
        if self.workflow is None and verifiers:
            raise ConfigError("robotics_evaluation execution requires verifiers: {}")
        if self.evaluation_profile is None:
            raise ConfigError("robotics_evaluation execution requires evaluation_profile")
        if self.driver is None:
            raise ConfigError("robotics_evaluation execution requires driver")
        if self.scoring is None or self.scoring.type != "robotics_episode":
            raise ConfigError(
                "robotics_evaluation execution requires scoring.type='robotics_episode'"
            )
        driver_type = self.driver.type
        if driver_type not in {"fake", "direct", "agent", "replay"}:
            raise ConfigError(
                "robotics_evaluation driver.type must be 'fake', 'direct', 'agent', or 'replay'"
            )
        if self.workflow is not None:
            if driver_type != "agent":
                raise ConfigError("robotics_evaluation non-agent execution requires workflow: null")
            if self.workflow.ensemble is not None and self.execution.scope == "formal":
                raise ConfigError(
                    "Robotics Workflow ensemble requires diagnostic scope: its independent "
                    "attempts exceed the Profile's formal rollout schedule"
                )
            conflicts = {"runtime", "system_prompt"}.intersection(self.driver.options)
            if conflicts:
                raise ConfigError(
                    "robotics Workflow roles own runtime and prompts; remove "
                    f"driver.options fields: {sorted(conflicts)}"
                )
            _require_positive_int(self.driver.options.get("max_turns"), "driver.options.max_turns")
        if driver_type in {"fake", "direct", "replay"} and runtimes:
            raise ConfigError(f"robotics_evaluation {driver_type} driver requires runtimes: {{}}")
        if driver_type == "direct" and self.deployment is None and self.policy is None:
            raise ConfigError("direct driver requires deployment or policy")
        if self.execution.engine == "harness" and driver_type != "direct":
            raise ConfigError("execution.engine='harness' supports Direct VLA only")
        if driver_type == "fake":
            if self.deployment is not None or self.policy is not None:
                raise ConfigError("robotics_evaluation fake driver rejects deployment or policy")
        if driver_type == "replay" and self.execution.scope != "diagnostic":
            raise ConfigError("robotics_evaluation replay driver is diagnostic-only")
        if driver_type == "agent" and self.workflow is None:
            runtime = self.driver.options.get("runtime")
            _require_non_empty_string(runtime, "driver.options.runtime")
            assert isinstance(runtime, str)
            if set(runtimes) != {runtime}:
                raise ConfigError(
                    "robotics_evaluation agent driver requires runtimes to contain exactly "
                    f"driver.options.runtime {runtime!r}"
                )
        if self.workflow is not None:
            roles = {role.id: role for role in self.workflow.roles}
            for step in self.workflow.steps:
                role = roles[step.role]
                available = runtimes if step.kind == "agent" else verifiers
                resource_kind = "runtime" if step.kind == "agent" else "verifier"
                if role.target not in available:
                    raise ConfigError(
                        f"step {step.id!r} role {role.id!r} targets unknown {resource_kind} "
                        f"{role.target!r}"
                    )
        return driver_type

    def _validate_memory_constraints(self, driver_type: str) -> None:
        if self.memory is None:
            return
        # Memory reaches the episode loop through the agent driver's
        # runner. Under any other driver there is no agent prompt to
        # recall into, and accepting the block would read as honored
        # while doing nothing.
        if driver_type != "agent":
            raise ConfigError(
                f"robotics_evaluation memory requires driver.type='agent'; got {driver_type!r}"
            )
        # Recall shares one task's outcomes across its rollouts, which
        # a formal score samples as independent repetitions.
        if self.execution.scope == "formal":
            raise ConfigError(
                "robotics_evaluation memory requires execution.scope='diagnostic'; "
                "recall shares evidence across the rollouts a formal score samples"
            )
        # `adapter` defaults to 'verification', which projects verifier
        # verdicts and returns nothing for this route's terminal
        # AgentResult. Left to the default, `memory: {mode: working}`
        # would compose, run, and store nothing -- the silent no-op the
        # other checks here exist to prevent.
        if self.memory.adapter not in {"robotics", "unified"}:
            raise ConfigError(
                "robotics_evaluation memory requires memory.adapter='robotics' or "
                f"'unified'; got {self.memory.adapter!r}, which projects no robotics "
                "episode outcome"
            )


def parse_robotics_run_config(
    raw: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> RoboticsRunConfig:
    """Validate a complete run recipe.

    Relative dataset, Workflow preset, and output paths are resolved against
    ``base_dir``.  This makes a recipe independent of the caller's current
    working directory and behaves the same in a local checkout and on a remote
    worker.
    """

    top = _mapping(raw, "run config")
    _reject_unknown(
        top,
        {
            "version",
            "workflow",
            "dataset",
            "runtimes",
            "verifiers",
            "environment",
            "output",
            "execution",
            "scoring",
            "evaluation_profile",
            "deployment",
            "policy",
            "driver",
            "memory",
        },
        "run config",
    )
    _require_keys(
        top,
        {"version", "workflow", "dataset", "runtimes", "verifiers", "environment", "output"},
        "run config",
    )
    root = Path.cwd() if base_dir is None else Path(base_dir)
    root = root.resolve()

    workflow_raw = top["workflow"]
    if workflow_raw is None:
        workflow = None
    elif isinstance(workflow_raw, (str, Path)):
        workflow_path = _resolve_path(workflow_raw, root, "workflow")
        workflow = load_workflow_config(workflow_path)
    elif isinstance(workflow_raw, Mapping):
        workflow = parse_workflow_config(workflow_raw)
    else:
        raise ConfigError("run.workflow must be null, a preset path, or an inline mapping")

    scoring_raw = top.get("scoring")
    if scoring_raw is not None:
        _reject_in_loop_grading(top.get("environment"))

    driver = _parse_resource(top["driver"], "run.driver") if top.get("driver") is not None else None
    return RoboticsRunConfig(
        version=_raw_int(top["version"], "run.version"),
        workflow=workflow,
        dataset=_parse_dataset(top["dataset"], root),
        runtimes=_parse_resources(top["runtimes"], "run.runtimes"),
        verifiers=_parse_resources(top["verifiers"], "run.verifiers"),
        environment=_parse_resource(top["environment"], "run.environment"),
        output=_parse_output(top["output"], root),
        execution=_parse_robotics_execution(top.get("execution")),
        scoring=_parse_robotics_scoring(scoring_raw, root) if scoring_raw is not None else None,
        evaluation_profile=(
            parse_robot_evaluation_profile(top["evaluation_profile"])
            if top.get("evaluation_profile") is not None
            else None
        ),
        policy=_parse_resource(top["policy"], "run.policy")
        if top.get("policy") is not None
        else None,
        deployment=(
            _parse_resource(top["deployment"], "run.deployment")
            if top.get("deployment") is not None
            else None
        ),
        driver=driver,
        memory=_parse_memory(top.get("memory"), root),
    )


def load_robotics_run_config(path: str | Path) -> RoboticsRunConfig:
    """Load a run recipe, resolving its relative paths beside the recipe file."""

    source = Path(path).resolve()
    return parse_robotics_run_config(compose_config_mapping(source), base_dir=source.parent)


def coerce_robotics_config(
    value: object, *, base_dir: str | Path | None = None
) -> RoboticsRunConfig:
    """Coerce a RoboticsRunConfig or a canonical mapping at a programmatic boundary."""

    if isinstance(value, RoboticsRunConfig):
        return value
    if isinstance(value, Mapping):
        return parse_robotics_run_config(value, base_dir=base_dir)
    raise TypeError("config must be a RoboticsRunConfig or canonical mapping")


def _parse_robotics_execution(value: Any) -> RoboticsExecutionConfig:
    where = "run.execution"
    raw = _mapping(value, where)
    if raw.get("scope") not in _ROBOTICS_EXECUTION_SCOPES:
        raise ConfigError("execution requires scope='diagnostic' or 'formal'")
    _reject_unknown(
        raw,
        {
            "scope",
            "concurrency",
            "resume",
            "run_id",
            "coverage",
            "task_timeout_s",
            "parallel_unit",
            "worker_timeout_s",
            "episode_assignment",
            "engine",
            "harness_endpoint",
        },
        where,
    )
    coverage = None
    if raw.get("coverage") is not None:
        coverage_raw = _mapping(raw["coverage"], f"{where}.coverage")
        _reject_unknown(coverage_raw, {"suites", "tasks", "rollouts"}, f"{where}.coverage")
        _require_keys(coverage_raw, {"suites"}, f"{where}.coverage")
        tasks_raw = coverage_raw.get("tasks", "all")
        tasks: str | tuple[str, ...]
        if tasks_raw == "all":
            tasks = "all"
        else:
            tasks = _raw_string_tuple(tasks_raw, f"{where}.coverage.tasks")
        rollouts_raw = coverage_raw.get("rollouts", "all")
        rollouts: str | tuple[int, ...]
        if rollouts_raw == "all":
            rollouts = "all"
        else:
            values = _sequence(rollouts_raw, f"{where}.coverage.rollouts")
            rollouts = tuple(
                _raw_int(value, f"{where}.coverage.rollouts[{index}]")
                for index, value in enumerate(values)
            )
        coverage = CoverageConfig(
            suites=_raw_string_tuple(coverage_raw["suites"], f"{where}.coverage.suites"),
            tasks=tasks,
            rollouts=rollouts,
        )
    return RoboticsExecutionConfig(
        run_id=_raw_string(raw.get("run_id"), "execution.run_id"),
        coverage=coverage,
        scope=_raw_string(raw.get("scope", "diagnostic"), "execution.scope"),
        concurrency=_raw_int(raw.get("concurrency", 1), "execution.concurrency"),
        resume=raw.get("resume", False),
        engine=_raw_string(
            raw.get(
                "engine", "harness" if raw.get("harness_endpoint") is not None else "alphaapollo"
            ),
            "execution.engine",
        ),
        harness_endpoint=raw.get("harness_endpoint"),
        task_timeout_s=raw.get("task_timeout_s"),
        parallel_unit=_raw_string(raw.get("parallel_unit", "task"), "execution.parallel_unit"),
        worker_timeout_s=raw.get("worker_timeout_s"),
        episode_assignment=_raw_string(
            raw.get("episode_assignment", "contiguous"), "execution.episode_assignment"
        ),
    )


def _parse_robotics_scoring(value: Any, base_dir: Path) -> RoboticsScoringConfig:
    raw = _mapping(value, "scoring")
    _reject_unknown(raw, {"type", "version", "report_name"}, "scoring")
    return RoboticsScoringConfig(**raw)


def robotics_config_digest(config: RoboticsRunConfig | object) -> str:
    """Location-free recipe identity for Robotics; ordinary digest is independent."""
    from alphaapollo.workflows.config import _jsonable

    payload = _jsonable(coerce_robotics_config(config))
    payload.pop("output", None)
    for key in ("path", "task_payload_path"):
        payload["dataset"].pop(key, None)
    for key in (
        "concurrency",
        "resume",
        "task_timeout_s",
        "parallel_unit",
        "worker_timeout_s",
        "episode_assignment",
        "engine",
        "harness_endpoint",
    ):
        payload["execution"].pop(key, None)
    for resource in payload["runtimes"].values():
        options = resource.get("options", {}).get("backend", {}).get("options", {})
        options.pop("api_key", None)
        options.pop("base_url", None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
