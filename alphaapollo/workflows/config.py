# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict, versioned configuration records for Workflow execution.

Workflow presets and runnable recipes deliberately use different records:

* :class:`WorkflowConfig` is a pure execution topology.  It cannot name a
  dataset, backend, Environment, or output directory.
* :class:`RunConfig` binds one validated topology to prepared input data and
  concrete resources.

Both loaders reject unknown keys.  Configuration is data only: transitions use
a closed condition vocabulary and prompt templates use simple named
placeholders.  Python expressions, imports, attribute traversal, and ``eval``
are never accepted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter
from types import MappingProxyType
from typing import Any

__all__ = [
    "CONFIG_VERSION",
    "ConfigError",
    "DatasetConfig",
    "EnsembleConfig",
    "OutputConfig",
    "ResourceConfig",
    "RetryConfig",
    "RoleConfig",
    "RunConfig",
    "StepConfig",
    "TransitionConfig",
    "WorkflowConfig",
    "load_config",
    "load_run_config",
    "load_workflow_config",
    "parse_run_config",
    "parse_workflow_config",
    "read_config_mapping",
]

CONFIG_VERSION = 1
_STEP_KINDS = frozenset({"agent", "verifier"})
_TRANSITION_CONDITIONS = frozenset({"always", "passed", "failed", "inconclusive", "not_passed"})
_ENSEMBLE_STRATEGIES = frozenset({"first", "majority_vote"})
_DATASET_FORMATS = frozenset({"json", "jsonl", "parquet"})
_OUTPUT_FORMATS = frozenset({"json", "jsonl"})
_MAX_LOOP_ITERATIONS = 100
_MAX_ENSEMBLE_REPLICAS = 64
_TEMPLATE_FIELDS = frozenset(
    {
        "branch_index",
        "candidate",
        "feedback",
        "input_id",
        "iteration",
        "metadata",
        "model",
        "previous_output",
        "problem",
        "request_id",
        "role",
        "tools",
        "upstream_outputs",
        "upstream_text",
    }
)


class ConfigError(ValueError):
    """A Workflow or run configuration is malformed or unsupported."""


@dataclass(frozen=True, slots=True)
class RoleConfig:
    """Configuration shared by steps that execute the same semantic role.

    ``target`` is a key in ``RunConfig.runtimes`` for agent steps and in
    ``RunConfig.verifiers`` for verifier steps.  Verifier prompt rendering is
    configured here so verifier implementations contain no built-in Workflow
    prompts.
    """

    id: str
    target: str
    system_prompt: str
    model: str | None = None
    tools: tuple[str, ...] = ()
    input_template: str | None = None
    output_format: str | None = None
    verifier_type: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.id, "role.id")
        _require_identifier(self.target, f"role {self.id!r}.target")
        _require_string(self.system_prompt, f"role {self.id!r}.system_prompt")
        if self.model is not None:
            _require_non_empty_string(self.model, f"role {self.id!r}.model")
        object.__setattr__(
            self,
            "tools",
            _string_tuple(self.tools, where=f"role {self.id!r}.tools", identifiers=True),
        )
        if len(set(self.tools)) != len(self.tools):
            raise ConfigError(f"role {self.id!r}.tools contains duplicate entries")
        if self.input_template is not None:
            _validate_template(self.input_template, where=f"role {self.id!r}.input_template")
        if self.output_format is not None:
            _require_non_empty_string(self.output_format, f"role {self.id!r}.output_format")
        if self.verifier_type is not None:
            _require_identifier(self.verifier_type, f"role {self.id!r}.verifier_type")


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """A bounded replay of explicit DAG steps after a failed verifier.

    Retry targets are data, not Python callbacks.  The executor replays the
    named steps and their descendants up to this verifier, then evaluates the
    verifier again.  ``max_iterations`` counts replays after the first attempt.
    """

    steps: tuple[str, ...]
    max_iterations: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "steps",
            _string_tuple(self.steps, where="retry.steps", identifiers=True),
        )
        if not self.steps:
            raise ConfigError("retry.steps must be non-empty")
        if len(set(self.steps)) != len(self.steps):
            raise ConfigError("retry.steps contains duplicate entries")
        _require_int(
            self.max_iterations,
            "retry.max_iterations",
            minimum=1,
            maximum=_MAX_LOOP_ITERATIONS,
        )


@dataclass(frozen=True, slots=True)
class StepConfig:
    """One executable Workflow node."""

    id: str
    kind: str
    role: str
    input_template: str | None = None
    candidate_from: str | None = None
    depends_on: tuple[str, ...] = ()
    retry: RetryConfig | None = None
    output: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.id, "step.id")
        if self.kind not in _STEP_KINDS:
            raise ConfigError(
                f"step {self.id!r}.kind must be one of {sorted(_STEP_KINDS)}, got {self.kind!r}"
            )
        _require_identifier(self.role, f"step {self.id!r}.role")
        if self.input_template is not None:
            _validate_template(self.input_template, where=f"step {self.id!r}.input_template")
        if self.candidate_from is not None:
            _require_identifier(self.candidate_from, f"step {self.id!r}.candidate_from")
        object.__setattr__(
            self,
            "depends_on",
            _string_tuple(
                self.depends_on,
                where=f"step {self.id!r}.depends_on",
                identifiers=True,
            ),
        )
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ConfigError(f"step {self.id!r}.depends_on contains duplicate entries")
        if self.retry is not None and not isinstance(self.retry, RetryConfig):
            raise ConfigError(f"step {self.id!r}.retry must be a RetryConfig")
        if self.retry is not None and self.kind != "verifier":
            raise ConfigError(f"step {self.id!r}.retry is only valid for verifier steps")
        if not isinstance(self.output, bool):
            raise ConfigError(f"step {self.id!r}.output must be a bool")
        if self.kind == "verifier" and self.input_template is not None:
            raise ConfigError(
                f"step {self.id!r}: verifier input_template belongs on its role so "
                "AgentVerifier receives the same validated template"
            )


@dataclass(frozen=True, slots=True)
class TransitionConfig:
    """One ordered, declarative route from a source step.

    Transitions are considered in declaration order.  A matching transition
    whose iteration budget is exhausted is skipped, which permits an explicit
    bounded retry edge followed by a terminal fallback.
    """

    source: str
    target: str | None
    condition: str = "always"
    max_iterations: int | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.source, "transition.source")
        if self.target is not None:
            _require_identifier(self.target, f"transition from {self.source!r}.target")
        if self.condition not in _TRANSITION_CONDITIONS:
            raise ConfigError(
                f"transition from {self.source!r}.condition must be one of "
                f"{sorted(_TRANSITION_CONDITIONS)}, got {self.condition!r}"
            )
        if self.max_iterations is not None:
            _require_int(
                self.max_iterations,
                f"transition from {self.source!r}.max_iterations",
                minimum=1,
                maximum=_MAX_LOOP_ITERATIONS,
            )


@dataclass(frozen=True, slots=True)
class EnsembleConfig:
    """Repeat the whole topology and select one ordered branch result."""

    replicas: int = 1
    strategy: str = "majority_vote"

    def __post_init__(self) -> None:
        _require_int(
            self.replicas,
            "ensemble.replicas",
            minimum=2,
            maximum=_MAX_ENSEMBLE_REPLICAS,
        )
        if self.strategy not in _ENSEMBLE_STRATEGIES:
            raise ConfigError(
                f"ensemble.strategy must be one of {sorted(_ENSEMBLE_STRATEGIES)}, "
                f"got {self.strategy!r}"
            )


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """A complete immutable Workflow topology."""

    version: int
    name: str
    roles: tuple[RoleConfig, ...]
    steps: tuple[StepConfig, ...]
    entry_step: str
    transitions: tuple[TransitionConfig, ...] = ()
    ensemble: EnsembleConfig | None = None

    def __post_init__(self) -> None:
        if self.version != CONFIG_VERSION:
            raise ConfigError(
                f"unsupported workflow config version {self.version!r}; expected {CONFIG_VERSION}"
            )
        _require_identifier(self.name, "workflow.name")
        object.__setattr__(self, "roles", _typed_tuple(self.roles, RoleConfig, "roles"))
        object.__setattr__(self, "steps", _typed_tuple(self.steps, StepConfig, "steps"))
        object.__setattr__(
            self,
            "transitions",
            _typed_tuple(self.transitions, TransitionConfig, "transitions"),
        )
        if self.ensemble is not None and not isinstance(self.ensemble, EnsembleConfig):
            raise ConfigError("ensemble must be an EnsembleConfig")
        if not self.roles:
            raise ConfigError("workflow.roles must be non-empty")
        if not self.steps:
            raise ConfigError("workflow.steps must be non-empty")

        roles = _unique_by_id(self.roles, "role")
        steps = _unique_by_id(self.steps, "step")
        _require_identifier(self.entry_step, "workflow.entry_step")
        if self.entry_step not in steps:
            raise ConfigError(f"entry_step references unknown step {self.entry_step!r}")

        for step in self.steps:
            if step.role not in roles:
                raise ConfigError(f"step {step.id!r} references unknown role {step.role!r}")
            if step.candidate_from is not None:
                source = steps.get(step.candidate_from)
                if source is None:
                    raise ConfigError(
                        f"step {step.id!r}.candidate_from references unknown step "
                        f"{step.candidate_from!r}"
                    )
                if source.kind != "agent":
                    raise ConfigError(
                        f"step {step.id!r}.candidate_from must reference an agent step"
                    )

        dag_mode = any(step.depends_on or step.retry is not None for step in self.steps)
        if dag_mode:
            _validate_static_dag(self.entry_step, steps, self.transitions)
            return

        outgoing: dict[str, list[tuple[int, TransitionConfig]]] = {step_id: [] for step_id in steps}
        for index, transition in enumerate(self.transitions):
            if transition.source not in steps:
                raise ConfigError(
                    f"transition {index} references unknown source {transition.source!r}"
                )
            if transition.target is not None and transition.target not in steps:
                raise ConfigError(
                    f"transition {index} references unknown target {transition.target!r}"
                )
            source_step = steps[transition.source]
            if transition.condition != "always" and source_step.kind != "verifier":
                raise ConfigError(
                    f"transition {index}: condition {transition.condition!r} is only valid "
                    "after a verifier step"
                )
            outgoing[transition.source].append((index, transition))

        outputs = [step for step in self.steps if step.output]
        if len(outputs) != 1:
            raise ConfigError(
                f"workflow must declare exactly one output step, found {len(outputs)}"
            )
        output_step = outputs[0]
        if outgoing[output_step.id]:
            raise ConfigError(f"output step {output_step.id!r} must be terminal")

        reachable = _reachable_steps(self.entry_step, outgoing)
        unreachable = sorted(set(steps) - reachable)
        if unreachable:
            raise ConfigError(f"workflow contains unreachable steps: {unreachable}")
        if output_step.id not in reachable:
            raise ConfigError(f"output step {output_step.id!r} is not reachable")
        _validate_candidate_availability(self.entry_step, self.steps, outgoing)

        for source, indexed in outgoing.items():
            _validate_ordered_routes(source, indexed)
            if source != output_step.id:
                _validate_total_routing(steps[source], indexed)
        _validate_output_reachability(output_step.id, steps, outgoing)
        _validate_bounded_cycles(self.steps, self.transitions)


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Prepared dataset input and the only fields allowed into WorkflowInput."""

    path: Path
    format: str = "jsonl"
    split: str | None = None
    input_key: str = "problem"
    id_key: str | None = "id"
    metadata_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise ConfigError("dataset.path must resolve to a pathlib.Path")
        if self.format not in _DATASET_FORMATS:
            raise ConfigError(
                f"dataset.format must be one of {sorted(_DATASET_FORMATS)}, got {self.format!r}"
            )
        if self.split is not None:
            _require_non_empty_string(self.split, "dataset.split")
        _require_non_empty_string(self.input_key, "dataset.input_key")
        if self.id_key is not None:
            _require_non_empty_string(self.id_key, "dataset.id_key")
        object.__setattr__(
            self,
            "metadata_keys",
            _string_tuple(self.metadata_keys, where="dataset.metadata_keys"),
        )
        if len(set(self.metadata_keys)) != len(self.metadata_keys):
            raise ConfigError("dataset.metadata_keys contains duplicate entries")
        protected = {self.input_key}
        if self.id_key is not None:
            protected.add(self.id_key)
        overlap = protected.intersection(self.metadata_keys)
        if overlap:
            raise ConfigError(
                f"dataset.metadata_keys must not repeat input/id fields: {sorted(overlap)}"
            )


@dataclass(frozen=True, slots=True)
class ResourceConfig:
    """A registry-selected resource with JSON-safe implementation options."""

    type: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_identifier(self.type, "resource.type")
        if not isinstance(self.options, Mapping):
            raise ConfigError("resource.options must be a mapping")
        object.__setattr__(self, "options", _freeze_mapping(self.options, "resource.options"))


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Application-owned WorkflowResult persistence settings."""

    directory: Path
    format: str = "jsonl"

    def __post_init__(self) -> None:
        if not isinstance(self.directory, Path):
            raise ConfigError("output.directory must resolve to a pathlib.Path")
        if self.format not in _OUTPUT_FORMATS:
            raise ConfigError(
                f"output.format must be one of {sorted(_OUTPUT_FORMATS)}, got {self.format!r}"
            )


@dataclass(frozen=True, slots=True)
class RunConfig:
    """A validated composition recipe for one prepared-dataset Workflow run."""

    version: int
    workflow: WorkflowConfig
    dataset: DatasetConfig
    runtimes: Mapping[str, ResourceConfig]
    verifiers: Mapping[str, ResourceConfig]
    environment: ResourceConfig
    output: OutputConfig

    def __post_init__(self) -> None:
        if self.version != CONFIG_VERSION:
            raise ConfigError(
                f"unsupported run config version {self.version!r}; expected {CONFIG_VERSION}"
            )
        if not isinstance(self.workflow, WorkflowConfig):
            raise ConfigError("run.workflow must resolve to a WorkflowConfig")
        if not isinstance(self.dataset, DatasetConfig):
            raise ConfigError("run.dataset must be a DatasetConfig")
        if not isinstance(self.environment, ResourceConfig):
            raise ConfigError("run.environment must be a ResourceConfig")
        if not isinstance(self.output, OutputConfig):
            raise ConfigError("run.output must be an OutputConfig")
        runtimes = _resource_mapping(self.runtimes, "runtimes")
        verifiers = _resource_mapping(self.verifiers, "verifiers")
        object.__setattr__(self, "runtimes", runtimes)
        object.__setattr__(self, "verifiers", verifiers)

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


def read_config_mapping(path: str | Path) -> dict[str, Any]:
    """Read a JSON/YAML object without interpreting it as a config record."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ConfigError(f"unsupported config extension {suffix!r}; use .json, .yaml, or .yml")
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read config {source}: {exc}") from exc
    try:
        if suffix == ".json":
            raw = json.loads(text)
        else:
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover - environment-specific
                raise ConfigError("PyYAML is required to load YAML configs") from exc
            raw = yaml.safe_load(text)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"could not parse config {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("config root must be a mapping")
    return dict(raw)


def parse_workflow_config(raw: Mapping[str, Any]) -> WorkflowConfig:
    """Validate a plain mapping as a topology-only Workflow config."""

    top = _mapping(raw, "workflow config")
    _reject_unknown(
        top,
        {"version", "name", "roles", "steps", "entry_step", "transitions", "ensemble"},
        "workflow config",
    )
    _require_keys(top, {"version", "name", "roles", "steps", "entry_step"}, "workflow config")
    roles_raw = _sequence(top["roles"], "workflow.roles")
    steps_raw = _sequence(top["steps"], "workflow.steps")
    transitions_raw = _sequence(top.get("transitions", ()), "workflow.transitions")
    return WorkflowConfig(
        version=_raw_int(top["version"], "workflow.version"),
        name=_raw_string(top["name"], "workflow.name"),
        roles=tuple(_parse_role(value, index) for index, value in enumerate(roles_raw)),
        steps=tuple(_parse_step(value, index) for index, value in enumerate(steps_raw)),
        entry_step=_raw_string(top["entry_step"], "workflow.entry_step"),
        transitions=tuple(
            _parse_transition(value, index) for index, value in enumerate(transitions_raw)
        ),
        ensemble=_parse_ensemble(top["ensemble"]) if "ensemble" in top else None,
    )


def load_workflow_config(path: str | Path) -> WorkflowConfig:
    """Load and validate one topology preset."""

    return parse_workflow_config(read_config_mapping(path))


def parse_run_config(
    raw: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> RunConfig:
    """Validate a complete run recipe.

    Relative dataset, Workflow preset, and output paths are resolved against
    ``base_dir``.  This makes a recipe independent of the caller's current
    working directory and behaves the same in a local checkout and on a remote
    worker.
    """

    top = _mapping(raw, "run config")
    _reject_unknown(
        top,
        {"version", "workflow", "dataset", "runtimes", "verifiers", "environment", "output"},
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
    if isinstance(workflow_raw, (str, Path)):
        workflow_path = _resolve_path(workflow_raw, root, "workflow")
        workflow = load_workflow_config(workflow_path)
    elif isinstance(workflow_raw, Mapping):
        workflow = parse_workflow_config(workflow_raw)
    else:
        raise ConfigError("run.workflow must be a preset path or an inline mapping")

    return RunConfig(
        version=_raw_int(top["version"], "run.version"),
        workflow=workflow,
        dataset=_parse_dataset(top["dataset"], root),
        runtimes=_parse_resources(top["runtimes"], "run.runtimes"),
        verifiers=_parse_resources(top["verifiers"], "run.verifiers"),
        environment=_parse_resource(top["environment"], "run.environment"),
        output=_parse_output(top["output"], root),
    )


def load_run_config(path: str | Path) -> RunConfig:
    """Load a run recipe, resolving its relative paths beside the recipe file."""

    source = Path(path).resolve()
    return parse_run_config(read_config_mapping(source), base_dir=source.parent)


def load_config(path: str | Path) -> WorkflowConfig | RunConfig:
    """Load either supported config kind based on its strict root keys."""

    source = Path(path).resolve()
    raw = read_config_mapping(source)
    run_markers = {"dataset", "runtimes", "verifiers", "environment", "output"}
    if run_markers.intersection(raw):
        return parse_run_config(raw, base_dir=source.parent)
    return parse_workflow_config(raw)


def _parse_role(value: Any, index: int) -> RoleConfig:
    where = f"workflow.roles[{index}]"
    raw = _mapping(value, where)
    allowed = {
        "id",
        "target",
        "system_prompt",
        "model",
        "tools",
        "input_template",
        "output_format",
        "verifier_type",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"id", "target", "system_prompt"}, where)
    return RoleConfig(
        id=_raw_string(raw["id"], f"{where}.id"),
        target=_raw_string(raw["target"], f"{where}.target"),
        system_prompt=_raw_string(raw["system_prompt"], f"{where}.system_prompt"),
        model=_optional_string(raw.get("model"), f"{where}.model"),
        tools=_raw_string_tuple(raw.get("tools", ()), f"{where}.tools"),
        input_template=_optional_string(raw.get("input_template"), f"{where}.input_template"),
        output_format=_optional_string(raw.get("output_format"), f"{where}.output_format"),
        verifier_type=_optional_string(raw.get("verifier_type"), f"{where}.verifier_type"),
    )


def _parse_step(value: Any, index: int) -> StepConfig:
    where = f"workflow.steps[{index}]"
    raw = _mapping(value, where)
    allowed = {
        "id",
        "kind",
        "role",
        "input_template",
        "candidate_from",
        "depends_on",
        "retry",
        "output",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"id", "kind", "role"}, where)
    output = raw.get("output", False)
    if not isinstance(output, bool):
        raise ConfigError(f"{where}.output must be a bool")
    return StepConfig(
        id=_raw_string(raw["id"], f"{where}.id"),
        kind=_raw_string(raw["kind"], f"{where}.kind"),
        role=_raw_string(raw["role"], f"{where}.role"),
        input_template=_optional_string(raw.get("input_template"), f"{where}.input_template"),
        candidate_from=_optional_string(raw.get("candidate_from"), f"{where}.candidate_from"),
        depends_on=_raw_string_tuple(raw.get("depends_on", ()), f"{where}.depends_on"),
        retry=_parse_retry(raw["retry"], f"{where}.retry") if "retry" in raw else None,
        output=output,
    )


def _parse_retry(value: Any, where: str) -> RetryConfig:
    raw = _mapping(value, where)
    _reject_unknown(raw, {"steps", "max_iterations"}, where)
    _require_keys(raw, {"steps"}, where)
    return RetryConfig(
        steps=_raw_string_tuple(raw["steps"], f"{where}.steps"),
        max_iterations=_raw_int(raw.get("max_iterations", 1), f"{where}.max_iterations"),
    )


def _parse_transition(value: Any, index: int) -> TransitionConfig:
    where = f"workflow.transitions[{index}]"
    raw = _mapping(value, where)
    allowed = {"source", "target", "condition", "max_iterations"}
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"source", "target"}, where)
    target = raw["target"]
    if target is not None and not isinstance(target, str):
        raise ConfigError(f"{where}.target must be a string or null")
    maximum = raw.get("max_iterations")
    if maximum is not None:
        maximum = _raw_int(maximum, f"{where}.max_iterations")
    return TransitionConfig(
        source=_raw_string(raw["source"], f"{where}.source"),
        target=target,
        condition=_raw_string(raw.get("condition", "always"), f"{where}.condition"),
        max_iterations=maximum,
    )


def _parse_ensemble(value: Any) -> EnsembleConfig:
    where = "workflow.ensemble"
    raw = _mapping(value, where)
    _reject_unknown(raw, {"replicas", "strategy"}, where)
    _require_keys(raw, {"replicas"}, where)
    return EnsembleConfig(
        replicas=_raw_int(raw["replicas"], f"{where}.replicas"),
        strategy=_raw_string(raw.get("strategy", "majority_vote"), f"{where}.strategy"),
    )


def _parse_dataset(value: Any, base_dir: Path) -> DatasetConfig:
    where = "run.dataset"
    raw = _mapping(value, where)
    allowed = {"path", "format", "split", "input_key", "id_key", "metadata_keys"}
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"path"}, where)
    raw_id_key = raw.get("id_key", "id")
    if raw_id_key is not None and not isinstance(raw_id_key, str):
        raise ConfigError(f"{where}.id_key must be a string or null")
    return DatasetConfig(
        path=_resolve_path(raw["path"], base_dir, f"{where}.path"),
        format=_raw_string(raw.get("format", "jsonl"), f"{where}.format"),
        split=_optional_string(raw.get("split"), f"{where}.split"),
        input_key=_raw_string(raw.get("input_key", "problem"), f"{where}.input_key"),
        id_key=raw_id_key,
        metadata_keys=_raw_string_tuple(raw.get("metadata_keys", ()), f"{where}.metadata_keys"),
    )


def _parse_resources(value: Any, where: str) -> Mapping[str, ResourceConfig]:
    raw = _mapping(value, where)
    resources: dict[str, ResourceConfig] = {}
    for name, item in raw.items():
        _require_identifier(name, f"{where} key")
        resources[name] = _parse_resource(item, f"{where}.{name}")
    return MappingProxyType(resources)


def _parse_resource(value: Any, where: str) -> ResourceConfig:
    raw = _mapping(value, where)
    _reject_unknown(raw, {"type", "options"}, where)
    _require_keys(raw, {"type"}, where)
    options = raw.get("options", {})
    if not isinstance(options, Mapping):
        raise ConfigError(f"{where}.options must be a mapping")
    return ResourceConfig(
        type=_raw_string(raw["type"], f"{where}.type"),
        options=options,
    )


def _parse_output(value: Any, base_dir: Path) -> OutputConfig:
    where = "run.output"
    raw = _mapping(value, where)
    _reject_unknown(raw, {"directory", "format"}, where)
    _require_keys(raw, {"directory"}, where)
    return OutputConfig(
        directory=_resolve_path(raw["directory"], base_dir, f"{where}.directory"),
        format=_raw_string(raw.get("format", "jsonl"), f"{where}.format"),
    )


def _validate_template(template: str, *, where: str) -> None:
    _require_string(template, where)
    try:
        parsed = tuple(Formatter().parse(template))
    except ValueError as exc:
        raise ConfigError(f"{where} is not a valid template: {exc}") from exc
    for _literal, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if field_name not in _TEMPLATE_FIELDS:
            raise ConfigError(
                f"{where} uses unsupported placeholder {field_name!r}; expected one of "
                f"{sorted(_TEMPLATE_FIELDS)}"
            )
        if format_spec or conversion:
            raise ConfigError(f"{where} placeholders cannot use conversions or format specs")


def _validate_ordered_routes(source: str, indexed: Sequence[tuple[int, TransitionConfig]]) -> None:
    outcomes = ("agent", "pass", "fail", "inconclusive")
    permanently_covered: set[str] = set()
    for index, transition in indexed:
        matched = {
            outcome
            for outcome in outcomes
            if _config_condition_matches(transition.condition, outcome)
        }
        if matched <= permanently_covered:
            raise ConfigError(
                f"transition {index} from {source!r} is shadowed by earlier unbounded "
                f"routes for outcomes {sorted(matched)!r}"
            )
        if transition.max_iterations is None:
            permanently_covered.update(matched)


def _validate_static_dag(
    entry_step: str,
    steps: Mapping[str, StepConfig],
    transitions: Sequence[TransitionConfig],
) -> None:
    """Validate the closed static-DAG form interpreted by ``WorkflowExecutor``."""

    if transitions:
        raise ConfigError(
            "static DAG workflows use depends_on/retry and cannot declare transitions"
        )
    roots = [step.id for step in steps.values() if not step.depends_on]
    if entry_step not in roots:
        raise ConfigError("static DAG entry_step must name one of the dependency roots")

    for step in steps.values():
        if step.id in step.depends_on:
            raise ConfigError(f"step {step.id!r} cannot depend on itself")
        missing = sorted(set(step.depends_on) - set(steps))
        if missing:
            raise ConfigError(f"step {step.id!r} depends on unknown steps: {missing}")
        if step.candidate_from is not None and step.candidate_from not in step.depends_on:
            raise ConfigError(
                f"static DAG step {step.id!r}.candidate_from must be a direct dependency"
            )
        if (
            step.kind == "verifier"
            and step.candidate_from is None
            and not any(
                dependency in steps and steps[dependency].kind == "agent"
                for dependency in step.depends_on
            )
        ):
            raise ConfigError(
                f"static DAG verifier step {step.id!r} must directly depend on an agent step"
            )

    pending = set(steps)
    completed: set[str] = set()
    while pending:
        ready = {
            identifier for identifier in pending if set(steps[identifier].depends_on) <= completed
        }
        if not ready:
            raise ConfigError("static DAG workflow contains a dependency cycle")
        pending.difference_update(ready)
        completed.update(ready)

    outputs = [step for step in steps.values() if step.output]
    if len(outputs) != 1:
        raise ConfigError(f"workflow must declare exactly one output step, found {len(outputs)}")
    output = outputs[0]
    children: dict[str, set[str]] = {identifier: set() for identifier in steps}
    for step in steps.values():
        for dependency in step.depends_on:
            children[dependency].add(step.id)
    if children[output.id]:
        raise ConfigError(f"output step {output.id!r} must be terminal")

    ancestors: set[str] = set()
    stack = list(output.depends_on)
    while stack:
        identifier = stack.pop()
        if identifier in ancestors:
            continue
        ancestors.add(identifier)
        stack.extend(steps[identifier].depends_on)
    stranded = sorted(set(steps) - ancestors - {output.id})
    if stranded:
        raise ConfigError(f"static DAG steps cannot reach output {output.id!r}: {stranded}")

    for step in steps.values():
        if step.retry is None:
            continue
        missing = sorted(set(step.retry.steps) - set(steps))
        if missing:
            raise ConfigError(f"step {step.id!r}.retry references unknown steps: {missing}")
        verifier_ancestors: set[str] = set()
        stack = list(step.depends_on)
        while stack:
            identifier = stack.pop()
            if identifier in verifier_ancestors:
                continue
            verifier_ancestors.add(identifier)
            stack.extend(steps[identifier].depends_on)
        invalid = sorted(set(step.retry.steps) - verifier_ancestors)
        if invalid:
            raise ConfigError(f"step {step.id!r}.retry steps must be verifier ancestors: {invalid}")
        non_agents = sorted(
            identifier for identifier in step.retry.steps if steps[identifier].kind != "agent"
        )
        if non_agents:
            raise ConfigError(f"step {step.id!r}.retry can replay only agent steps: {non_agents}")


def _validate_total_routing(
    step: StepConfig,
    indexed: Sequence[tuple[int, TransitionConfig]],
) -> None:
    if not indexed:
        raise ConfigError(f"non-output step {step.id!r} must declare a transition")
    outcomes = ("pass", "fail", "inconclusive") if step.kind == "verifier" else ("agent",)
    for outcome in outcomes:
        covered = any(
            transition.max_iterations is None
            and _config_condition_matches(transition.condition, outcome)
            for _, transition in indexed
        )
        if not covered:
            raise ConfigError(
                f"step {step.id!r} has no unbounded fallback transition for outcome {outcome!r}"
            )


def _config_condition_matches(condition: str, outcome: str) -> bool:
    if condition == "always":
        return True
    if outcome == "agent":
        return False
    if condition == "passed":
        return outcome == "pass"
    if condition == "failed":
        return outcome == "fail"
    if condition == "inconclusive":
        return outcome == "inconclusive"
    if condition == "not_passed":
        return outcome != "pass"
    return False


def _validate_output_reachability(
    output_step_id: str,
    steps: Mapping[str, StepConfig],
    outgoing: Mapping[str, Sequence[tuple[int, TransitionConfig]]],
) -> None:
    reverse: dict[str, list[str]] = {step_id: [] for step_id in steps}
    for source, indexed in outgoing.items():
        for _, transition in indexed:
            if transition.target is not None:
                reverse[transition.target].append(source)
    pending = [output_step_id]
    reaches_output: set[str] = set()
    while pending:
        node = pending.pop()
        if node in reaches_output:
            continue
        reaches_output.add(node)
        pending.extend(reverse[node])
    stranded = sorted(set(steps) - reaches_output)
    if stranded:
        raise ConfigError(f"steps cannot reach output {output_step_id!r}: {stranded}")


def _validate_bounded_cycles(
    steps: Sequence[StepConfig], transitions: Sequence[TransitionConfig]
) -> None:
    """Reject cycles made entirely of unbounded transitions.

    A finite edge anywhere in a cycle bounds how often that cycle can be
    completed.  Requiring every edge in the same cycle to carry a duplicate
    bound would make the budget ambiguous and is intentionally avoided.
    """

    adjacency: dict[str, list[str]] = {step.id: [] for step in steps}
    for transition in transitions:
        if transition.target is not None and transition.max_iterations is None:
            adjacency[transition.source].append(transition.target)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ConfigError("workflow contains a cycle without an explicit max_iterations edge")
        if node in visited:
            return
        visiting.add(node)
        for target in adjacency[node]:
            visit(target)
        visiting.remove(node)
        visited.add(node)

    for step in steps:
        visit(step.id)


def _reachable_steps(
    entry: str,
    outgoing: Mapping[str, Sequence[tuple[int, TransitionConfig]]],
) -> set[str]:
    pending = [entry]
    visited: set[str] = set()
    while pending:
        step_id = pending.pop()
        if step_id in visited:
            continue
        visited.add(step_id)
        pending.extend(
            transition.target
            for _, transition in outgoing[step_id]
            if transition.target is not None
        )
    return visited


def _validate_candidate_availability(
    entry: str,
    steps: Sequence[StepConfig],
    outgoing: Mapping[str, Sequence[tuple[int, TransitionConfig]]],
) -> None:
    """Require explicit candidate sources to dominate their consuming step.

    A source that dominates a step has executed on every route from the entry
    before that step can be reached for the first time.  This rejects self and
    forward references as well as branch-local candidates consumed after a
    branch merge where the producing branch may not have run.
    """

    step_ids = {step.id for step in steps}
    predecessors: dict[str, set[str]] = {step_id: set() for step_id in step_ids}
    for source, indexed in outgoing.items():
        for _, transition in indexed:
            if transition.target is not None:
                predecessors[transition.target].add(source)

    dominators: dict[str, set[str]] = {
        step_id: ({entry} if step_id == entry else set(step_ids)) for step_id in step_ids
    }
    changed = True
    while changed:
        changed = False
        for step_id in step_ids:
            if step_id == entry:
                continue
            incoming = predecessors[step_id]
            common = set.intersection(*(dominators[source] for source in incoming))
            updated = {step_id, *common}
            if updated != dominators[step_id]:
                dominators[step_id] = updated
                changed = True

    for step in steps:
        source = step.candidate_from
        if source is not None and source not in dominators[step.id] - {step.id}:
            raise ConfigError(
                f"step {step.id!r}.candidate_from {source!r} must reference an agent step "
                "guaranteed to run before the step is first reached"
            )


def _resource_mapping(value: Any, where: str) -> Mapping[str, ResourceConfig]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    resources: dict[str, ResourceConfig] = {}
    for name, resource in value.items():
        _require_identifier(name, f"{where} key")
        if not isinstance(resource, ResourceConfig):
            raise ConfigError(f"{where}.{name} must be a ResourceConfig")
        resources[name] = resource
    return MappingProxyType(resources)


def _freeze_mapping(value: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    frozen: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ConfigError(f"{where} keys must be strings")
        frozen[key] = _freeze_value(item, f"{where}.{key}")
    return MappingProxyType(frozen)


def _freeze_value(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"{where} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping):
        return _freeze_mapping(value, where)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_value(item, f"{where}[]") for item in value)
    raise ConfigError(f"{where} must contain only JSON-compatible values")


def _resolve_path(value: Any, base_dir: Path, where: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise ConfigError(f"{where} must be a path string")
    if not str(value).strip():
        raise ConfigError(f"{where} must be non-empty")
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{where} keys must be strings")
    return dict(value)


def _sequence(value: Any, where: str) -> tuple[Any, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ConfigError(f"{where} must be a list")
    return tuple(value)


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"unknown {where} keys: {unknown}")


def _require_keys(raw: Mapping[str, Any], required: set[str], where: str) -> None:
    missing = sorted(required - set(raw))
    if missing:
        raise ConfigError(f"missing {where} keys: {missing}")


def _unique_by_id(values: Sequence[Any], noun: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value in values:
        if value.id in result:
            raise ConfigError(f"duplicate {noun} id {value.id!r}")
        result[value.id] = value
    return result


def _typed_tuple(value: Any, expected: type, where: str) -> tuple[Any, ...]:
    if not isinstance(value, (tuple, list)):
        raise ConfigError(f"workflow.{where} must be a sequence")
    result = tuple(value)
    if not all(isinstance(item, expected) for item in result):
        raise ConfigError(f"workflow.{where} contains an invalid record")
    return result


def _raw_string(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")
    return value


def _optional_string(value: Any, where: str) -> str | None:
    if value is None:
        return None
    return _raw_string(value, where)


def _raw_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    return value


def _raw_string_tuple(value: Any, where: str) -> tuple[str, ...]:
    return _string_tuple(_sequence(value, where), where=where)


def _string_tuple(
    value: Any,
    *,
    where: str,
    identifiers: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ConfigError(f"{where} must be a list of strings")
    result = tuple(value)
    for item in result:
        if identifiers:
            _require_identifier(item, where)
        else:
            _require_non_empty_string(item, where)
    return result


def _require_string(value: Any, where: str) -> None:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")


def _require_non_empty_string(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")


def _require_identifier(value: Any, where: str) -> None:
    _require_non_empty_string(value, where)
    if not value.replace("_", "").replace("-", "").isalnum():
        raise ConfigError(f"{where} must contain only letters, numbers, '_' or '-', got {value!r}")


def _require_int(
    value: Any,
    where: str,
    *,
    minimum: int,
    maximum: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    if not minimum <= value <= maximum:
        raise ConfigError(f"{where} must be between {minimum} and {maximum}")
