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

"""Immutable run-recipe records binding a Workflow topology to concrete resources."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphadiana.scorer.bio import BioGradingConfig

from alphaapollo.records._json import ConfigError, _freeze_json_mapping
from alphaapollo.workflows._config.primitives import (
    _DATASET_FORMATS,
    _OUTPUT_FORMATS,
    _TASK_PAYLOAD_ENVELOPES,
    CONFIG_VERSION,
    _closed_options,
    _non_empty_string,
    _require_identifier,
    _require_int,
    _require_non_empty_string,
    _require_positive_int,
    _string_tuple,
)
from alphaapollo.workflows._config.schema import WorkflowConfig


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Prepared public input plus an optional Environment-only private sidecar.

    ``split`` selects public records. ``task_payload_path`` instead names one
    concrete private split file whose rows need no ``split`` field. Under the
    ``direct`` envelope, ``task_payload_key`` must hold a JSON object (or a
    JSON-encoded object) that is passed through unchanged.
    """

    path: Path
    format: str = "jsonl"
    split: str | None = None
    input_key: str = "problem"
    id_key: str | None = "id"
    metadata_keys: tuple[str, ...] = ()
    task_payload_path: Path | None = None
    task_payload_format: str | None = None
    task_payload_key: str = "env_payload"
    task_payload_envelope: str = "direct"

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
        if self.task_payload_path is not None:
            if not isinstance(self.task_payload_path, Path):
                raise ConfigError("dataset.task_payload_path must resolve to a pathlib.Path")
            if self.id_key is None:
                raise ConfigError("dataset.task_payload_path requires dataset.id_key")
        if self.task_payload_format is not None:
            if self.task_payload_format not in _DATASET_FORMATS:
                raise ConfigError(
                    "dataset.task_payload_format must be one of "
                    f"{sorted(_DATASET_FORMATS)}, got {self.task_payload_format!r}"
                )
            if self.task_payload_path is None:
                raise ConfigError("dataset.task_payload_format requires dataset.task_payload_path")
        _require_non_empty_string(self.task_payload_key, "dataset.task_payload_key")
        if self.task_payload_envelope not in _TASK_PAYLOAD_ENVELOPES:
            raise ConfigError(
                f"dataset.task_payload_envelope must be one of {sorted(_TASK_PAYLOAD_ENVELOPES)}"
            )
        if self.task_payload_envelope != "direct" and self.task_payload_path is None:
            raise ConfigError("dataset.task_payload_envelope requires dataset.task_payload_path")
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
        object.__setattr__(self, "options", _freeze_json_mapping(self.options, "resource.options"))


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
class ExecutionConfig:
    """Application policy for Workflow or robotics-evaluation execution."""

    samples: int = 1
    seed: int = 0
    limit: int | None = None
    concurrency: int = 1
    resume: bool = True
    mode: str = "workflow"

    def __post_init__(self) -> None:
        if self.mode != "workflow":
            raise ConfigError(
                "Robotics execution moved to alphaapollo.workflows.robotics; "
                "ordinary execution.mode must be workflow"
            )
        _require_positive_int(self.samples, "execution.samples")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ConfigError("execution.seed must be an int")
        if self.limit is not None:
            if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 0:
                raise ConfigError("execution.limit must be a non-negative int")
        _require_positive_int(self.concurrency, "execution.concurrency")
        if not isinstance(self.resume, bool):
            raise ConfigError("execution.resume must be a bool")


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """Opt-in adapter-driven memory for one Workflow execution."""

    adapter: str | None = "verification"
    mode: str = "working"
    top_k: int = 3
    profile: str = "semantic"
    cross_run: bool = False
    persistent_backend: str | None = None
    persistent_config: Mapping[str, Any] | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # adapter=None is the injection-only configuration: the session then
        # requires an adapter instance instead of a built-in name. Domain
        # facades (Bio) use it so the canonical runtime configuration never
        # names an adapter it does not honor. The YAML parser never produces
        # None; named selection stays validated below.
        if self.adapter is not None:
            _require_non_empty_string(self.adapter, "memory.adapter")
            if self.adapter not in {"math", "verification", "robotics", "unified"}:
                raise ConfigError(
                    "memory.adapter must be one of the built-in adapters: "
                    "'math', 'verification', 'robotics', or 'unified'"
                )
        if not isinstance(self.options, Mapping):
            raise ConfigError("memory.options must be a mapping")
        options = _freeze_json_mapping(self.options, "memory.options")
        if self.adapter != "math" and options:
            raise ConfigError("memory.options is currently supported only by memory.adapter='math'")
        if self.adapter == "math" and "method" in options:
            raise ConfigError(
                "memory.options.method is unsupported; the validated Math workflow name "
                "selects the search algorithm"
            )
        object.__setattr__(self, "options", options)
        if not isinstance(self.cross_run, bool):
            raise ConfigError("memory.cross_run must be a boolean")
        if self.cross_run and self.mode != "persistent":
            # A persistent lifetime in a process-local store silently buys
            # nothing; a loud contradiction beats a quiet no-op.
            raise ConfigError("memory.cross_run requires memory.mode='persistent'")
        if self.mode not in {"working", "persistent"}:
            raise ConfigError(
                "memory.mode must be 'working' or 'persistent'; omit memory to disable it"
            )
        _require_int(self.top_k, "memory.top_k", minimum=1, maximum=20)
        from alphaapollo.workflows.memory.profiles import NAMED_PROFILES

        if self.profile not in NAMED_PROFILES or self.profile == "off":
            raise ConfigError(
                "memory.profile must be one of "
                f"{sorted(name for name in NAMED_PROFILES if name != 'off')}"
            )
        configured = self.persistent_backend is not None or self.persistent_config is not None
        if self.mode != "persistent" and configured:
            raise ConfigError("persistent backend configuration requires memory.mode='persistent'")
        if self.mode == "persistent":
            if self.persistent_backend is None or not self.persistent_backend.strip():
                raise ConfigError("memory.mode='persistent' requires memory.persistent_backend")
            if self.persistent_config is None:
                raise ConfigError("memory.mode='persistent' requires memory.persistent_config")
        if self.persistent_config is not None:
            object.__setattr__(
                self,
                "persistent_config",
                _freeze_json_mapping(self.persistent_config, "memory.persistent_config"),
            )


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    """Optional scoring configuration for prepared answers or robot Episodes."""

    dataset_root: Path | None = None
    source_id: str | None = None
    version: str = "v1"
    report_name: str = "report.json"
    type: str = "prepared_answer"

    def __post_init__(self) -> None:
        if self.type != "prepared_answer":
            raise ConfigError("Robotics scoring moved to alphaapollo.workflows.robotics")
        if not isinstance(self.dataset_root, Path):
            raise ConfigError("scoring.dataset_root must resolve to a pathlib.Path")
        _require_identifier(self.source_id, "scoring.source_id")
        _require_non_empty_string(self.version, "scoring.version")
        _require_non_empty_string(self.report_name, "scoring.report_name")
        if Path(self.report_name).name != self.report_name:
            raise ConfigError("scoring.report_name must be a filename, not a path")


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


def _nested_resource(value: object, *, where: str) -> ResourceConfig:
    raw = _closed_options(
        value,
        allowed={"type", "options"},
        required={"type"},
        where=where,
    )
    resource_type = _non_empty_string(raw["type"], f"{where}.type")
    options = raw.get("options", {})
    if not isinstance(options, Mapping):
        raise ConfigError(f"{where}.options must be a mapping")
    return ResourceConfig(type=resource_type, options=options)


@dataclass(frozen=True, slots=True)
class RunConfig:
    """A validated composition recipe for one prepared-dataset Workflow run."""

    version: int
    workflow: WorkflowConfig | None
    dataset: DatasetConfig
    runtimes: Mapping[str, ResourceConfig]
    verifiers: Mapping[str, ResourceConfig]
    environment: ResourceConfig
    output: OutputConfig
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    scoring: ScoringConfig | None = None
    memory: MemoryConfig | None = None
    # Parsed for Bio-specific tooling; generic execution rejects this unsupported option.
    grading: BioGradingConfig | None = None

    def __post_init__(self) -> None:
        if self.version != CONFIG_VERSION:
            raise ConfigError(
                f"unsupported run config version {self.version!r}; expected {CONFIG_VERSION}"
            )
        if self.workflow is not None and not isinstance(self.workflow, WorkflowConfig):
            raise ConfigError("run.workflow must resolve to a WorkflowConfig or null")
        if not isinstance(self.dataset, DatasetConfig):
            raise ConfigError("run.dataset must be a DatasetConfig")
        if not isinstance(self.environment, ResourceConfig):
            raise ConfigError("run.environment must be a ResourceConfig")
        if not isinstance(self.output, OutputConfig):
            raise ConfigError("run.output must be an OutputConfig")
        if not isinstance(self.execution, ExecutionConfig):
            raise ConfigError("run.execution must be an ExecutionConfig")
        if self.scoring is not None and not isinstance(self.scoring, ScoringConfig):
            raise ConfigError("run.scoring must be a ScoringConfig")
        if self.memory is not None and not isinstance(self.memory, MemoryConfig):
            raise ConfigError("run.memory must be a MemoryConfig")
        if self.grading is not None:
            from alphadiana.scorer.bio import BioGradingConfig

            if not isinstance(self.grading, BioGradingConfig):
                raise ConfigError("run.grading must be a BioGradingConfig")
        runtimes = _resource_mapping(self.runtimes, "runtimes")
        verifiers = _resource_mapping(self.verifiers, "verifiers")
        object.__setattr__(self, "runtimes", runtimes)
        object.__setattr__(self, "verifiers", verifiers)

        if self.workflow is None:
            raise ConfigError("workflow execution requires run.workflow")
        if self.workflow.parallel is not None and self.memory is not None:
            raise ConfigError(
                "parallel workflow currently requires isolated fresh state without memory"
            )
        if self.workflow.parallel is not None and self.dataset.task_payload_path is not None:
            raise ConfigError(
                "parallel workflow currently requires public inputs without task_payload"
            )
        if self.environment.type == "robotics":
            raise ConfigError(
                "Robotics moved to alphaapollo.workflows.robotics and RoboticsRunConfig"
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
