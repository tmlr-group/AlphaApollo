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


"""Validate complete configurations and compose shared or Robotics resources.

Resource families own their validation and construction; this public entry point
selects the execution route and resolves cross-resource bindings before acquisition."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.base import EnvironmentInitResult, EnvironmentTransition
from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS as PROFILE_OWNED_OPTION_KEYS,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import FINAL_RESPONSE_MODES
from alphaapollo.workflows._resources import environment as environment_resources
from alphaapollo.workflows._resources import lifecycle as lifecycle_resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._resources import verifier as verifier_resources
from alphaapollo.workflows._resources.lifecycle import ExecutionResources as ExecutionResources
from alphaapollo.workflows._robotics import environment as robot_environment
from alphaapollo.workflows._robotics import methods as robot_methods
from alphaapollo.workflows._robotics import resources as robot_resources
from alphaapollo.workflows._robotics.resources import (
    RobotEvaluationResources as RobotEvaluationResources,
)
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RunConfig,
    _thaw_json,
)
from alphaapollo.workflows.records import Workflow

__all__ = [
    "ExecutionResources",
    "RobotEvaluationResources",
    "PROFILE_OWNED_OPTION_KEYS",
    "compose_resources",
    "compose_robotics_evaluation_resources",
    "validate_composition_config",
]


class _MathDiffEnvironment:
    """Materialize one SkyDiscover SEARCH/REPLACE mutation before evaluation."""

    def __init__(self, environment: object, projection: Mapping[str, object]) -> None:
        parent = projection.get("parent_solution")
        parent_program_id = projection.get("parent_program_id")
        max_solution_length = projection.get("max_solution_length")
        if not isinstance(parent, str) or not parent.strip():
            raise ConfigError("Math diff projection requires a non-empty parent solution")
        if not isinstance(parent_program_id, str) or not parent_program_id.strip():
            raise ConfigError("Math diff projection requires a parent program id")
        if (
            isinstance(max_solution_length, bool)
            or not isinstance(max_solution_length, int)
            or max_solution_length < 1
        ):
            raise ConfigError("Math diff projection requires a positive max_solution_length")
        self._environment = environment
        self._parent = parent
        self._parent_program_id = parent_program_id
        self._max_solution_length = max_solution_length
        self._materialized_action: str | None = None
        self._mutation_error: str | None = None
        self._changes_summary: str | None = None
        self._raw_response_sha256: str | None = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0

    def init(self, context: object) -> EnvironmentInitResult:
        initial = self._environment.init(context)  # type: ignore[attr-defined]
        if not isinstance(initial, EnvironmentInitResult) or not isinstance(
            initial.observation, str
        ):
            raise TypeError("Math diff environment requires a text EnvironmentInitResult")
        # The wrapped evaluator consumes a complete program; the agent produces
        # a mutation. Scope its standalone format instruction to that boundary.
        return replace(
            initial,
            observation=(
                "This Math workflow submits mutations to AlphaApollo. The following "
                "contract describes the materialized program consumed by the evaluator, "
                "not the format of your response.\n\n"
                f"<canonical_evaluator_contract>\n{initial.observation}\n"
                "</canonical_evaluator_contract>\n\n"
                "Return only SEARCH/REPLACE blocks that apply exactly to the selected "
                "parent in the SkyDiscover context. AlphaApollo applies your blocks "
                "and wraps the resulting program for the evaluator. Do not return a "
                "complete program or <program> block in your response."
            ),
        )

    def project_response(self, response: object) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        self._materialized_action = None
        self._mutation_error = None
        self._changes_summary = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0
        self._raw_response_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        apply_diff, extract_diffs, format_diff_summary = _load_math_diff_tools()

        diffs = extract_diffs(content)
        self._diff_block_count = len(diffs)
        if not diffs:
            self._mutation_error = "No valid SEARCH/REPLACE blocks found in response"
            self._materialized_action = None
            return ""
        self._changes_summary = format_diff_summary(diffs)
        self._matched_diff_block_count = _matched_math_diff_block_count(self._parent, diffs)
        if self._matched_diff_block_count != self._diff_block_count:
            unmatched = self._matched_diff_block_count + 1
            self._mutation_error = (
                f"Diff SEARCH block {unmatched} of {self._diff_block_count} did not match "
                "the selected parent after preceding replacements"
            )
            self._materialized_action = None
            return ""
        child = apply_diff(self._parent, content)
        if child == self._parent:
            self._mutation_error = (
                "Diff SEARCH blocks did not match the selected parent; no changes were applied"
            )
            self._materialized_action = None
            return ""
        if len(child) > self._max_solution_length:
            self._mutation_error = (
                f"Materialized solution length {len(child)} exceeds the configured maximum "
                f"of {self._max_solution_length}"
            )
            self._materialized_action = None
            return ""
        self._materialized_action = f"<program>\n{child}\n</program>"
        return self._materialized_action

    def step(self, action: object) -> object:
        metadata = {
            "math_mutation_mode": "search_replace",
            "math_parent_program_id": self._parent_program_id,
            "math_parent_sha256": hashlib.sha256(self._parent.encode("utf-8")).hexdigest(),
            "math_raw_response_sha256": self._raw_response_sha256,
            "math_changes_summary": self._changes_summary,
            "math_mutation_error": self._mutation_error,
            "math_diff_block_count": self._diff_block_count,
            "math_matched_diff_block_count": self._matched_diff_block_count,
        }
        if self._mutation_error is not None:
            return EnvironmentTransition(
                observation=self._mutation_error,
                reward=0.0,
                done=True,
                success=False,
                response_format_valid=False,
                env_action_valid=False,
                termination_reason="invalid_diff",
                metadata=metadata,
                executed_action=None,
            )
        transition = self._environment.step(action)  # type: ignore[attr-defined]
        if not hasattr(transition, "metadata"):
            raise TypeError("Math diff Environment returned a transition without metadata")
        metadata = {**dict(transition.metadata), **metadata}
        return replace(
            transition,
            metadata=metadata,
            executed_action=self._materialized_action,
        )

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._environment, "terminate", None)
        if callable(terminate):
            terminate(reason)

    def close(self) -> None:
        close = getattr(self._environment, "close", None)
        if callable(close):
            close()


def _load_math_diff_tools() -> tuple[Any, Any, Any]:
    try:
        from skydiscover.utils.code_utils import (
            apply_diff,
            extract_diffs,
            format_diff_summary,
        )
    except ImportError as exc:
        raise RuntimeError("Math diff projection requires the pinned SkyDiscover extra") from exc
    return apply_diff, extract_diffs, format_diff_summary


def _matched_math_diff_block_count(
    original: str,
    diffs: Sequence[tuple[str, str]],
) -> int:
    """Count the exact sequential SEARCH matches without materializing a partial child."""

    result_lines = original.split("\n")
    matched = 0
    for search_text, replace_text in diffs:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")
        for index in range(len(result_lines) - len(search_lines) + 1):
            if result_lines[index : index + len(search_lines)] == search_lines:
                result_lines[index : index + len(search_lines)] = replace_lines
                matched += 1
                break
        else:
            break
    return matched


# ---- Cross-resource validation --------------------------------------------


def _validate_math_memory_composition(config: RunConfig) -> None:
    memory = config.memory
    if memory is None or memory.adapter != "math":
        return
    from alphaapollo.workflows.memory.math import validate_math_memory_composition

    try:
        validate_math_memory_composition(
            memory,
            workflow=config.workflow,
            environment_type=config.environment.type,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"invalid MathMemory composition: {exc}") from exc


@dataclass(frozen=True, slots=True)
class _ResolvedComposition:
    verifier_specs: dict[str, verifier_resources._AgentVerifierSpec | None]
    robotics: robot_resources._RoboticsEvaluationSpec | None = None
    runtimes: Mapping[str, runtime_resources._ResolvedRuntime] = field(default_factory=dict)


def _validate_composition_config(
    config: RunConfig,
) -> dict[str, verifier_resources._AgentVerifierSpec | None]:
    """Keep the shared validator's Verifier mapping interface."""

    return _resolve_composition_config(config).verifier_specs


def _resolve_composition_config(config: RunConfig) -> _ResolvedComposition:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    robotics = None
    if config.execution.mode == "robotics_evaluation":
        robotics = robot_resources._validate_robotics_evaluation_config(config)
        if config.workflow is None:
            return _ResolvedComposition(verifier_specs={}, robotics=robotics)
    runtimes = {
        name: runtime_resources._validate_runtime_resource(name, resource)
        for name, resource in config.runtimes.items()
    }
    _validate_math_memory_composition(config)
    if config.execution.mode == "workflow":
        _validate_environment_resource(config.environment)
        if (
            config.environment.type == "robotics"
            and config.environment.options["backend"]["type"] == "robodojo"
        ):
            if (
                config.execution.samples != 1
                or config.execution.limit != 1
                or config.execution.concurrency != 1
                or config.execution.resume
            ):
                raise ConfigError(
                    "RoboDojo native worker requires samples=1, limit=1, "
                    "concurrency=1, resume=false and a fresh worker for each run"
                )
            if (
                config.workflow is None
                or len(config.workflow.steps) != 1
                or config.workflow.steps[0].kind != "agent"
                or config.workflow.transitions
            ):
                raise ConfigError("RoboDojo diagnostic workflow must contain one agent step")
    for name, resource in config.verifiers.items():
        verifier_resources._validate_verifier_resource(name, resource, config)

    resolved = verifier_resources._resolve_verifier_specs(config)
    # This is a semantic fake-backend ambiguity, so classify it as a config
    # error before run_workflow creates a backend.
    verifier_resources._fake_verifier_formats(resolved)
    _validate_environment_requirement(config, resolved)
    runtimes = _validate_tool_composition(config, resolved, runtimes)
    if robotics is not None:
        robotics = replace(
            robotics,
            method=robot_methods._validate_robotics_workflow_options(
                config, resolved, runtime_specs=runtimes
            ),
        )
    return _ResolvedComposition(verifier_specs=resolved, robotics=robotics, runtimes=runtimes)


def _validate_environment_requirement(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> None:
    """Reject a missing Environment for a native Runtime.

    External runtimes may retain their self-owned tool loop under
    ``environment.type: none`` or route an exclusive bridge through the
    configured Runtime-owned Environment.
    """

    needed = runtime_resources._needed_runtime_keys(config, verifier_specs)
    for name in needed:
        resource = config.runtimes[name]
        if (
            resource.type != "external"
            or resource.options.get("environment_mode") not in FINAL_RESPONSE_MODES
        ):
            continue
        if (
            config.memory is None
            or config.memory.adapter != "math"
            or config.environment.type != "circle_packing"
        ):
            raise ConfigError(
                f"runtime {name!r} final_response mode requires MathMemory and "
                "environment.type='circle_packing'"
            )
        for role in config.workflow.roles:
            if (
                role.target == name
                and role.model is not None
                and role.model != resource.options["model"]
            ):
                raise ConfigError(
                    f"role {role.id!r}.model and runtime {name!r}.options.model must match "
                    "in final_response mode"
                )
    alphaapollo_runtimes = sorted(
        name for name in needed if config.runtimes[name].type == "alphaapollo"
    )
    if config.environment.type == "none":
        if alphaapollo_runtimes:
            raise ConfigError(
                "environment.type 'none' requires every referenced runtime to own its loop; "
                f"these need an Environment: {alphaapollo_runtimes}"
            )
        return


def _validate_tool_composition(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtime_specs: Mapping[str, runtime_resources._ResolvedRuntime],
) -> dict[str, runtime_resources._ResolvedRuntime]:
    runtime_names = runtime_resources._needed_runtime_keys(config, verifier_specs)
    native_names = [name for name in runtime_names if config.runtimes[name].type != "external"]
    schemas_by_runtime = {
        name: _runtime_tool_schemas(config, verifier_specs, name) for name in runtime_names
    }
    if config.environment.type in {"circle_packing", "text_only"} and any(
        schemas_by_runtime[name]
        for name in runtime_names
        if not (
            config.runtimes[name].type == "external"
            and config.runtimes[name].options.get("environment_mode") == "final_response_with_tools"
        )
    ):
        raise ConfigError("tools require environment.type='default'")
    if config.environment.type == "robotics":
        for name in runtime_names:
            tool_ids = runtime_resources._runtime_tool_ids(config, verifier_specs, name)
            if config.execution.mode == "workflow":
                robot_environment._robotics_provider_names(
                    config.environment.options, tool_ids, where=f"runtime {name!r}"
                )
            else:
                # Evaluation providers belong to driver/deployment configuration.
                # Their own resolver validates the dependencies of the role union.
                from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

                allowed = {spec.tool_id for spec in ROBOTICS_TOOL_SPECS}
                unsupported = sorted(set(tool_ids) - allowed)
                if unsupported:
                    raise ConfigError(
                        f"runtime {name!r} grants non-robotics tools to RobotEnvironment: "
                        f"{unsupported}"
                    )
    if _thaw_json(config.environment.options).get("tool_executor") == "regina":
        from alphaapollo.common.execution.tools.math import REGINA_TOOL_SPECS

        allowed = {spec.tool_id for spec in REGINA_TOOL_SPECS}
        for name in runtime_names:
            unsupported = sorted(
                set(runtime_resources._runtime_tool_ids(config, verifier_specs, name)) - allowed
            )
            if unsupported:
                raise ConfigError(
                    f"runtime {name!r} grants tools unsupported by the Regina executor: "
                    f"{unsupported}"
                )
    else:
        from alphaapollo.common.execution.tools.math import MATH_TOOL_DESCRIPTORS

        host_math_ids = {
            tool_id
            for tool_id, descriptor in MATH_TOOL_DESCRIPTORS.items()
            if descriptor.execution_kind != "sandbox"
        }
        sandbox_bound_names = runtime_names if config.environment.type != "none" else native_names
        for name in sandbox_bound_names:
            resource = config.runtimes[name]
            if (
                resource.type == "external"
                and resource.options.get("environment_mode") == "final_response_with_tools"
            ):
                continue
            unsupported = sorted(
                set(runtime_resources._runtime_tool_ids(config, verifier_specs, name)).intersection(
                    host_math_ids
                )
            )
            if unsupported:
                if config.runtimes[name].type == "external":
                    raise ConfigError(
                        f"external runtime {name!r} cannot route host Math tools "
                        f"{unsupported} through environment.type={config.environment.type!r}; "
                        "use environment.type='none' for the direct external-Agent MCP "
                        "bridge or the explicit Regina Environment"
                    )
                raise ConfigError(
                    f"native runtime {name!r} cannot safely execute host Math tools "
                    f"{unsupported}; use an external Agent MCP bridge or the explicit "
                    "legacy Regina Environment"
                )
    for name in native_names:
        sampling = runtime_specs[name].options["sampling"]
        if sampling.get("tool_choice") is not None and not schemas_by_runtime[name]:
            raise ConfigError(f"runtime {name!r}.options.sampling.tool_choice requires role tools")
    # Bind each validated Runtime once, after role and Verifier grants are known.
    return {
        name: runtime_resources._bind_runtime_tools(
            name,
            runtime_specs[name],
            runtime_resources._runtime_tool_ids(config, verifier_specs, name),
            environment_backed=config.environment.type != "none",
        )
        for name in runtime_names
    }


def validate_composition_config(config: RunConfig) -> None:
    """Validate all cross-resource contracts without retaining private specs."""

    _validate_composition_config(config)


def compose_resources(config: RunConfig) -> ExecutionResources:
    """Resolve one validated config into owned Runtime and Verifier registries."""

    if config.execution.mode != "workflow":
        raise ConfigError("compose_resources is defined only for Workflow execution")
    resolved = _resolve_composition_config(config)
    verifier_specs = resolved.verifier_specs
    workflow = Workflow.from_config(
        runtime_resources._effective_workflow_config(config, verifier_specs)
    )
    owned: list[object] = []
    try:
        environment_factory = _environment_factory(config.environment)
        needed_runtime_keys = runtime_resources._needed_runtime_keys(config, verifier_specs)
        runtimes: dict[str, object] = {}
        verifier_formats = verifier_resources._fake_verifier_formats(verifier_specs)
        for name in sorted(needed_runtime_keys):
            runtime, backend = runtime_resources._build_runtime(
                resolved.runtimes[name],
                environment_factory=(
                    None if config.environment.type == "none" else environment_factory
                ),
                verifier_formats=verifier_formats.get(name, {}),
                tools=_runtime_tool_schemas(config, verifier_specs, name),
            )
            owned.extend((backend, runtime))
            runtimes[name] = runtime

        verifiers: dict[str, object] = {}
        for name, spec in verifier_specs.items():
            resource = config.verifiers[name]
            verifier, dependencies = verifier_resources._build_verifier(resource, spec, runtimes)
            owned.extend(dependencies)
            owned.append(verifier)
            verifiers[name] = verifier
    except BaseException:
        lifecycle_resources._shutdown_resources(owned)
        raise
    return ExecutionResources(
        workflow=workflow,
        runtimes=runtimes,
        verifiers=verifiers,
        environment_factory=environment_factory,
        _owned=tuple(owned),
    )


def _validate_environment_resource(resource: ResourceConfig) -> None:
    if resource.type == "robotics":
        robot_environment._validate_robotics_environment_options(resource.options)
        return
    if resource.type not in {"circle_packing", "default", "text_only", "none"}:
        raise ConfigError(
            "environment.type must be 'circle_packing', 'default', 'robotics', "
            "'text_only', or 'none', "
            f"got {resource.type!r}"
        )
    environment_resources._validate_environment_resource(resource)


def _environment_factory(resource: ResourceConfig) -> Any:
    options = _thaw_json(resource.options)

    def create(task: object) -> environment_resources._OwnedEnvironment:
        if resource.type == "robotics":
            environment = robot_environment._robotics_environment(task, options)
        else:
            environment = environment_resources._build_environment(resource.type, options, task)
            if resource.type == "circle_packing":
                metadata = getattr(task, "metadata", {})
                projection = (
                    metadata.get("math_mutation_projection")
                    if isinstance(metadata, Mapping)
                    else None
                )
                if projection is not None:
                    if not isinstance(projection, Mapping):
                        raise ConfigError(
                            "math_mutation_projection task metadata must be a mapping"
                        )
                    environment = _MathDiffEnvironment(environment, projection)
        return environment_resources._OwnedEnvironment(environment)

    return create


def _runtime_tool_schemas(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[Mapping[str, Any], ...]:
    """Resolve Workflow tool grants through Common's canonical catalog."""

    from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs
    from alphaapollo.common.execution.tools.math import MATH_TOOL_SPECS, REGINA_TOOL_SPECS

    common_specs = (*list_tool_specs(include_internal=True), *MATH_TOOL_SPECS)

    if config.environment.type == "robotics":
        specs = robot_environment._robotics_tool_specs(config.environment.options)
        catalog = ToolCatalog((*common_specs, *specs))
    elif _thaw_json(config.environment.options).get("tool_executor") == "regina":
        catalog = ToolCatalog(REGINA_TOOL_SPECS)
    else:
        catalog = ToolCatalog(common_specs)
    return environment_resources._tool_schemas(
        catalog,
        runtime_resources._runtime_tool_ids(config, verifier_specs, runtime_name),
        runtime_name=runtime_name,
    )


def compose_robotics_evaluation_resources(
    config: RunConfig,
    *,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
) -> RobotEvaluationResources:
    """Acquire one run-scoped robotics method without resetting the simulator.

    ``root`` is the run root the caller resolved, which a ``workdir`` argument
    can move off ``output.directory``. Only memory reads it, and only so its
    journal stays with the run whose Episodes it describes.
    """

    if (
        config.workflow is not None
        and config.workflow.ensemble is not None
        and workflow_replica_index is None
    ):
        raise ConfigError(
            "compose one Robotics ensemble replica at a time; use "
            "run_robotics_evaluation for ensemble orchestration"
        )
    if workflow_replica_index is not None and (
        isinstance(workflow_replica_index, bool)
        or not isinstance(workflow_replica_index, int)
        or config.workflow is None
        or config.workflow.ensemble is None
        or not 0 <= workflow_replica_index < config.workflow.ensemble.replicas
    ):
        raise ConfigError("workflow_replica_index must select a configured ensemble replica")

    resolved = _resolve_composition_config(config)
    assert resolved.robotics is not None
    return robot_resources.compose_robotics_evaluation_resources(
        config,
        spec=resolved.robotics,
        verifier_specs=resolved.verifier_specs,
        root=root,
        workflow_replica_index=workflow_replica_index,
    )
