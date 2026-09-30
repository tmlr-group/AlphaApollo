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

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS as PROFILE_OWNED_OPTION_KEYS,
)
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


def _validate_composition_config(
    config: RunConfig,
) -> dict[str, verifier_resources._AgentVerifierSpec | None]:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    if config.execution.mode == "robotics_evaluation":
        robot_resources._validate_robotics_evaluation_config(config)
        if config.workflow is None:
            return {}
    for name, resource in config.runtimes.items():
        runtime_resources._validate_runtime_resource(name, resource)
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
    _validate_tool_composition(config, resolved)
    if config.execution.mode == "robotics_evaluation":
        robot_methods._validate_robotics_workflow_options(config, resolved)
    return resolved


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
) -> None:
    runtime_names = runtime_resources._needed_runtime_keys(config, verifier_specs)
    native_names = [name for name in runtime_names if config.runtimes[name].type != "external"]
    schemas_by_runtime = {
        name: _runtime_tool_schemas(config, verifier_specs, name) for name in runtime_names
    }
    if config.environment.type in {"circle_packing", "text_only"} and any(
        schemas_by_runtime[name] for name in runtime_names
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
    for name in native_names:
        sampling = dict(_thaw_json(config.runtimes[name].options).get("sampling", {}))
        if sampling.get("tool_choice") is not None and not schemas_by_runtime[name]:
            raise ConfigError(f"runtime {name!r}.options.sampling.tool_choice requires role tools")
    for name in runtime_names:
        resource = config.runtimes[name]
        if resource.type != "external":
            continue
        where = f"runtimes.{name}"
        # Session keywords belong to the selected agent, and a bridged session
        # is shaped by the grants resolved above, so bind it here: a typo or an
        # agent that cannot serve the requested tools is a configuration error,
        # not a TypeError at the first subprocess.
        runtime_resources._probe_external_session(
            _thaw_json(resource.options)["agent"],
            runtime_resources._external_session_options(
                resource,
                runtime_resources._runtime_tool_ids(config, verifier_specs, name),
                where=where,
                environment_backed=config.environment.type != "none",
            ),
            where=f"{where}.options.session",
        )


def validate_composition_config(config: RunConfig) -> None:
    """Validate all cross-resource contracts without retaining private specs."""

    _validate_composition_config(config)


def compose_resources(config: RunConfig) -> ExecutionResources:
    """Resolve one validated config into owned Runtime and Verifier registries."""

    if config.execution.mode != "workflow":
        raise ConfigError("compose_resources is defined only for Workflow execution")
    verifier_specs = _validate_composition_config(config)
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
                name,
                config.runtimes[name],
                environment_factory=(
                    None if config.environment.type == "none" else environment_factory
                ),
                verifier_formats=verifier_formats.get(name, {}),
                tools=_runtime_tool_schemas(config, verifier_specs, name),
                tool_ids=runtime_resources._runtime_tool_ids(config, verifier_specs, name),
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
        return environment_resources._OwnedEnvironment(environment)

    return create


def _runtime_tool_schemas(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[Mapping[str, Any], ...]:
    """Resolve Workflow tool grants through Common's canonical catalog."""

    from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs

    if config.environment.type == "robotics":
        specs = robot_environment._robotics_tool_specs(config.environment.options)
        catalog = ToolCatalog((*list_tool_specs(include_internal=True), *specs))
    else:
        catalog = ToolCatalog()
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

    verifier_specs = _validate_composition_config(config)
    return robot_resources.compose_robotics_evaluation_resources(
        config,
        verifier_specs=verifier_specs,
        root=root,
        workflow_replica_index=workflow_replica_index,
    )
