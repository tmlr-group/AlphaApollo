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


"""Bind ordinary Workflow tasks to owned RobotEnvironments and providers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.workflows._resources import lifecycle as lifecycle_resources
from alphaapollo.workflows._robotics import backends as robot_backends
from alphaapollo.workflows._robotics import providers as robot_providers
from alphaapollo.workflows.config import (
    ConfigError,
    _closed_options,
    _nested_resource,
    _non_empty_string,
    _positive_int,
)

_ROBOCASA_EVALUATION_REQUIRED = (
    "The built-in RoboCasa backend requires execution.mode='robotics_evaluation' "
    "to use the sampled reset instruction; ordinary Workflow tasks cannot own this backend"
)

_ROBOT_TASK_ENVELOPE_FIELDS = frozenset(
    {"instruction", "benchmark", "environment_version", "backend_metadata"}
)


def _validate_robotics_environment_options(value: object) -> None:
    options = _closed_options(
        value,
        allowed={
            "backend",
            "providers",
            "artifact_root",
            "max_turns",
            "max_episode_steps",
            "simulator_seed",
            "tool_timeout_s",
            "feedback_mode",
        },
        required={"backend"},
        where="environment.options",
    )
    backend = _nested_resource(options["backend"], where="environment.options.backend")
    if backend.type == "robocasa":
        raise ConfigError(_ROBOCASA_EVALUATION_REQUIRED)
    for name in ("max_turns", "max_episode_steps"):
        if options.get(name) is not None:
            _positive_int(options[name], f"environment.options.{name}")
    simulator_seed = options.get("simulator_seed")
    if simulator_seed is not None and (
        isinstance(simulator_seed, bool)
        or not isinstance(simulator_seed, int)
        or simulator_seed < 0
    ):
        raise ConfigError("environment.options.simulator_seed must be a non-negative integer")
    timeout = options.get("tool_timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("environment.options.tool_timeout_s must be finite and positive")
    feedback_mode = options.get("feedback_mode", "differentiated")
    if feedback_mode not in {"differentiated", "generic", "missing"}:
        raise ConfigError(
            "environment.options.feedback_mode must be differentiated, generic, or missing"
        )
    artifact_root = options.get("artifact_root")
    if artifact_root is not None:
        _non_empty_string(artifact_root, "environment.options.artifact_root")
    robot_backends._validate_robotics_backend(options["backend"], artifact_root=artifact_root)
    providers = _closed_options(
        options.get("providers", {}),
        allowed={"vla", "perception"},
        required=set(),
        where="environment.options.providers",
    )
    for kind, resource in providers.items():
        robot_providers._validate_robotics_provider(resource, kind=kind)
    if "vla" in providers:
        backend_type = _nested_resource(options["backend"], where="backend").type
        provider_type = _nested_resource(providers["vla"], where="providers.vla").type
        if (provider_type == "robodojo_openpi" and backend_type != "robodojo") or (
            backend_type == "robodojo" and provider_type not in {"robodojo_openpi", "fake"}
        ):
            raise ConfigError(
                "RoboDojo native pi05 provider must be paired with a RoboDojo backend"
            )


def _robotics_tool_specs(options: Mapping[str, Any]) -> tuple:
    """One schema recipe for runtime advertising and Environment validation."""
    from alphaapollo.common.execution.tools.robotics import (
        ROBOTICS_TOOL_SPECS,
        PerceptionCapabilities,
        perception_tool_spec,
        vla_act_spec,
    )
    from alphaapollo.common.execution.tools.robotics.control_arm import control_arm_spec

    configured = options.get("providers", {}).get("perception")
    capabilities = (
        PerceptionCapabilities()
        if configured is None
        else robot_providers._perception_spec(configured).capabilities
    )
    backend = _nested_resource(options["backend"], where="environment.options.backend")
    return tuple(
        control_arm_spec(("left", "right"))
        if backend.type == "robodojo" and spec.tool_id == "control_arm"
        else vla_act_spec(max_actions_limit=10)
        if backend.type == "robodojo" and spec.tool_id == "vla_act"
        else perception_tool_spec(spec, capabilities)
        for spec in ROBOTICS_TOOL_SPECS
    )


def _robotics_provider_names(
    options: Mapping[str, Any], tool_ids: Sequence[str], *, where: str
) -> tuple[str, ...]:
    """Check the grant's dependencies before any backend or transport is acquired."""

    from alphaapollo.common.execution.tools.robotics import (
        DETECT_OBJECTS_SPEC,
        ROBOTICS_TOOL_SPECS,
        SEGMENT_SPEC,
    )

    granted = set(tool_ids)
    unsupported = sorted(granted - {spec.tool_id for spec in ROBOTICS_TOOL_SPECS})
    if unsupported:
        raise ConfigError(f"{where} grants non-robotics tools to RobotEnvironment: {unsupported}")
    needed = []
    if "vla_act" in granted:
        needed.append("vla")
    if granted.intersection({SEGMENT_SPEC.tool_id, DETECT_OBJECTS_SPEC.tool_id}):
        needed.append("perception")
    configured = options.get("providers", {})
    for kind in needed:
        if kind not in configured:
            raise ConfigError(f"{where} requires environment.options.providers.{kind}")
    if "vla" in needed:
        backend = _nested_resource(options["backend"], where="environment.options.backend")
        vla = _nested_resource(configured["vla"], where="environment.options.providers.vla")
        if backend.type == "libero" and vla.type == "mcp":
            # Native facts are available only after reset. The provider's
            # declaration is available now, before any simulator/transport opens.
            if robot_providers._vla_action_layout(vla.options) is None:
                raise ConfigError(
                    f"{where} requires environment.options.providers.vla.options.action_layout "
                    f"for the {backend.type} backend; declare the MCP service's action semantics"
                )
    return tuple(needed)


def _robotics_nonnegative_int(value: object, *, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{where} must be a non-negative int")
    return value


def _public_robot_instruction(task: object) -> str:
    """Return the task instruction the Environment validates against.

    Memory is an agent-facing context layer: the executor appends recalled
    evidence to ``AgentTask.prompt`` and keeps the unaugmented public
    instruction in ``metadata['environment_user_prompt']`` for exactly this
    purpose, so enabling memory never reads as a changed task definition. Same
    key and same fallback as ``invoke_environment_init``.
    """

    metadata = getattr(task, "metadata", None)
    public = metadata.get("environment_user_prompt") if isinstance(metadata, Mapping) else None
    if public is None:
        public = getattr(task, "prompt", None)
    return _non_empty_string(public, "robotics task.prompt")


def _bind_robot_episode(task: object, options: Mapping[str, Any], backend: object) -> object:
    """Consume private prepared-task data and return one public episode handle."""

    from alphaapollo.common.execution.robotics import (
        BackendRobotEpisode,
        EpisodeResetContext,
        RobotTask,
    )

    task_payload = getattr(task, "task_payload", None)
    if not isinstance(task_payload, Mapping):
        raise ConfigError("robotics task_payload must be a mapping")
    nested = task_payload.get("backend_metadata", {})
    if nested is None:
        nested = {}
    if not isinstance(nested, Mapping):
        raise ConfigError("robotics task_payload.backend_metadata must be a mapping")
    flat = {
        key: value for key, value in task_payload.items() if key not in _ROBOT_TASK_ENVELOPE_FIELDS
    }
    duplicate_fields = sorted(set(nested).intersection(flat), key=repr)
    if duplicate_fields:
        raise ConfigError(
            "robotics task payload metadata fields must not appear both flat and inside "
            f"backend_metadata: {duplicate_fields}"
        )
    backend_metadata = {**dict(nested), **flat}
    initial_state_index = backend_metadata.pop("initial_state_index", None)
    payload_simulator_seed = backend_metadata.pop("simulator_seed", None)

    instruction = _public_robot_instruction(task)
    payload_instruction = task_payload.get("instruction")
    if (
        payload_instruction is not None
        and _non_empty_string(payload_instruction, "robotics task_payload.instruction")
        != instruction
    ):
        raise ConfigError("robotics task_payload.instruction must match task.prompt")
    benchmark = _non_empty_string(
        task_payload.get("benchmark"), "robotics task_payload.benchmark"
    ).strip()
    benchmark_key = benchmark.lower()
    # RoboCasa checks its official registry horizon in the harness backend.
    # Other backends leave the prepared budget to RobotEnvironment alone.
    if benchmark_key != "robocasa":
        backend_metadata.pop("max_episode_steps", None)

    # Simulator identity is evaluator-owned: it comes only from the prepared
    # payload or explicit environment configuration, never from the runtime's
    # model-sampling seed (#83d650c).
    payload_seed = _robotics_nonnegative_int(
        payload_simulator_seed,
        where="robotics task_payload.simulator_seed",
    )
    configured_seed = _robotics_nonnegative_int(
        options.get("simulator_seed"),
        where="environment.options.simulator_seed",
    )
    if payload_seed is not None and configured_seed is not None and payload_seed != configured_seed:
        raise ConfigError(
            "robotics task_payload.simulator_seed conflicts with environment.options.simulator_seed"
        )
    simulator_seed = payload_seed if payload_seed is not None else configured_seed
    if simulator_seed is None:
        raise ConfigError(
            "robotics simulator seed is required in task_payload or environment options"
        )

    if initial_state_index is None:
        if benchmark_key in {"libero", "liberopro"}:
            raise ConfigError("LIBERO task_payload.initial_state_index is required")
        if benchmark_key == "robodojo":
            raise ConfigError("RoboDojo task_payload.initial_state_index (layout ID) is required")
        initial_state_index = 0
    initial_state_index = _robotics_nonnegative_int(
        initial_state_index,
        where="robotics task_payload.initial_state_index",
    )
    assert initial_state_index is not None
    task_id = _non_empty_string(getattr(task, "task_id", None), "robotics task.task_id")
    environment_version = _non_empty_string(
        task_payload.get("environment_version"),
        "robotics task_payload.environment_version",
    ).strip()
    public_metadata = getattr(task, "metadata", {})
    if not isinstance(public_metadata, Mapping):
        raise ConfigError("robotics task.metadata must be a mapping")
    episode_id = str(public_metadata.get("session_id", task_id))
    return BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id=task_id,
            benchmark=benchmark,
            instruction=instruction,
            environment_version=environment_version,
            backend_metadata=backend_metadata,
        ),
        reset_context=EpisodeResetContext(
            episode_id=episode_id,
            initial_state_index=initial_state_index,
            simulator_seed=simulator_seed,
        ),
    )


def _resolve_robot_horizon(
    task_payload: Mapping[str, Any],
    options: Mapping[str, Any],
) -> int | None:
    """Resolve the episode horizon from the run options and prepared payload.

    A prepared payload may pin ``max_episode_steps``. The prepared budget
    reaches RobotEnvironment, while RoboCasa also verifies the native harness
    horizon. Conflicting explicit run configuration fails closed, mirroring
    ``simulator_seed``.
    """

    configured = options.get("max_episode_steps")
    # The loader normalizes prepared fields under backend_metadata; direct
    # payloads may carry the horizon flat. Accept either, refuse both.
    flat_value = task_payload.get("max_episode_steps")
    nested = task_payload.get("backend_metadata")
    nested_value = nested.get("max_episode_steps") if isinstance(nested, Mapping) else None
    if flat_value is not None and nested_value is not None:
        raise ConfigError(
            "robotics task_payload.max_episode_steps must not appear both flat and "
            "inside backend_metadata"
        )
    payload_value = flat_value if flat_value is not None else nested_value
    if payload_value is None:
        return configured
    if isinstance(payload_value, bool) or not isinstance(payload_value, int) or payload_value < 1:
        raise ConfigError("robotics task_payload.max_episode_steps must be a positive integer")
    if configured is not None and configured != payload_value:
        raise ConfigError(
            "robotics task_payload.max_episode_steps conflicts with "
            "environment.options.max_episode_steps"
        )
    return payload_value


def _robotics_environment(task: object, options: Mapping[str, Any]) -> object:
    from alphaapollo.common.environment.default import ExecutorToolBridge
    from alphaapollo.common.environment.robotics import RobotEnvironment
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.common.execution.tools.robotics import (
        OBSERVATION_TOOL_SPECS,
        PerceptionCapabilities,
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )
    from alphaapollo.common.execution.workspace import ArtifactStore

    backend_resource = _nested_resource(options["backend"], where="environment.options.backend")
    if backend_resource.type == "robocasa":
        raise ConfigError(_ROBOCASA_EVALUATION_REQUIRED)

    task_payload = getattr(task, "task_payload", {})
    if isinstance(task_payload, Mapping) and task_payload.get("benchmark") in {
        "libero",
        "liberopro",
        "robocasa",
    }:
        metadata = task_payload.get("backend_metadata")
        if task_payload.get("protocol") == "openpi" or (
            isinstance(metadata, Mapping) and metadata.get("protocol") == "openpi"
        ):
            raise ConfigError(
                "OpenPI robotics task streams require execution.mode='robotics_evaluation' "
                "to schedule contiguous resets"
            )

    allowed_tools = tuple(getattr(task, "tools", ()) or ())
    provider_names = _robotics_provider_names(options, allowed_tools, where="robotics task.tools")
    configured_perception = options.get("providers", {}).get("perception")
    perception_spec = (
        None
        if configured_perception is None
        else robot_providers._perception_spec(configured_perception)
    )
    perception_capabilities = (
        PerceptionCapabilities() if perception_spec is None else perception_spec.capabilities
    )
    artifact_root = options.get("artifact_root")
    artifact_store = None
    if artifact_root is not None:
        artifact_store = ArtifactStore(Path(str(artifact_root)))
    if backend_resource.type == "fake":
        backend = robot_backends._fake_robot_backend(options["backend"])
    elif backend_resource.type == "libero":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a LIBERO backend")
        backend = robot_backends._libero_robot_backend(
            options["backend"], artifact_store=artifact_store
        )
    elif backend_resource.type == "remote":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a remote backend")
        backend = robot_backends._remote_robot_backend(options["backend"])
    elif backend_resource.type == "robodojo":
        backend = robot_backends._robodojo_robot_backend(
            options["backend"], artifact_store=artifact_store
        )
    else:  # validation normally catches this; keep the factory defensive for direct callers.
        raise ConfigError(
            "ordinary Workflow environment.options.backend.type must be 'fake', "
            f"'libero', 'remote', or 'robodojo', got {backend_resource.type!r}"
        )
    resources: list[object] = [backend]
    try:
        episode = _bind_robot_episode(task, options, backend)
        resources = [episode]
        providers = options.get("providers", {})
        vla_provider = None
        if "vla" in provider_names:
            vla_provider = robot_providers._robotics_vla_provider(
                providers["vla"],
                load_artifact=None if artifact_store is None else artifact_store.get,
            )
            resources.append(vla_provider)
        perception_provider = None
        if "perception" in provider_names:
            assert perception_spec is not None
            perception_provider = perception_spec.build()
            resources.append(perception_provider)
        executor = RoboticsToolExecutor(
            build_robotics_tool_executors(
                tool_ids=allowed_tools,
                vla_provider=vla_provider,
                perception_provider=perception_provider,
                perception_capabilities=perception_capabilities,
                perception_provider_identity=(
                    None if perception_spec is None else perception_spec.identity()
                ),
                episode=episode,
                **(
                    {"vla_default_max_actions": 10, "vla_max_actions_limit": 10}
                    if backend_resource.type == "robodojo"
                    else {}
                ),
            ),
            enforce_action_capabilities=backend_resource.type == "libero",
        )
        resources = [episode, executor]
        # Keep ordinary tools visible for the bridge's established permission
        # refusal. Local observation and direct-pose feedback require a grant.
        task_scoped_tool_ids = {spec.tool_id for spec in OBSERVATION_TOOL_SPECS} | {
            "control_arm",
            "control_body",
        }
        environment_specs = tuple(
            spec
            for spec in _robotics_tool_specs(options)
            if spec.tool_id not in task_scoped_tool_ids or spec.tool_id in allowed_tools
        )
        bridge = ExecutorToolBridge(
            executor,
            allowed_tool_ids=allowed_tools,
        )
        task_payload = getattr(task, "task_payload", {})
        assert isinstance(task_payload, Mapping)
        return RobotEnvironment(
            episode=episode,
            # The public task instruction, not the agent-facing prompt: memory
            # recall is appended to AgentTask.prompt, and init() checks this
            # value against the EnvironmentContext user_prompt the runtime
            # takes from the same metadata key.
            instruction=_public_robot_instruction(task),
            task_id=_non_empty_string(getattr(task, "task_id", None), "robotics task.task_id"),
            benchmark=_non_empty_string(
                task_payload.get("benchmark"), "robotics task_payload.benchmark"
            ),
            tool_bridge=bridge,
            # Argument validation stays a precondition of execution; the
            # environment resolves requests through the catalog before
            # dispatch, keeping the shared bridge robotics-free.
            catalog=ToolCatalog(environment_specs),
            max_turns=options.get("max_turns"),
            max_episode_steps=_resolve_robot_horizon(task_payload, options),
            tool_timeout_s=options.get("tool_timeout_s"),
            feedback_mode=options.get("feedback_mode", "differentiated"),
            load_artifact=None if artifact_store is None else artifact_store.get,
        )
    except BaseException:
        lifecycle_resources._shutdown_resources(resources)
        raise
