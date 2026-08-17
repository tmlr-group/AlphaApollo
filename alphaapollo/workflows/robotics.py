# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Robotics-specific resource validation and composition for Workflow runs.

Everything robotics lives here so the shared composition module
(:mod:`alphaapollo.workflows.resources`) keeps only a type-dispatch hook.
The shared module imports this one lazily at the ``environment.type ==
"robotics"`` branches; importing this module never pulls simulator
dependencies — the backends themselves import lazily.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.workflows.config import ConfigError, ResourceConfig
from alphaapollo.workflows.resources import (
    _closed_options,
    _non_empty_string,
    _positive_int,
    _shutdown_resources,
    _thaw_json,
)

__all__ = [
    "build_robotics_environment",
    "validate_robotics_environment_options",
]


class _ScriptedVLAProvider:
    def __init__(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-vla",
        model: str | None = None,
    ) -> None:
        from alphaapollo.common.execution.robotics import RobotAction

        try:
            self._actions = tuple(RobotAction(**_thaw_json(action)) for action in actions)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"environment fake VLA actions are invalid: {exc}") from exc
        if not self._actions:
            raise ConfigError("environment fake VLA actions must not be empty")
        self._provider = _non_empty_string(provider, "environment fake VLA provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake VLA model")

    def predict(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import VLARequest, VLAResult

        if not isinstance(request, VLARequest):
            raise TypeError("fake VLA provider expects VLARequest")
        return VLAResult(
            actions=self._actions[: request.max_actions],
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


class _ScriptedPerceptionProvider:
    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-perception",
        model: str | None = None,
    ) -> None:
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise ConfigError("environment fake perception items must be a sequence")
        if any(not isinstance(item, Mapping) for item in items):
            raise ConfigError("environment fake perception items must contain mappings")
        self._items = tuple(dict(item) for item in items)
        self._provider = _non_empty_string(provider, "environment fake perception provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake perception model")

    def inspect(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import (
            PerceptionRequest,
            PerceptionResult,
        )

        if not isinstance(request, PerceptionRequest):
            raise TypeError("fake perception provider expects PerceptionRequest")
        return PerceptionResult(
            items=self._items,
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


def validate_robotics_environment_options(value: object) -> None:
    options = _closed_options(
        value,
        allowed={
            "backend",
            "providers",
            "artifact_root",
            "max_turns",
            "max_episode_steps",
            "tool_timeout_s",
            "feedback_mode",
        },
        required={"backend", "providers"},
        where="environment.options",
    )
    for name in ("max_turns", "max_episode_steps"):
        if options.get(name) is not None:
            _positive_int(options[name], f"environment.options.{name}")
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
    _validate_robotics_backend(options["backend"], artifact_root=artifact_root)
    providers = _closed_options(
        options["providers"],
        allowed={"vla", "perception"},
        required={"vla", "perception"},
        where="environment.options.providers",
    )
    _validate_robotics_provider(providers["vla"], kind="vla")
    _validate_robotics_provider(providers["perception"], kind="perception")


def _validate_robotics_backend(value: object, *, artifact_root: object) -> None:
    """Validate a configured robotics backend without opening transports."""

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type == "fake":
        _fake_robot_backend(value)
        return
    if resource.type not in {"libero", "remote", "robocasa"}:
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or 'robocasa', "
            f"got {resource.type!r}"
        )
    if artifact_root is None:
        raise ConfigError(
            f"environment.options.artifact_root is required for a {resource.type} backend"
        )
    if resource.type == "robocasa":
        options = _closed_options(
            resource.options,
            allowed={"environment_version"},
            required=set(),
            where="environment.options.backend.options",
        )
        if "environment_version" in options:
            _non_empty_string(
                options["environment_version"],
                "environment.options.backend.options.environment_version",
            )
        return
    if resource.type == "libero":
        _validate_libero_backend_options(resource.options)
        return
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "timeout_s"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    _non_empty_string(options["endpoint"], "environment.options.backend.options.endpoint")
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(
            "environment.options.backend.options.timeout_s must be finite and positive"
        )


def _validate_libero_backend_options(value: object) -> None:
    """Validate the in-process LIBERO simulator options without importing LIBERO."""

    options = _closed_options(
        value,
        allowed={
            "camera_height",
            "camera_width",
            "max_episode_steps",
            "environment_version",
            "image_orientation",
            "settle_steps",
            "record_dir",
            "record_fps",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    for name in ("camera_height", "camera_width", "max_episode_steps", "record_fps"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )
    if "settle_steps" in options:
        candidate = options["settle_steps"]
        if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 0:
            raise ConfigError(
                "environment.options.backend.options.settle_steps must be a non-negative integer"
            )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    if "record_dir" in options:
        _non_empty_string(
            options["record_dir"],
            "environment.options.backend.options.record_dir",
        )
    if "image_orientation" in options and options["image_orientation"] not in {
        "raw",
        "upright",
        "rotate_180",
    }:
        raise ConfigError(
            "environment.options.backend.options.image_orientation must be "
            "'raw', 'upright', or 'rotate_180'"
        )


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


def _robot_observation(value: object, *, where: str) -> object:
    from alphaapollo.common.execution.robotics import RobotObservation

    raw = _closed_options(
        value,
        allowed={"state", "artifact_refs", "timestamp", "backend_metadata"},
        required={"state"},
        where=where,
    )
    try:
        return RobotObservation(
            state=raw["state"],
            artifact_refs=tuple(raw.get("artifact_refs", ())),
            timestamp=raw.get("timestamp", ""),
            backend_metadata=raw.get("backend_metadata", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _robot_transition(value: object, *, where: str) -> object:
    from alphaapollo.common.execution.robotics import RobotTransition

    raw = _closed_options(
        value,
        allowed={
            "observation",
            "steps_used",
            "terminated",
            "truncated",
            "success",
            "termination_reason",
            "info",
        },
        required={"observation", "steps_used", "terminated", "truncated", "success"},
        where=where,
    )
    try:
        return RobotTransition(
            observation=_robot_observation(raw["observation"], where=f"{where}.observation"),
            steps_used=raw["steps_used"],
            terminated=raw["terminated"],
            truncated=raw["truncated"],
            success=raw["success"],
            termination_reason=raw.get("termination_reason"),
            info=raw.get("info", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _fake_robot_backend(value: object) -> object:
    from alphaapollo.common.execution.robotics.backends import FakeBackend

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "fake":
        raise ConfigError("environment.options.backend.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"initial_observation", "transitions", "reset_info"},
        required={"initial_observation"},
        where="environment.options.backend.options",
    )
    transitions = options.get("transitions", ())
    if isinstance(transitions, (str, bytes)) or not isinstance(transitions, Sequence):
        raise ConfigError("environment.options.backend.options.transitions must be a sequence")
    return FakeBackend(
        initial_observation=_robot_observation(
            options["initial_observation"],
            where="environment.options.backend.options.initial_observation",
        ),
        transitions=tuple(
            _robot_transition(
                transition,
                where=f"environment.options.backend.options.transitions[{index}]",
            )
            for index, transition in enumerate(transitions)
        ),
        reset_info=options.get("reset_info", {}),
    )


def _libero_robot_backend(
    value: object,
    *,
    artifact_store: object,
) -> object:
    """Build the in-process LIBERO simulator backend at the composition boundary."""

    from alphaapollo.common.execution.robotics.backends import LiberoBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "libero":
        raise ConfigError("environment.options.backend.type must be 'libero'")
    _validate_libero_backend_options(resource.options)
    options = dict(resource.options)
    return LiberoBackend(
        artifact_store=artifact_store,
        camera_height=options.get("camera_height", 256),
        camera_width=options.get("camera_width", 256),
        max_episode_steps=options.get("max_episode_steps"),
        environment_version=options.get("environment_version"),
        image_orientation=options.get("image_orientation", "upright"),
        settle_steps=options.get("settle_steps", 0),
        record_dir=options.get("record_dir"),
        record_fps=options.get("record_fps", 20),
    )


def _remote_robot_backend(
    value: object,
) -> object:
    """Build the generic remote backend over the canonical HTTP RPC transport."""

    from alphaapollo.common.execution.robotics.backends import (
        HttpRobotRpcTransport,
        RemoteBackend,
    )

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "remote":
        raise ConfigError("environment.options.backend.type must be 'remote'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "timeout_s"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    endpoint = options["endpoint"]
    _non_empty_string(endpoint, "environment.options.backend.options.endpoint")
    timeout = options.get("timeout_s")
    transport = HttpRobotRpcTransport(
        endpoint,
        default_timeout_s=30.0 if timeout is None else float(timeout),
    )
    try:
        return RemoteBackend(
            transport,
            timeout_s=None if timeout is None else float(timeout),
        )
    except BaseException:
        transport.close()
        raise


def _robocasa_robot_backend(
    value: object,
    *,
    artifact_store: object,
) -> object:
    """Build the optional-dependency-free-at-import RoboCasa adapter."""

    from alphaapollo.common.execution.robotics.backends import RoboCasaBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "robocasa":
        raise ConfigError("environment.options.backend.type must be 'robocasa'")
    options = _closed_options(
        resource.options,
        allowed={"environment_version"},
        required=set(),
        where="environment.options.backend.options",
    )
    return RoboCasaBackend(
        artifact_store=artifact_store,
        environment_version=options.get("environment_version"),
    )


def _fake_vla_provider(value: object) -> _ScriptedVLAProvider:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "fake":
        raise ConfigError("environment.options.providers.vla.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"actions", "provider", "model"},
        required={"actions"},
        where="environment.options.providers.vla.options",
    )
    actions = options["actions"]
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ConfigError("environment.options.providers.vla.options.actions must be a sequence")
    if any(not isinstance(action, Mapping) for action in actions):
        raise ConfigError("environment fake VLA actions must contain mappings")
    return _ScriptedVLAProvider(
        actions,
        provider=options.get("provider", "fake-vla"),
        model=options.get("model"),
    )


def _fake_perception_provider(value: object) -> _ScriptedPerceptionProvider:
    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type != "fake":
        raise ConfigError("environment.options.providers.perception.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"items", "provider", "model"},
        required=set(),
        where="environment.options.providers.perception.options",
    )
    return _ScriptedPerceptionProvider(
        options.get("items", ()),
        provider=options.get("provider", "fake-perception"),
        model=options.get("model"),
    )


def _validate_robotics_provider(value: object, *, kind: str) -> None:
    resource = _nested_resource(value, where=f"environment.options.providers.{kind}")
    if resource.type == "fake":
        if kind == "vla":
            _fake_vla_provider(value)
        else:
            _fake_perception_provider(value)
        return
    if resource.type != "mcp":
        raise ConfigError(
            f"environment.options.providers.{kind}.type must be 'fake' or 'mcp', "
            f"got {resource.type!r}"
        )
    if kind == "vla":
        allowed = {"endpoint", "provider", "model", "tool_name", "timeout_s"}
        required = {"endpoint", "provider"}
    else:
        allowed = {
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        }
        required = {"endpoint", "provider"}
    options = _closed_options(
        resource.options,
        allowed=allowed,
        required=required,
        where=f"environment.options.providers.{kind}.options",
    )
    for name in ("endpoint", "provider"):
        _non_empty_string(
            options[name],
            f"environment.options.providers.{kind}.options.{name}",
        )
    if options.get("model") is not None:
        _non_empty_string(
            options["model"],
            f"environment.options.providers.{kind}.options.model",
        )
    for name in ("tool_name", "segment_tool_name", "detect_tool_name"):
        if options.get(name) is not None:
            _non_empty_string(
                options[name],
                f"environment.options.providers.{kind}.options.{name}",
            )
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(
            f"environment.options.providers.{kind}.options.timeout_s must be finite and positive"
        )


def _mcp_vla_provider(value: object) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPVLAProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "mcp":
        raise ConfigError("environment.options.providers.vla.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "provider", "model", "tool_name", "timeout_s"},
        required={"endpoint", "provider"},
        where="environment.options.providers.vla.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPVLAProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            tool_name=options.get("tool_name", "vla_act"),
        )
    except BaseException:
        client.close()
        raise


def _mcp_perception_provider(value: object) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPPerceptionProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type != "mcp":
        raise ConfigError("environment.options.providers.perception.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        },
        required={"endpoint", "provider"},
        where="environment.options.providers.perception.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPPerceptionProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            segment_tool_name=options.get("segment_tool_name", "segment"),
            detect_tool_name=options.get("detect_tool_name", "detect_objects"),
        )
    except BaseException:
        client.close()
        raise


def _robotics_vla_provider(value: object, *, artifact_store: object | None = None) -> object:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type == "fake":
        return _fake_vla_provider(value)
    if resource.type == "mcp":
        return _mcp_vla_provider(value)
    raise ConfigError(f"unsupported VLA provider type {resource.type!r}")


def _robotics_perception_provider(value: object, *, artifact_store: object | None = None) -> object:
    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type == "fake":
        return _fake_perception_provider(value)
    if resource.type == "mcp":
        return _mcp_perception_provider(value)
    raise ConfigError(f"unsupported perception provider type {resource.type!r}")


def build_robotics_environment(task: object, options: Mapping[str, Any]) -> object:
    from alphaapollo.common.environment.default import ExecutorToolBridge
    from alphaapollo.common.environment.robotics import RobotEnvironment
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.common.execution.tools.robotics import (
        ROBOTICS_TOOL_SPECS,
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )
    from alphaapollo.common.execution.workspace import ArtifactStore

    artifact_root = options.get("artifact_root")
    artifact_store = None
    if artifact_root is not None:
        artifact_store = ArtifactStore(Path(str(artifact_root)))
    backend_resource = _nested_resource(options["backend"], where="environment.options.backend")
    if backend_resource.type == "fake":
        backend = _fake_robot_backend(options["backend"])
    elif backend_resource.type == "libero":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a LIBERO backend")
        backend = _libero_robot_backend(options["backend"], artifact_store=artifact_store)
    elif backend_resource.type == "remote":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a remote backend")
        backend = _remote_robot_backend(options["backend"])
    elif backend_resource.type == "robocasa":
        if artifact_store is None:
            raise ConfigError(
                "environment.options.artifact_root is required for a RoboCasa backend"
            )
        backend = _robocasa_robot_backend(options["backend"], artifact_store=artifact_store)
    else:  # validation normally catches this; keep the factory defensive for direct callers.
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or 'robocasa', "
            f"got {backend_resource.type!r}"
        )
    resources: list[object] = [backend]
    try:
        providers = dict(options["providers"])
        vla_provider = _robotics_vla_provider(providers["vla"], artifact_store=artifact_store)
        resources.append(vla_provider)
        perception_provider = _robotics_perception_provider(
            providers["perception"], artifact_store=artifact_store
        )
        resources.append(perception_provider)
        executor = RoboticsToolExecutor(
            build_robotics_tool_executors(
                vla_provider=vla_provider,
                perception_provider=perception_provider,
                backend=backend,
            )
        )
        resources = [backend, executor]
        allowed_tools = tuple(getattr(task, "tools", ()) or ())
        bridge = ExecutorToolBridge(
            executor,
            allowed_tool_ids=allowed_tools,
        )
        return RobotEnvironment(
            backend=backend,
            tool_bridge=bridge,
            # Argument validation stays a precondition of execution; the
            # environment resolves requests through the catalog before
            # dispatch, keeping the shared bridge robotics-free.
            catalog=ToolCatalog(ROBOTICS_TOOL_SPECS),
            max_turns=options.get("max_turns"),
            max_episode_steps=options.get("max_episode_steps"),
            tool_timeout_s=options.get("tool_timeout_s"),
            feedback_mode=options.get("feedback_mode", "differentiated"),
            load_artifact=None if artifact_store is None else artifact_store.get,
        )
    except BaseException:
        _shutdown_resources(resources)
        raise


def robot_task_envelope(
    task_payload: Mapping[str, Any],
    *,
    problem: str,
    index: int,
    error: type[Exception],
) -> dict[str, Any]:
    """Reshape a prepared ``env_payload`` into the #260 robot-task envelope.

    Per #260 the private env_payload names the robot benchmark and simulator
    checkout itself; ``source_id`` stays dataset provenance and must not be
    treated as an alias for either. Both identity fields are required
    non-empty at load time: tolerating an empty value only defers the failure
    to episode init, where it aborts the whole batch instead of one record.
    """

    payload = dict(task_payload)
    benchmark = payload.pop("benchmark", None)
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise error(
            f"prepared robotics record {index} needs a non-empty 'benchmark' in its env_payload"
        )
    environment_version = payload.pop("environment_version", "")
    if not isinstance(environment_version, str) or not environment_version.strip():
        raise error(
            f"prepared robotics record {index} needs a non-empty "
            "'environment_version' in its env_payload"
        )
    return {
        "instruction": problem,
        "benchmark": benchmark.strip(),
        "environment_version": environment_version,
        "backend_metadata": payload,
    }


def robotics_tool_catalog() -> Any:
    """The full catalog a robotics run resolves against: base + robotics specs."""

    from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs
    from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

    return ToolCatalog((*list_tool_specs(include_internal=True), *ROBOTICS_TOOL_SPECS))


def validate_robotics_tool_grants(runtime_name: str, tool_ids: Sequence[str]) -> None:
    """Refuse tool grants RobotEnvironment cannot execute."""

    from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

    allowed = {spec.tool_id for spec in ROBOTICS_TOOL_SPECS}
    unsupported = sorted(set(tool_ids) - allowed)
    if unsupported:
        raise ConfigError(
            f"runtime {runtime_name!r} grants non-robotics tools to RobotEnvironment: {unsupported}"
        )
