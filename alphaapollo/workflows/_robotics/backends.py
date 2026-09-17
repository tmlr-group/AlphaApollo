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


"""Validate and construct Robotics simulator and remote backends."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.workflows.config import (
    ConfigError,
    _closed_options,
    _nested_resource,
    _non_empty_string,
    _thaw_json,
)


def _validate_robotics_backend(value: object, *, artifact_root: object) -> None:
    """Validate a configured robotics backend without opening transports."""

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type == "fake":
        _fake_robot_backend_spec(value)
        return
    if resource.type not in {"libero", "remote", "robocasa", "harness", "robomme"}:
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or "
            f"'robocasa', got {resource.type!r}"
        )
    if artifact_root is None:
        raise ConfigError(
            f"environment.options.artifact_root is required for a {resource.type} backend"
        )
    if resource.type == "harness":
        _validate_libero_backend_options(resource.options)
        return
    if resource.type == "robomme":
        _closed_options(
            resource.options,
            allowed=set(),
            required=set(),
            where="environment.options.backend.options",
        )
        return
    if resource.type == "robocasa":
        _validate_robocasa_backend_options(resource.options)
        return
    if resource.type == "libero":
        _validate_libero_backend_options(resource.options)
        return
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "timeout_s", "version", "adapter"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    _non_empty_string(options["endpoint"], "environment.options.backend.options.endpoint")
    version = options.get("version", 1)
    if type(version) is not int or version not in {1, 2}:
        raise ConfigError("environment.options.backend.options.version must be 1 or 2")
    if "adapter" in options:
        if options["adapter"] != "harness":
            raise ConfigError("native was removed; remote adapter must be 'harness'")
        if version != 2:
            raise ConfigError("remote adapter selection requires protocol version=2")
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


def _validate_enable_depth(options: Mapping[str, Any]) -> None:
    """Reject a non-bool ``enable_depth`` before a backend renders anything.

    The option gates live metric depth, which the geometry tools need. Accepting
    a truthy non-bool here would let a config read as enabling depth while the
    backend received something it never promised to honour.
    """

    if "enable_depth" not in options:
        return
    if not isinstance(options["enable_depth"], bool):
        raise ConfigError("environment.options.backend.options.enable_depth must be a boolean")


def _validate_robocasa_backend_options(value: object) -> None:
    """Validate the in-process RoboCasa simulator options without importing robocasa."""

    options = _closed_options(
        value,
        allowed={"camera_height", "camera_width", "environment_version", "enable_depth"},
        required=set(),
        where="environment.options.backend.options",
    )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    _validate_enable_depth(options)
    for name in ("camera_height", "camera_width"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )


def _validate_libero_backend_options(value: object) -> None:
    """Validate the in-process LIBERO simulator options without importing LIBERO."""

    if isinstance(value, Mapping):
        migrations = {
            "max_episode_steps": "environment.options.max_episode_steps",
            "settle_steps": "the selected evaluation Profile/evaluator",
            "image_orientation": "the VLA adapter",
        }
        for name, owner in migrations.items():
            if name in value:
                raise ConfigError(
                    "environment.options.backend.options."
                    f"{name} is no longer owned by LiberoBackend; configure it in {owner}"
                )

    options = _closed_options(
        value,
        allowed={
            "camera_height",
            "camera_width",
            "environment_version",
            "asset_root",
            "record_dir",
            "record_fps",
            "enable_depth",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    _validate_enable_depth(options)
    for name in ("camera_height", "camera_width", "record_fps"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    if "asset_root" in options:
        _non_empty_string(options["asset_root"], "environment.options.backend.options.asset_root")
    if "record_dir" in options:
        _non_empty_string(
            options["record_dir"],
            "environment.options.backend.options.record_dir",
        )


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


def _fake_robot_backend_spec(value: object) -> tuple[object, tuple[object, ...], object]:
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "fake":
        raise ConfigError("environment.options.backend.type currently must be 'fake'")
    # The frozen options carry tuples where the config declared arrays; the
    # observation records require JSON values, so thaw before building them
    # (any realistic proprio vector otherwise fails composition).
    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"initial_observation", "transitions", "reset_info"},
        required={"initial_observation"},
        where="environment.options.backend.options",
    )
    transitions = options.get("transitions", ())
    if isinstance(transitions, (str, bytes)) or not isinstance(transitions, Sequence):
        raise ConfigError("environment.options.backend.options.transitions must be a sequence")
    observation = _robot_observation(
        options["initial_observation"],
        where="environment.options.backend.options.initial_observation",
    )
    parsed_transitions = tuple(
        _robot_transition(
            transition,
            where=f"environment.options.backend.options.transitions[{index}]",
        )
        for index, transition in enumerate(transitions)
    )
    return observation, parsed_transitions, options.get("reset_info", {})


def _fake_robot_backend(value: object) -> object:
    from alphaapollo.common.execution.robotics.backends import FakeBackend

    observation, transitions, reset_info = _fake_robot_backend_spec(value)
    return FakeBackend(
        initial_observation=observation,
        transitions=transitions,
        reset_info=reset_info,
    )


def _libero_robot_backend(
    value: object,
    *,
    artifact_store: object,
    camera_height: int | None = None,
    camera_width: int | None = None,
    benchmark: str = "libero",
    seed_scope: str = "task_environment",
    gripper_rule: str = "continuous",
) -> object:
    """Build the in-process LIBERO simulator backend at the composition boundary."""

    from alphaapollo.common.execution.robotics.backends.libero import LiberoBackend
    from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "libero":
        raise ConfigError("environment.options.backend.type must be 'libero'")
    _validate_libero_backend_options(resource.options)
    options = dict(resource.options)
    kind = LiberoProBackend if benchmark == "liberopro" else LiberoBackend
    return kind(
        seed_scope=seed_scope,
        gripper_rule=gripper_rule,
        artifact_store=artifact_store,
        camera_height=(
            options.get("camera_height", 256) if camera_height is None else camera_height
        ),
        camera_width=(options.get("camera_width", 256) if camera_width is None else camera_width),
        environment_version=options.get("environment_version"),
        asset_root=options.get("asset_root"),
        record_dir=options.get("record_dir"),
        record_fps=options.get("record_fps", 20),
        enable_depth=options.get("enable_depth", False),
    )


def _robocasa_robot_backend(
    value: object,
    *,
    artifact_store: object,
    camera_height: int | None = None,
    camera_width: int | None = None,
) -> object:
    """Build the in-process RoboCasa simulator backend at the composition boundary."""

    from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "robocasa":
        raise ConfigError("environment.options.backend.type must be 'robocasa'")
    _validate_robocasa_backend_options(resource.options)
    options = dict(resource.options)
    # Evaluation composition passes the Profile's pinned resolution through
    # the keyword arguments; direct and agent-path callers default to the
    # adjudicated official eval resolution (UPSTREAM.md), mirroring LIBERO.
    return RoboCasaBackend(
        artifact_store=artifact_store,
        camera_height=(
            options.get("camera_height", 256) if camera_height is None else camera_height
        ),
        camera_width=(options.get("camera_width", 256) if camera_width is None else camera_width),
        environment_version=options.get("environment_version"),
        enable_depth=options.get("enable_depth", False),
    )


def _remote_robot_backend(
    value: object,
    *,
    artifact_store: object = None,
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
        allowed={"endpoint", "timeout_s", "version", "adapter"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    endpoint = options["endpoint"]
    _non_empty_string(endpoint, "environment.options.backend.options.endpoint")
    adapter = options.get("adapter")
    if "adapter" in options:
        if adapter != "harness":
            raise ConfigError("native was removed; remote adapter must be 'harness'")
        if options.get("version", 1) != 2:
            raise ConfigError("remote adapter selection requires protocol version=2")
    timeout = options.get("timeout_s")
    transport = HttpRobotRpcTransport(
        endpoint,
        default_timeout_s=30.0 if timeout is None else float(timeout),
    )
    backend = None
    try:
        backend = RemoteBackend(
            transport,
            timeout_s=None if timeout is None else float(timeout),
            version=options.get("version", 1),
            artifact_store=artifact_store,
        )
        if adapter is not None:
            capabilities = backend.probe()
            benchmark = capabilities.get("benchmark")
            expected = "harness"
            if (
                benchmark not in {"libero", "liberopro", "robocasa", "robomme", "calvin"}
                or capabilities.get("backend") != expected
            ):
                raise ConfigError(
                    f"remote adapter {adapter!r} requires a benchmark worker with backend "
                    f"{expected!r}; observed {capabilities.get('backend')!r}, "
                    f"benchmark={capabilities.get('benchmark')!r}"
                )
        return backend
    except BaseException:
        if backend is not None:
            backend.close()
        else:
            transport.close()
        raise
