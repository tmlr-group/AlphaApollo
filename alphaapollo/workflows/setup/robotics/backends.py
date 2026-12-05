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
import sys
from collections.abc import Mapping, Sequence
from importlib.util import find_spec
from typing import Any

from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    _closed_options,
    _nested_resource,
    _non_empty_string,
)


def _validate_robotics_backend(value: object, *, artifact_root: object) -> None:
    """Validate a configured robotics backend without opening transports."""

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type == "fake":
        _fake_robot_backend_spec(value)
        return
    if resource.type not in {"libero", "remote", "robocasa", "robodojo", "robopaint", "vlabench"}:
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', 'robocasa', "
            f"'robodojo', 'robopaint', or 'vlabench', got {resource.type!r}"
        )
    _require_backend_installed(resource.type)
    if artifact_root is None:
        raise ConfigError(
            f"environment.options.artifact_root is required for a {resource.type} backend"
        )
    if resource.type == "robodojo":
        _robodojo_options(resource.options)
        return
    if resource.type == "robocasa":
        _validate_robocasa_backend_options(resource.options)
        return
    if resource.type == "libero":
        _validate_libero_backend_options(resource.options)
        return
    if resource.type == "vlabench":
        _vlabench_options(resource.options)
        return
    if resource.type == "robopaint":
        _robopaint_options(resource.options)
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


def _require_backend_installed(backend_type: str) -> None:
    """Fail at config load when a benchmark backend is absent from this distribution."""

    if backend_type == "remote":
        return
    module = f"alphaapollo.domains.robotics.runtime.backends.{backend_type}"
    try:
        installed = module in sys.modules or find_spec(module) is not None
    except (ImportError, ValueError):
        installed = False
    if not installed:
        raise ConfigError(
            f"environment.options.backend.type {backend_type!r} is not included in this "
            f"AlphaApollo distribution (module {module} is missing); use a distribution that "
            "ships it, or select an installed backend such as 'robodojo'"
        )


def _robodojo_options(value: object) -> dict:
    options = dict(
        _closed_options(
            value,
            allowed={
                "host",
                "port",
                "timeout_s",
                "native_checkout",
                "evaluation_panel",
                "worker_command",
                "enable_depth",
                "enable_calibration",
                "monocular_depth",
                "startup_timeout_s",
                "require_exact_layout",
            },
            required={"host", "port"},
            where="environment.options.backend.options",
        )
    )
    _non_empty_string(options["host"], "RoboDojo host")
    for option in ("enable_depth", "enable_calibration"):
        if type(options.get(option, False)) is not bool:
            raise ConfigError(f"RoboDojo {option} must be boolean")
    monocular = options.get("monocular_depth")
    if monocular is not None:
        # RGB + calibration setting: depth is estimated from the image, never rendered.
        if (
            not isinstance(monocular, dict)
            or set(monocular) - {"code", "weights", "encoder"}
            or not all(
                isinstance(monocular.get(key), str) and monocular[key]
                for key in ("code", "weights")
            )
            or not isinstance(monocular.get("encoder", "vits"), str)
        ):
            raise ConfigError("RoboDojo monocular_depth needs code and weights paths")
        if options.get("enable_depth") or not options.get("enable_calibration"):
            raise ConfigError(
                "RoboDojo monocular_depth needs enable_calibration without enable_depth"
            )
    port = options["port"]
    if type(port) is not int or not 1 <= port <= 65535:
        raise ConfigError("RoboDojo port must be an integer in [1,65535]")
    timeout = options.setdefault("timeout_s", 300.0)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError("RoboDojo timeout_s must be finite and positive")
    if "require_exact_layout" in options and type(options["require_exact_layout"]) is not bool:
        raise ConfigError("RoboDojo require_exact_layout must be a boolean")
    return options


def _robodojo_robot_backend(value: object, *, artifact_store: object) -> object:
    from alphaapollo.domains.robotics.runtime.backends.robodojo import (
        RoboDojoBackend,
        connect_robodojo,
    )

    resource = _nested_resource(value, where="environment.options.backend")
    options = _robodojo_options(resource.options)
    require_exact_layout = options.pop("require_exact_layout", False)
    if set(options) - {"host", "port", "timeout_s"}:
        raise ConfigError("Managed RoboDojo worker options require robotics_evaluation mode")
    client = connect_robodojo(**options)
    try:
        return RoboDojoBackend(
            client=client, artifact_store=artifact_store, require_exact_layout=require_exact_layout
        )
    except BaseException:
        client.close()
        raise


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
        allowed={
            "camera_height",
            "camera_width",
            "environment_version",
            "enable_depth",
            "record_dir",
            "record_fps",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    _validate_enable_depth(options)
    if "record_dir" in options:
        _non_empty_string(options["record_dir"], "environment.options.backend.options.record_dir")
    for name in ("camera_height", "camera_width", "record_fps"):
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
            "render_mode",
            "record_dir",
            "record_fps",
            "enable_depth",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    _validate_enable_depth(options)
    if "render_mode" in options:
        from alphaapollo.domains.robotics.runtime.backends.libero.validation import (
            validate_render_mode,
        )

        try:
            validate_render_mode(options["render_mode"])
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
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


def _vlabench_options(value: object) -> dict:
    from alphadiana.data_preprocess.robotics.protocols.vlabench_contracts import ENVIRONMENT_VERSION

    options = dict(
        _closed_options(
            value,
            allowed={
                "environment_version",
                "camera_height",
                "camera_width",
                "record_dir",
                "record_fps",
            },
            required=set(),
            where="environment.options.backend.options",
        )
    )
    if options.get("environment_version", ENVIRONMENT_VERSION) != ENVIRONMENT_VERSION:
        raise ConfigError("VLABench requires the pinned environment_version")
    for key in ("camera_height", "camera_width"):
        if key in options and (type(options[key]) is not int or options[key] != 480):
            raise ConfigError(f"VLABench {key} must be 480")
    if "record_dir" in options:
        _non_empty_string(options["record_dir"], "VLABench record_dir")
    if "record_fps" in options and (
        type(options["record_fps"]) is not int or options["record_fps"] <= 0
    ):
        raise ConfigError("VLABench record_fps must be a positive integer")
    return options


def _vlabench_robot_backend(
    value: object, *, artifact_store: object, camera_height=None, camera_width=None
) -> object:
    from alphaapollo.domains.robotics.runtime.backends import VLABenchBackend

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "vlabench":
        raise ConfigError("environment.options.backend.type must be 'vlabench'")
    options = _vlabench_options(resource.options)
    if camera_height is not None:
        options["camera_height"] = camera_height
    if camera_width is not None:
        options["camera_width"] = camera_width
    return VLABenchBackend(artifact_store=artifact_store, **options)


def _robopaint_options(value: object) -> dict:
    from alphaapollo.domains.robotics.runtime.backends.robopaint.adapter import (
        CANVAS_CAMERA,
        CANVAS_RESOLUTION,
        ENVIRONMENT_VERSION,
    )

    where = "environment.options.backend.options"
    options = dict(
        _closed_options(
            value,
            allowed={
                "environment_version",
                "camera_height",
                "camera_width",
                "service_command",
                "data_root",
                "pictures_root",
                "control_steps_per_step",
                "cameras",
                "enable_depth",
                "startup_timeout_s",
                "grade_timeout_s",
            },
            required={"service_command", "data_root", "pictures_root"},
            where=where,
        )
    )
    if options.get("environment_version", ENVIRONMENT_VERSION) != ENVIRONMENT_VERSION:
        raise ConfigError("RoboPaint requires the pinned environment_version")
    for key, pixels in zip(("camera_height", "camera_width"), CANVAS_RESOLUTION, strict=True):
        if key in options and (type(options[key]) is not int or options[key] != pixels):
            raise ConfigError(f"RoboPaint {key} must be {pixels}")
    command = options["service_command"]
    if (
        isinstance(command, str)
        or not isinstance(command, Sequence)
        or not command
        or not all(isinstance(part, str) and part for part in command)
    ):
        raise ConfigError(f"{where}.service_command must be a non-empty list of strings")
    options["service_command"] = list(command)
    for key in ("data_root", "pictures_root"):
        _non_empty_string(options[key], f"{where}.{key}")
    steps = options.get("control_steps_per_step", 1)
    if type(steps) is not int or not 1 <= steps <= 10:
        raise ConfigError(f"{where}.control_steps_per_step must be an integer from 1 to 10")
    if "cameras" in options:
        cameras = options["cameras"]
        if (
            isinstance(cameras, str)
            or not isinstance(cameras, Sequence)
            or not all(isinstance(name, str) and name for name in cameras)
            or len(set(cameras)) != len(cameras)
            or CANVAS_CAMERA not in cameras
        ):
            raise ConfigError(
                f"{where}.cameras must be a list of distinct camera names including "
                f"{CANVAS_CAMERA!r}"
            )
        options["cameras"] = list(cameras)
    if type(options.get("enable_depth", False)) is not bool:
        raise ConfigError(f"{where}.enable_depth must be a boolean")
    for key in ("startup_timeout_s", "grade_timeout_s"):
        if key in options and (type(options[key]) not in (int, float) or options[key] <= 0):
            raise ConfigError(f"{where}.{key} must be a positive number")
    return options


def _robopaint_robot_backend(
    value: object, *, artifact_store: object, camera_height=None, camera_width=None
) -> object:
    from alphaapollo.domains.robotics.runtime.backends import RoboPaintBackend

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "robopaint":
        raise ConfigError("environment.options.backend.type must be 'robopaint'")
    options = _robopaint_options(resource.options)
    if camera_height is not None:
        options["camera_height"] = camera_height
    if camera_width is not None:
        options["camera_width"] = camera_width
    return RoboPaintBackend(artifact_store=artifact_store, **options)


def _robot_observation(value: object, *, where: str) -> object:
    from alphaapollo.domains.robotics.runtime import RobotObservation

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
    from alphaapollo.domains.robotics.runtime import RobotTransition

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
    from alphaapollo.domains.robotics.runtime.backends import FakeBackend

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
    native_horizon: int | None = None,
    initial_state_start: int = 0,
) -> object:
    """Build the in-process LIBERO simulator backend at the composition boundary."""

    from alphaapollo.domains.robotics.runtime.backends import LiberoBackend
    from alphaapollo.tool_execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "libero":
        raise ConfigError("environment.options.backend.type must be 'libero'")
    _validate_libero_backend_options(resource.options)
    options = dict(resource.options)
    return LiberoBackend(
        artifact_store=artifact_store,
        native_horizon=native_horizon,
        initial_state_start=initial_state_start,
        camera_height=(
            options.get("camera_height", 256) if camera_height is None else camera_height
        ),
        camera_width=(options.get("camera_width", 256) if camera_width is None else camera_width),
        environment_version=options.get("environment_version"),
        asset_root=options.get("asset_root"),
        render_mode=options.get("render_mode", "native"),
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

    from alphaapollo.domains.robotics.runtime.backends import RoboCasaBackend
    from alphaapollo.tool_execution.workspace import ArtifactStore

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
        record_dir=options.get("record_dir"),
        record_fps=options.get("record_fps", 20),
    )


def _remote_robot_backend(
    value: object,
) -> object:
    """Build the generic remote backend over the canonical HTTP RPC transport."""

    from alphaapollo.domains.robotics.runtime.backends import (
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
