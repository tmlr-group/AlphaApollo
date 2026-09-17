# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Transport-independent records exchanged with robot execution backends."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics.history import History, Prefix


def _non_empty(value: object, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        # Tuples must recurse too: a tuple of dicts would otherwise keep
        # mutable members inside a "frozen" record.
        return tuple(_freeze_json(item) for item in value)
    return value


def _freeze_json_value(value: Any, *, path: str) -> Any:
    copied = deepcopy(value)
    require_json_value(copied, path=path)
    return _freeze_json(copied)


def _thaw_json(value: Any) -> Any:
    if type(value) is History:
        return value.to_dict()
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return deepcopy(value)


def _freeze_mapping(value: Mapping[str, Any], *, path: str) -> Mapping[str, Any]:
    return _freeze_json(_json_mapping(value, path=path))


def _freeze_refs(
    values: Sequence[ArtifactRef | Mapping[str, Any]],
) -> tuple[ArtifactRef, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("$.artifact_refs must be a sequence of artifact references")
    refs: list[ArtifactRef] = []
    for index, value in enumerate(values):
        try:
            ref = (
                value.model_copy(deep=True)
                if isinstance(value, ArtifactRef)
                else ArtifactRef.model_validate(value)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"$.artifact_refs[{index}] is invalid: {exc}") from exc
        refs.append(ref)
    return tuple(refs)


@dataclass(frozen=True, slots=True)
class EpisodeResetContext:
    """Evaluator-selected reset identity for one scheduled robot episode."""

    episode_id: str
    initial_state_index: int
    simulator_seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_id", _non_empty(self.episode_id, path="$.episode_id"))
        for name in ("initial_state_index", "simulator_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"$.{name} must be an int")
            if value < 0:
                raise ValueError(f"$.{name} must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "initial_state_index": self.initial_state_index,
            "simulator_seed": self.simulator_seed,
        }


@dataclass(frozen=True, slots=True)
class RobotTask:
    """One prepared benchmark task passed to a robot backend."""

    task_id: str
    benchmark: str
    instruction: str
    # Required and non-empty like the other identity fields: #260 makes the
    # environment version a build-time input every backend validates against,
    # so an empty value only defers the failure to reset time.
    environment_version: str
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "benchmark", "instruction", "environment_version"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), path=f"$.{name}"))
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_mapping(self.backend_metadata, path="$.backend_metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "benchmark": self.benchmark,
            "instruction": self.instruction,
            "environment_version": self.environment_version,
            "backend_metadata": _thaw_json(self.backend_metadata),
        }


@dataclass(frozen=True, slots=True)
class RobotObservation:
    """One backend observation with transport-independent artifact references."""

    state: Any
    artifact_refs: tuple[ArtifactRef, ...] = ()
    timestamp: str = ""
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        state = self.state
        channel = state.get("public_history") if isinstance(state, Mapping) else None
        if type(channel) is History:
            ordinary = dict(state)
            ordinary.pop("public_history")
            frozen = _freeze_mapping(ordinary, path="$.state")
            object.__setattr__(
                self, "state", MappingProxyType({**frozen, "public_history": channel})
            )
        else:
            object.__setattr__(self, "state", _freeze_json_value(state, path="$.state"))
        if not isinstance(self.timestamp, str):
            raise TypeError("$.timestamp must be a string")
        object.__setattr__(self, "artifact_refs", _freeze_refs(self.artifact_refs))
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_mapping(self.backend_metadata, path="$.backend_metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        channel = self.state.get("public_history") if isinstance(self.state, Mapping) else None
        refs = channel.refs if type(channel) is History else self.artifact_refs
        return {
            "state": _thaw_json(self.state),
            "artifact_refs": [ref.model_dump(mode="json") for ref in refs],
            "timestamp": self.timestamp,
            "backend_metadata": _thaw_json(self.backend_metadata),
        }


class RobotCameraRole(str, Enum):
    """Stable public camera roles independent of Backend metadata keys."""

    FIXED = "fixed_camera"
    WRIST = "wrist_camera"
    AUXILIARY = "auxiliary_camera"


class RobotImageOrientation(str, Enum):
    """Stored RGB orientation needed by downstream model adapters."""

    RAW = "raw"
    UPRIGHT = "upright"
    ROTATE_180 = "rotate_180"


def _finite_vector(
    value: Sequence[float],
    *,
    path: str,
    length: int | None = None,
) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a numeric sequence")
    values: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{path}[{index}] must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{path}[{index}] must be finite")
        values.append(number)
    if length is not None and len(values) != length:
        raise ValueError(f"{path} must contain exactly {length} values")
    if length is None and not values:
        raise ValueError(f"{path} must not be empty")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class PublicRobotRGBView:
    """One public RGB view whose artifact handle is resolved before model use."""

    name: str
    role: RobotCameraRole
    artifact_ref: ArtifactRef
    orientation: RobotImageOrientation | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _non_empty(self.name, path="$.name"))
        try:
            role = RobotCameraRole(self.role)
        except ValueError as exc:
            raise ValueError(f"$.role is unsupported: {self.role!r}") from exc
        object.__setattr__(self, "role", role)
        orientation = self.orientation
        if orientation is not None:
            try:
                orientation = RobotImageOrientation(orientation)
            except ValueError as exc:
                raise ValueError(f"$.orientation is unsupported: {self.orientation!r}") from exc
        object.__setattr__(self, "orientation", orientation)
        try:
            ref = (
                self.artifact_ref.model_copy(deep=True)
                if isinstance(self.artifact_ref, ArtifactRef)
                else ArtifactRef.model_validate(self.artifact_ref)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"$.artifact_ref is invalid: {exc}") from exc
        if not (ref.type or "").startswith("image/"):
            raise ValueError("$.artifact_ref must identify an image artifact")
        object.__setattr__(self, "artifact_ref", ref)


@dataclass(frozen=True, slots=True)
class PublicRobotProprioception:
    """Selected robot state with fixed units and coordinate frame.

    Joint positions are radians, gripper joint positions are metres, the
    end-effector position is metres in the Backend world frame, and its
    quaternion uses XYZW component order in that same frame. Mobile bases
    additionally publish the base site pose in the world frame and the
    end-effector pose expressed in that base frame (the quantities the
    RoboCasa reference evaluation consumes), all XYZW/metre, straight from
    the Backend's own sensors.
    """

    joint_positions_rad: tuple[float, ...] | Sequence[float] | None = None
    # Gripper DOF count is embodiment-specific (the pinned LIBERO and RoboCasa
    # arms both have two fingers, but the DTO is robot-generic), so the width
    # stays open here; consumers that need a fixed width validate it.
    gripper_joint_positions_m: tuple[float, ...] | Sequence[float] | None = None
    end_effector_position_m: tuple[float, float, float] | Sequence[float] | None = None
    end_effector_quaternion_xyzw: tuple[float, float, float, float] | Sequence[float] | None = None
    base_position_m: tuple[float, float, float] | Sequence[float] | None = None
    base_quaternion_xyzw: tuple[float, float, float, float] | Sequence[float] | None = None
    end_effector_position_in_base_m: tuple[float, float, float] | Sequence[float] | None = None
    end_effector_quaternion_in_base_xyzw: (
        tuple[float, float, float, float] | Sequence[float] | None
    ) = None
    end_effector_frame: Literal["world"] = "world"

    def __post_init__(self) -> None:
        if self.end_effector_frame != "world":
            raise ValueError("$.end_effector_frame must be 'world'")
        shapes = {
            "joint_positions_rad": None,
            "gripper_joint_positions_m": None,
            "end_effector_position_m": 3,
            "end_effector_quaternion_xyzw": 4,
            "base_position_m": 3,
            "base_quaternion_xyzw": 4,
            "end_effector_position_in_base_m": 3,
            "end_effector_quaternion_in_base_xyzw": 4,
        }
        populated = False
        for name, length in shapes.items():
            value = getattr(self, name)
            if value is None:
                continue
            populated = True
            object.__setattr__(
                self,
                name,
                _finite_vector(value, path=f"$.{name}", length=length),
            )
        if not populated:
            raise ValueError("public proprioception must contain at least one selected signal")


@dataclass(frozen=True, slots=True)
class PublicRobotObservation:
    """Provider-neutral observation safe for public robotics consumers.

    The DTO deliberately has no generic ``to_dict`` method. Image artifact
    references are resolver handles, not model-visible data, and consumers
    must choose an explicit projection for the Agent or provider transport.
    """

    rgb_views: tuple[PublicRobotRGBView, ...] | Sequence[PublicRobotRGBView] = ()
    proprioception: PublicRobotProprioception | None = None
    history: Sequence[PublicRobotObservation] = ()
    episode_id: str | None = None
    exec_start_idx: int | None = None
    history_digest: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.rgb_views, (str, bytes, bytearray)) or not isinstance(
            self.rgb_views, Sequence
        ):
            raise TypeError("$.rgb_views must be a sequence")
        views = tuple(self.rgb_views)
        if any(not isinstance(view, PublicRobotRGBView) for view in views):
            raise TypeError("$.rgb_views must contain only PublicRobotRGBView values")
        names = [view.name for view in views]
        if len(names) != len(set(names)):
            raise ValueError("$.rgb_views names must be unique")
        if self.proprioception is not None and not isinstance(
            self.proprioception, PublicRobotProprioception
        ):
            raise TypeError("$.proprioception must be PublicRobotProprioception or None")
        object.__setattr__(self, "rgb_views", views)
        if isinstance(self.history, (str, bytes)) or not isinstance(self.history, Sequence):
            raise TypeError("$.history must be an ordered observation sequence")
        shared = type(self.history) is Prefix and self.history.public
        history = self.history if shared else tuple(self.history)
        if not shared and any(
            not isinstance(frame, PublicRobotObservation) or frame.history for frame in history
        ):
            raise ValueError("$.history requires public frames without nested history")
        if self.history_digest is not None:
            if (
                not isinstance(self.history_digest, str)
                or len(self.history_digest) != 64
                or any(character not in "0123456789abcdef" for character in self.history_digest)
            ):
                raise ValueError("$.history_digest must be a sha256 digest")
            if shared and self.history_digest != history.digest:
                raise ValueError("$.history_digest differs from the shared prefix")
        if history:
            _non_empty(self.episode_id, path="$.episode_id")
            if type(self.exec_start_idx) is not int or not 0 <= self.exec_start_idx < len(history):
                raise ValueError("$.exec_start_idx must identify a history frame")
            if history[-1].rgb_views != views or history[-1].proprioception != self.proprioception:
                raise ValueError("$.history must end at the current observation")
        elif self.episode_id is not None or self.exec_start_idx is not None:
            raise ValueError("history identity requires non-empty history")
        object.__setattr__(self, "history", history)


@dataclass(frozen=True, slots=True)
class RobotEpisodeStatus:
    """Atomic public snapshot of one robot episode's lifecycle state.

    ``episode_steps_used`` counts benchmark execution steps since reset. LIBERO
    uses native simulator steps; RoboMME declares external_action units and
    audits native conditioning/terminal steps separately in backend evidence. Reset
    settling is environment initialization, not policy work: backends that
    settle (LIBERO's official dummy-action stabilization) report the audit
    count in ``reset_settle_steps`` without folding it into the action
    budget; a remote worker may publish its synchronized audit count.
    """

    terminated: bool
    truncated: bool
    success: bool | None
    termination_reason: str | None
    episode_steps_used: int
    reset_settle_steps: int = 0

    def __post_init__(self) -> None:
        for name in ("terminated", "truncated"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"$.{name} must be a bool")
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("$.success must be a bool or None")
        if self.success is not None and not self.done:
            raise ValueError("$.success requires a terminal episode")
        if self.done and self.termination_reason is None:
            raise ValueError("a terminal episode requires $.termination_reason")
        if not self.done and self.termination_reason is not None:
            raise ValueError("a running episode cannot have $.termination_reason")
        if self.termination_reason is not None:
            object.__setattr__(
                self,
                "termination_reason",
                _non_empty(self.termination_reason, path="$.termination_reason"),
            )
        for name in ("episode_steps_used", "reset_settle_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"$.{name} must be an int")
            if value < 0:
                raise ValueError(f"$.{name} must be non-negative")

    @property
    def done(self) -> bool:
        """Return whether the episode ended for any reason."""

        return self.terminated or self.truncated


@dataclass(frozen=True, slots=True)
class PublicRobotResetResult:
    """Public reset result without private backend provenance."""

    observation: PublicRobotObservation
    status: RobotEpisodeStatus

    def __post_init__(self) -> None:
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        if not isinstance(self.status, RobotEpisodeStatus):
            raise TypeError("status must be a RobotEpisodeStatus")


@dataclass(frozen=True, slots=True)
class PublicRobotTransition:
    """Public action result with an unambiguous native-step delta."""

    observation: PublicRobotObservation
    simulator_steps_executed: int
    status: RobotEpisodeStatus

    def __post_init__(self) -> None:
        if not isinstance(self.observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        if isinstance(self.simulator_steps_executed, bool) or not isinstance(
            self.simulator_steps_executed, int
        ):
            raise TypeError("simulator_steps_executed must be an int")
        if self.simulator_steps_executed < 0:
            raise ValueError("simulator_steps_executed must be non-negative")
        if not isinstance(self.status, RobotEpisodeStatus):
            raise TypeError("status must be a RobotEpisodeStatus")

    @property
    def terminated(self) -> bool:
        return self.status.terminated

    @property
    def truncated(self) -> bool:
        return self.status.truncated

    @property
    def success(self) -> bool | None:
        return self.status.success

    @property
    def termination_reason(self) -> str | None:
        return self.status.termination_reason

    @property
    def done(self) -> bool:
        return self.status.done


_WRIST_KEY_MARKERS = ("eye_in_hand", "wrist")
_FIXED_KEY_MARKERS = ("agentview", "frontview")


def _camera_metadata_keys(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    environment = metadata.get("environment")
    if isinstance(environment, Mapping):
        cameras = environment.get("cameras")
        if isinstance(cameras, Mapping) and cameras:
            return tuple(str(key) for key in cameras)
    cameras = metadata.get("cameras")
    if isinstance(cameras, Mapping) and cameras:
        return tuple(str(key) for key in cameras)
    return ()


def public_camera_name_map(observation: RobotObservation) -> dict[str, str]:
    """Return a deterministic public-name to Backend-key map for one observation.

    Public names are the only camera identifiers the Agent may see or supply;
    tools translate mapped names back to Backend keys before a Backend call.
    Backends that already publish the public role names (LIBERO) map them to
    themselves; Backend-owned keys following known robosuite naming conventions
    are promoted to the fixed/wrist roles; every remaining key gets a
    deterministic ``camera_view_N`` alias in sorted key order.

    This compatibility adapter has no episode lifetime. An episode owner must
    persist aliases instead when a Backend's available camera keys can change.
    """

    if not isinstance(observation, RobotObservation):
        raise TypeError("observation must be a RobotObservation")
    metadata = observation.backend_metadata
    keys = set(_camera_metadata_keys(metadata))
    roles = metadata.get("artifact_roles", {})
    if isinstance(roles, Mapping):
        keys.update(str(key) for key in roles)

    mapping: dict[str, str] = {}
    claimed: set[str] = set()
    for public_name in ("fixed_camera", "wrist_camera"):
        if public_name in keys:
            mapping[public_name] = public_name
            claimed.add(public_name)
    for public_name, markers in (
        ("wrist_camera", _WRIST_KEY_MARKERS),
        ("fixed_camera", _FIXED_KEY_MARKERS),
    ):
        if public_name in mapping:
            continue
        candidates = sorted(
            key for key in keys - claimed if any(marker in key for marker in markers)
        )
        if candidates:
            mapping[public_name] = candidates[0]
            claimed.add(candidates[0])
    for index, key in enumerate(sorted(keys - claimed), start=1):
        mapping[f"camera_view_{index}"] = key
    ordered = {name: mapping[name] for name in ("fixed_camera", "wrist_camera") if name in mapping}
    ordered.update((name, mapping[name]) for name in sorted(set(mapping) - set(ordered)))
    return ordered


def to_public_robot_observation(
    observation: RobotObservation,
    *,
    camera_name_map: Mapping[str, str] | None = None,
) -> PublicRobotObservation:
    """Construct the public DTO from one private Backend observation.

    ``camera_name_map`` lets an episode owner supply its persistent
    public-to-Backend alias registry so view names stay stable for the whole
    episode; without it the per-observation compatibility map is used. Only
    views whose Backend camera key is reversible through that map are
    advertised: an image artifact with no role declaration cannot round-trip
    through inspection, grounding, or back-projection and is therefore not
    presented as a camera view.
    """

    if not isinstance(observation, RobotObservation):
        raise TypeError("observation must be a RobotObservation")

    if camera_name_map is None:
        name_map: Mapping[str, str] = public_camera_name_map(observation)
    elif isinstance(camera_name_map, Mapping):
        name_map = {str(key): str(value) for key, value in camera_name_map.items()}
    else:
        raise TypeError("camera_name_map must be a mapping or None")
    roles = observation.backend_metadata.get("artifact_roles", {})
    roles = roles if isinstance(roles, Mapping) else {}
    refs_by_id = {
        ref.id: ref for ref in observation.artifact_refs if (ref.type or "").startswith("image/")
    }
    orientation: RobotImageOrientation | None = None
    environment = observation.backend_metadata.get("environment")
    if isinstance(environment, Mapping):
        declared_orientation = environment.get("image_orientation")
        if declared_orientation is not None:
            try:
                orientation = RobotImageOrientation(declared_orientation)
            except ValueError as exc:
                raise ValueError(
                    "$.backend_metadata.environment.image_orientation is unsupported: "
                    f"{declared_orientation!r}"
                ) from exc

    # Build views forward from the role declarations: distinct roles may
    # legitimately reference the same content-addressed artifact (identical
    # fixed and wrist frames share one SHA256 ID), so the mapping must never
    # be reversed into a single-valued artifact-to-role map.
    views: list[PublicRobotRGBView] = []
    for public_name, backend_key in name_map.items():
        artifact_id = roles.get(backend_key)
        if not isinstance(artifact_id, str):
            continue
        ref = refs_by_id.get(artifact_id)
        if ref is None:
            continue
        if public_name == RobotCameraRole.FIXED.value:
            role = RobotCameraRole.FIXED
        elif public_name == RobotCameraRole.WRIST.value:
            role = RobotCameraRole.WRIST
        else:
            role = RobotCameraRole.AUXILIARY
        views.append(
            PublicRobotRGBView(
                name=public_name,
                role=role,
                artifact_ref=ref,
                orientation=orientation,
            )
        )

    state = observation.state
    proprio: Mapping[str, Any] = {}
    if isinstance(state, Mapping):
        nested = state.get("proprio")
        proprio = nested if isinstance(nested, Mapping) else state

    aliases = {
        "joint_positions_rad": ("robot0_joint_pos", "joint_pos"),
        "gripper_joint_positions_m": ("robot0_gripper_qpos", "gripper_qpos"),
        "end_effector_position_m": ("robot0_eef_pos", "eef_pos"),
        "end_effector_quaternion_xyzw": ("robot0_eef_quat", "eef_quat"),
        "base_position_m": ("robot0_base_pos", "base_pos"),
        "base_quaternion_xyzw": ("robot0_base_quat", "base_quat"),
        "end_effector_position_in_base_m": (
            "robot0_base_to_eef_pos",
            "base_to_eef_pos",
        ),
        "end_effector_quaternion_in_base_xyzw": (
            "robot0_base_to_eef_quat",
            "base_to_eef_quat",
        ),
    }
    selected = {
        public_name: next(
            (proprio[key] for key in private_names if key in proprio),
            None,
        )
        for public_name, private_names in aliases.items()
    }
    public_proprioception = (
        PublicRobotProprioception(**selected)
        if any(value is not None for value in selected.values())
        else None
    )
    history: list[PublicRobotObservation] = []
    # Only this explicit public channel is projected. Generic state/info and
    # simulator provenance never become model-visible history.
    channel = state.get("public_history") if isinstance(state, Mapping) else None
    if type(channel) is History:
        return PublicRobotObservation(
            rgb_views=tuple(views),
            proprioception=public_proprioception,
            history=Prefix(channel, public=True),
            episode_id=channel.episode_id,
            exec_start_idx=channel.exec_start_idx,
            history_digest=channel.digest,
        )
    if channel is not None:
        if not isinstance(channel, Mapping) or set(channel) != {
            "episode_id",
            "exec_start_idx",
            "frames",
        }:
            raise ValueError("public_history requires episode_id, exec_start_idx and frames")
        frames = channel["frames"]
        if not isinstance(frames, (tuple, list)) or not frames:
            raise ValueError("public_history frames must be non-empty")
        for frame in frames:
            if not isinstance(frame, Mapping) or set(frame) != {"front", "wrist", "state"}:
                raise ValueError("history frame requires front, wrist and state")
            values = _finite_vector(frame["state"], path="$.history.state", length=8)
            frame_views = []
            for key, role in (("front", RobotCameraRole.FIXED), ("wrist", RobotCameraRole.WRIST)):
                ref = refs_by_id.get(frame[key])
                if ref is None:
                    raise ValueError("history image is absent from observation artifacts")
                frame_views.append(
                    PublicRobotRGBView(
                        name=role.value,
                        role=role,
                        artifact_ref=ref,
                        orientation=RobotImageOrientation.RAW,
                    )
                )
            history.append(
                PublicRobotObservation(
                    rgb_views=tuple(frame_views),
                    proprioception=PublicRobotProprioception(
                        joint_positions_rad=values[:7],
                        gripper_joint_positions_m=values[7:],
                    ),
                )
            )
    return PublicRobotObservation(
        rgb_views=tuple(views),
        proprioception=public_proprioception,
        history=tuple(history),
        episode_id=None if channel is None else channel["episode_id"],
        exec_start_idx=None if channel is None else channel["exec_start_idx"],
    )


@dataclass(frozen=True, slots=True)
class RobotGroundedPoint:
    """One current-observation pixel grounded in the backend's world frame."""

    camera: str
    pixel_x: int
    pixel_y: int
    image_width: int
    image_height: int
    depth_m: float
    world_xyz: tuple[float, float, float] | Sequence[float]
    steps_used: int
    observation_timestamp: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera", _non_empty(self.camera, path="$.camera"))
        for name in ("pixel_x", "pixel_y", "image_width", "image_height", "steps_used"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"$.{name} must be an int")
        if self.image_width < 1 or self.image_height < 1:
            raise ValueError("$.image_width and $.image_height must be positive")
        if not 0 <= self.pixel_x < self.image_width or not 0 <= self.pixel_y < self.image_height:
            raise ValueError("$.pixel must lie inside the current camera image")
        if self.steps_used < 0:
            raise ValueError("$.steps_used must be non-negative")
        depth = float(self.depth_m)
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("$.depth_m must be finite and positive")
        if isinstance(self.world_xyz, (str, bytes, bytearray)) or not isinstance(
            self.world_xyz, Sequence
        ):
            raise TypeError("$.world_xyz must be a three-value sequence")
        world = tuple(float(value) for value in self.world_xyz)
        if len(world) != 3 or any(not math.isfinite(value) for value in world):
            raise ValueError("$.world_xyz must contain three finite values")
        if not isinstance(self.observation_timestamp, str):
            raise TypeError("$.observation_timestamp must be a string")
        object.__setattr__(self, "depth_m", depth)
        object.__setattr__(self, "world_xyz", world)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera,
            "pixel": {"x": self.pixel_x, "y": self.pixel_y},
            "image_size": {"width": self.image_width, "height": self.image_height},
            "depth_m": self.depth_m,
            "world_xyz": list(self.world_xyz),
            "frame": "world",
            "episode_steps_used": self.steps_used,
            "observation_timestamp": self.observation_timestamp,
        }


@dataclass(frozen=True, slots=True)
class RobotAction:
    """One backend-neutral action with provider provenance."""

    kind: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _non_empty(self.kind, path="$.kind"))
        object.__setattr__(
            self,
            "arguments",
            _freeze_mapping(self.arguments, path="$.arguments"),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_mapping(self.provenance, path="$.provenance"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "arguments": _thaw_json(self.arguments),
            "provenance": _thaw_json(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class RobotResetResult:
    """Initial observation and backend provenance returned by ``reset``."""

    observation: RobotObservation
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be a RobotObservation")
        object.__setattr__(self, "info", _freeze_mapping(self.info, path="$.info"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "info": _thaw_json(self.info),
        }


@dataclass(frozen=True, slots=True)
class RobotTransition:
    """Result of one native Action with cumulative post-action ``steps_used``."""

    observation: RobotObservation
    steps_used: int
    terminated: bool
    truncated: bool
    success: bool | None
    termination_reason: str | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.observation, RobotObservation):
            raise TypeError("observation must be a RobotObservation")
        if isinstance(self.steps_used, bool) or not isinstance(self.steps_used, int):
            raise TypeError("steps_used must be an int")
        if self.steps_used < 0:
            raise ValueError("steps_used must be non-negative")
        for name in ("terminated", "truncated"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        if self.success is not None and not isinstance(self.success, bool):
            raise TypeError("success must be a bool or None")
        if self.success is not None and not self.done:
            # success is three-valued: unknown (None) until the environment
            # decides. A definitive False mid-episode would make consumers
            # misreport a still-running run as failed.
            raise ValueError("success requires a terminal transition")
        if self.done and self.termination_reason is None:
            raise ValueError("a terminal transition requires termination_reason")
        if not self.done and self.termination_reason is not None:
            raise ValueError("a non-terminal transition cannot have termination_reason")
        if self.termination_reason is not None:
            object.__setattr__(
                self,
                "termination_reason",
                _non_empty(self.termination_reason, path="$.termination_reason"),
            )
        object.__setattr__(self, "info", _freeze_mapping(self.info, path="$.info"))

    @property
    def done(self) -> bool:
        """Return whether the backend ended the episode for any reason."""

        return self.terminated or self.truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "steps_used": self.steps_used,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "termination_reason": self.termination_reason,
            "info": _thaw_json(self.info),
        }


__all__ = [
    "EpisodeResetContext",
    "PublicRobotObservation",
    "PublicRobotProprioception",
    "PublicRobotResetResult",
    "PublicRobotRGBView",
    "PublicRobotTransition",
    "RobotAction",
    "RobotCameraRole",
    "RobotEpisodeStatus",
    "RobotGroundedPoint",
    "RobotImageOrientation",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
    "public_camera_name_map",
    "to_public_robot_observation",
]
