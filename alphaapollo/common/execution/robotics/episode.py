# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Private-backend adapter implementing the public robot episode boundary."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import getattr_static
from types import MappingProxyType
from typing import Any

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.execution.robotics.protocol import RobotBackend, RobotGeometryBackend
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotTask,
    public_camera_name_map,
    to_public_robot_observation,
)

_BACKEND_MEMBERS = (
    "reset",
    "observe",
    "execute",
    "status",
    "close",
    "terminated",
    "truncated",
    "success",
    "termination_reason",
    "steps_used",
)
_MISSING = object()

# The only calibration fields a camera record may carry across the public
# boundary; anything else (backend camera names, provenance, oracle data)
# stays private.
_PUBLIC_CALIBRATION_FIELDS = ("width", "height", "intrinsics", "extrinsics")


def _implements_robot_backend(value: object) -> bool:
    """Check backend structure without evaluating live-state properties."""

    return all(getattr_static(value, name, _MISSING) is not _MISSING for name in _BACKEND_MEMBERS)


def _freeze_public_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_public_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_public_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _public_camera_metadata(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    environment = metadata.get("environment")
    cameras: object = environment.get("cameras") if isinstance(environment, Mapping) else None
    if not isinstance(cameras, Mapping) or not cameras:
        cameras = metadata.get("cameras")
    if not isinstance(cameras, Mapping) or not cameras:
        return MappingProxyType({})
    copied = _thaw_json(cameras)
    require_json_value(copied, path="$.cameras")
    return _freeze_public_json(copied)


class BackendRobotEpisode:
    """Bind one private task/reset selection to a public episode capability.

    The private :class:`RobotTask`, reset seed, backend observations, and
    backend provenance never leave this adapter.  A bound instance permits one
    reset attempt so it cannot silently switch tasks underneath an Agent.
    """

    __slots__ = (
        "_backend",
        "_active",
        "_camera_aliases",
        "_closed",
        "_poisoned",
        "_reset_attempted",
        "_reset_context",
        "_task",
    )

    def __init__(
        self,
        *,
        backend: RobotBackend,
        task: RobotTask,
        reset_context: EpisodeResetContext,
    ) -> None:
        if not _implements_robot_backend(backend):
            raise TypeError("backend must implement RobotBackend")
        if not isinstance(task, RobotTask):
            raise TypeError("task must be a RobotTask")
        if not isinstance(reset_context, EpisodeResetContext):
            raise TypeError("reset_context must be an EpisodeResetContext")
        self._backend = backend
        self._task = task
        self._reset_context = reset_context
        self._reset_attempted = False
        self._active = False
        self._closed = False
        self._poisoned = False
        self._camera_aliases: dict[str, str] = {}

    def reset(self) -> PublicRobotResetResult:
        self._require_open()
        if self._reset_attempted:
            raise RuntimeError("this bound robot episode has already attempted reset")
        self._reset_attempted = True
        result = self._backend.reset(self._task, self._reset_context)
        status = self._backend.status()
        # Build and validate the complete public result before activating:
        # a Backend reset whose observation fails public validation must
        # leave the episode permanently non-executable, not half-armed.
        public_result = PublicRobotResetResult(
            observation=to_public_robot_observation(
                result.observation,
                camera_name_map=self._camera_registry(result.observation),
            ),
            status=status,
        )
        self._active = True
        return public_result

    def observe(self) -> PublicRobotObservation:
        self._require_active("observe")
        observation = self._backend.observe()
        return to_public_robot_observation(
            observation,
            camera_name_map=self._camera_registry(observation),
        )

    def _camera_registry(self, observation: Any) -> dict[str, str]:
        """Extend-only public-to-Backend camera alias registry.

        Aliases have episode lifetime and are never reassigned: a Backend
        camera key keeps its first alias forever, a key that vanishes
        mid-episode keeps its alias reserved rather than freed, and a key
        that appears mid-episode receives a fresh alias. A previously
        advertised name can therefore never silently begin referring to a
        different physical camera.
        """

        fresh = public_camera_name_map(observation)
        if not self._camera_aliases:
            self._camera_aliases = dict(fresh)
            return dict(self._camera_aliases)
        known_keys = set(self._camera_aliases.values())
        for public_name, backend_key in fresh.items():
            if backend_key in known_keys:
                continue
            if public_name not in self._camera_aliases:
                alias = public_name
            else:
                next_index = 1 + max(
                    (
                        int(name.removeprefix("camera_view_"))
                        for name in self._camera_aliases
                        if name.startswith("camera_view_")
                    ),
                    default=0,
                )
                alias = f"camera_view_{next_index}"
            self._camera_aliases[alias] = backend_key
            known_keys.add(backend_key)
        return dict(self._camera_aliases)

    def execute(self, action: RobotAction) -> PublicRobotTransition:
        self._require_active("execute")
        before = self._backend.status()
        transition = self._backend.execute(action)
        # From here the native action has already happened. If the result
        # cannot be fully validated — status read, step conservation,
        # lifecycle agreement, or public conversion — the episode enters an
        # irreversible poisoned state: its true progress is unknown, so no
        # further call may reach the Backend except cleanup.
        try:
            return self._validated_transition(before, transition)
        except BaseException:
            self._poisoned = True
            raise

    def _validated_transition(
        self,
        before: RobotEpisodeStatus,
        transition: Any,
    ) -> PublicRobotTransition:
        after = self._backend.status()
        delta = after.episode_steps_used - before.episode_steps_used
        # The #302 contract: one RobotAction is exactly one native simulator
        # step, and RobotTransition.steps_used is the cumulative post-action
        # count. Both are cross-checked against the atomic status snapshot so
        # a Backend whose accounting drifts cannot publish a plausible number.
        if delta != 1:
            raise RuntimeError(
                "one RobotAction must advance the cumulative episode steps by "
                f"exactly one, got delta={delta}"
            )
        if transition.steps_used != after.episode_steps_used:
            raise RuntimeError(
                "backend transition cumulative steps disagree with atomic episode "
                f"status: transition={transition.steps_used}, "
                f"status={after.episode_steps_used}"
            )
        expected = (
            transition.terminated,
            transition.truncated,
            transition.success,
            transition.termination_reason,
        )
        actual = (
            after.terminated,
            after.truncated,
            after.success,
            after.termination_reason,
        )
        if actual != expected:
            raise RuntimeError("backend transition lifecycle disagrees with atomic episode status")
        return PublicRobotTransition(
            observation=to_public_robot_observation(
                transition.observation,
                camera_name_map=self._camera_registry(transition.observation),
            ),
            simulator_steps_executed=delta,
            status=after,
        )

    def status(self) -> RobotEpisodeStatus:
        self._require_active("read status")
        return self._backend.status()

    def camera_metadata(self) -> Mapping[str, Any]:
        """Return the current scene's calibration keyed by public camera names.

        The episode adapter is the one place that may see Backend camera keys;
        every consumer above it works with the public aliases and this adapter
        translates them back before any Backend call, so each advertised name
        round-trips through inspection, grounding, and back-projection.
        """

        self._require_active("read camera metadata")
        observation = self._backend.observe()
        cameras = _public_camera_metadata(observation.backend_metadata)
        if not cameras:
            return cameras
        registry = self._camera_registry(observation)
        # Project each record through the explicit calibration allowlist so
        # Backend-private fields (raw camera names, provenance, oracle data)
        # never cross the exported capability, not merely the Agent layer.
        return _freeze_public_json(
            {
                public_name: {
                    field: _thaw_json(cameras[backend_key][field])
                    for field in _PUBLIC_CALIBRATION_FIELDS
                    if isinstance(cameras[backend_key], Mapping) and field in cameras[backend_key]
                }
                for public_name, backend_key in registry.items()
                if backend_key in cameras
            }
        )

    def camera_names(self) -> tuple[str, ...]:
        """Return the public camera names valid for inspection and grounding."""

        self._require_active("read camera names")
        return tuple(self._camera_registry(self._backend.observe()))

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint:
        self._require_active("back project")
        if not isinstance(self._backend, RobotGeometryBackend):
            raise RuntimeError("this episode does not expose live metric depth")
        registry = self._camera_registry(self._backend.observe())
        backend_camera = registry.get(camera)
        if backend_camera is None:
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(registry)}")
        try:
            point = self._backend.back_project(
                camera=backend_camera,
                pixel_x=pixel_x,
                pixel_y=pixel_y,
            )
        except Exception as exc:
            # Backend errors may quote the private camera key; rewrite them in
            # terms of the public alias before they cross the boundary.
            message = str(exc).replace(backend_camera, camera)
            raise RuntimeError(f"back_project failed: {message}") from None
        # Re-label with the public alias so the Backend camera key never
        # leaves the adapter.
        return RobotGroundedPoint(
            camera=camera,
            pixel_x=point.pixel_x,
            pixel_y=point.pixel_y,
            image_width=point.image_width,
            image_height=point.image_height,
            depth_m=point.depth_m,
            world_xyz=point.world_xyz,
            steps_used=point.steps_used,
            observation_timestamp=point.observation_timestamp,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._backend.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("robot episode is closed")

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._poisoned:
            raise RuntimeError(
                "this robot episode is poisoned: an action was dispatched but its "
                "result could not be validated, so only close() is allowed"
            )
        if not self._active:
            raise RuntimeError(f"reset must be called before {operation}")


__all__ = ["BackendRobotEpisode"]
