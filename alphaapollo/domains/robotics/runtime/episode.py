# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Private-backend adapter implementing the public robot episode boundary."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Literal

from alphacore.artifacts.schemas import require_json_value
from alphacore.environments.robotics.orientation import (
    PlannerImageTransform,
    planner_image_transform,
    transform_stored_visible_pixel,
)
from alphacore.environments.robotics.protocol import (
    ROBOT_EPISODE_CAPABILITY,
    RobotBackend,
    RobotGeometryBackend,
    implements_robot_backend,
    read_robot_action_capabilities,
)
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
    RobotActionCapabilities,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotTask,
    public_camera_name_map,
    to_public_robot_observation,
)

from alphaapollo.domains.robotics.runtime.evidence import action_with_scope, occurrence

_MISSING = object()

# Semantic action of a Backend that scores only what the Agent hands in. Such a Backend
# reports no verdict while the episode runs: when the Agent calls ``finish``,
# RobotEnvironment executes one ``RobotAction`` of this kind and the Backend ends the
# episode with its verdict as the terminal status.
HAND_IN_ACTION = "episode.hand_in.v1"


class ActionDispatchExpired(TimeoutError):
    """The dispatch guard refused an action before it was sent."""


def execute_with_dispatch_guard(target, action, before_dispatch):
    """Let a backend with a separate preparation step guard its native send."""
    if before_dispatch is not None:
        guarded = getattr(target, "execute_guarded", None)
        if callable(guarded):
            return guarded(action, before_dispatch=before_dispatch)
        before_dispatch()
    return target.execute(action)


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


def _public_camera_matrix(
    value: object,
    *,
    camera: str,
    field: str,
    rows: int,
    columns: int,
) -> list[list[float]]:
    message = (
        f"camera calibration {field} for public camera {camera!r} "
        f"must be a finite numeric {rows}x{columns} matrix"
    )
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(message)
    matrix: list[list[float]] = []
    for raw_row in value:
        if isinstance(raw_row, (str, bytes, bytearray)) or not isinstance(raw_row, Sequence):
            raise ValueError(message)
        row: list[float] = []
        for item in raw_row:
            # Accept only the built-in JSON number types. Numeric subclasses
            # may overload conversion and expose private Backend exceptions.
            if type(item) not in (int, float):
                raise ValueError(message)
            try:
                number = float(item)
            except OverflowError:
                raise ValueError(message) from None
            if not math.isfinite(number):
                raise ValueError(message)
            row.append(number)
        if len(row) != columns:
            raise ValueError(message)
        matrix.append(row)
    if len(matrix) != rows:
        raise ValueError(message)
    return matrix


def _public_camera_dimensions(record: object, *, camera: str) -> dict[str, int]:
    if not isinstance(record, Mapping):
        raise ValueError(f"camera calibration for public camera {camera!r} must be a mapping")
    required = ("width", "height")
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(
            f"camera calibration for public camera {camera!r} is missing required fields: {missing}"
        )
    dimensions: dict[str, int] = {}
    for field in ("width", "height"):
        value = record[field]
        # Exact type makes the subsequent comparison a trusted built-in
        # operation rather than a Backend-controlled numeric overload.
        if type(value) is not int or value < 1:
            raise ValueError(
                f"camera calibration {field} for public camera {camera!r} "
                "must be a positive integer"
            )
        dimensions[field] = value
    return dimensions


def _public_camera_calibration(record: object, *, camera: str) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"camera calibration for public camera {camera!r} must be a mapping")
    required = ("width", "height", "intrinsics", "extrinsics")
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(
            f"camera calibration for public camera {camera!r} is missing required fields: {missing}"
        )
    dimensions = _public_camera_dimensions(record, camera=camera)
    return {
        **dimensions,
        "intrinsics": _public_camera_matrix(
            record["intrinsics"],
            camera=camera,
            field="intrinsics",
            rows=3,
            columns=3,
        ),
        "extrinsics": _public_camera_matrix(
            record["extrinsics"],
            camera=camera,
            field="extrinsics",
            rows=4,
            columns=4,
        ),
    }


def _public_camera_failure(operation: str, *, camera: str | None = None) -> RuntimeError:
    if camera is None:
        return RuntimeError(f"{operation} failed")
    return RuntimeError(f"{operation} failed for public camera {camera!r}")


def _resolve_stored_pixel(
    observation: Any,
    *,
    registry: Mapping[str, str],
    camera: str,
    backend_camera: str,
    pixel_x: int,
    pixel_y: int,
) -> tuple[int, int, dict[str, int] | None]:
    """Convert one planner-visible pixel to stored backend coordinates and dimensions."""

    public_observation = to_public_robot_observation(
        observation,
        camera_name_map=registry,
    )
    current_view = next(
        (view for view in public_observation.rgb_views if view.name == camera),
        None,
    )
    if current_view is not None:
        orientation = current_view.orientation
    else:
        # The stored orientation is currently declared once for every
        # view. Preserve it even when a v1 Backend advertises a camera
        # without a resolvable image artifact: RAW must never enter the
        # identity fallback merely because the public view is absent.
        environment = observation.backend_metadata.get("environment")
        orientation = (
            environment.get("image_orientation") if isinstance(environment, Mapping) else None
        )
    transform = planner_image_transform(orientation)
    cameras = _public_camera_metadata(observation.backend_metadata)
    camera_record = cameras.get(backend_camera, _MISSING)
    dimensions = (
        _public_camera_dimensions(camera_record, camera=camera)
        if camera_record is not _MISSING
        else None
    )
    if dimensions is None:
        if transform is not PlannerImageTransform.IDENTITY:
            raise ValueError(
                "stored-to-visible pixel conversion requires trusted camera dimensions"
            )
        # RobotGeometryBackend v1 did not require calibration metadata.
        # Identity orientations need no conversion, so preserve that
        # contract and validate the backend-returned dimensions below.
        return pixel_x, pixel_y, None
    backend_pixel_x, backend_pixel_y = transform_stored_visible_pixel(
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        image_width=dimensions["width"],
        image_height=dimensions["height"],
        orientation=orientation,
    )
    return backend_pixel_x, backend_pixel_y, dimensions


class BackendRobotEpisode:
    """Bind one private task/reset selection to a public episode capability.

    The private :class:`RobotTask`, reset seed, backend observations, and
    backend provenance never leave this adapter.  A bound instance permits one
    reset attempt so it cannot silently switch tasks underneath an Agent.
    """

    _alphaapollo_robot_episode_capability: ClassVar[Literal["alphaapollo.robot_episode.v1"]] = (
        ROBOT_EPISODE_CAPABILITY
    )

    __slots__ = (
        "_backend",
        "_active",
        "_camera_aliases",
        "_closed",
        "_poisoned",
        "_reset_attempted",
        "_reset_context",
        "_task",
        "_last_action",
    )

    def __init__(
        self,
        *,
        backend: RobotBackend,
        task: RobotTask,
        reset_context: EpisodeResetContext,
    ) -> None:
        if not implements_robot_backend(backend):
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
        self._last_action: RobotAction | None = None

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

    def grasp_geometry(self):
        """Translate the optional backend profile's camera through public aliases."""
        from dataclasses import replace

        from alphaapollo.domains.robotics.runtime.grasp_geometry import ParallelJawGraspGeometry

        self._require_active("read grasp geometry")
        read = getattr(self._backend, "grasp_geometry", None)
        geometry = read() if callable(read) else None
        if geometry is None:
            return None
        if not isinstance(geometry, ParallelJawGraspGeometry):
            raise ValueError("backend grasp geometry must be ParallelJawGraspGeometry")
        registry = self._camera_registry(self._backend.observe())
        public = next((name for name, key in registry.items() if key == geometry.camera), None)
        if public is None:
            raise ValueError("grasp geometry camera is not publicly available")
        return replace(geometry, camera=public)

    def jaw_openings_m(self) -> dict[str, float]:
        """Return measured pad separations for current named or explicitly mapped grippers."""
        self._require_active("read jaw openings")
        observation = self._backend.observe()
        values = observation.backend_metadata.get("jaw_openings_m", {})
        if not isinstance(values, Mapping):
            return {}
        arms = observation.state.get("arms", {})
        names = set(arms)
        if not names and values:
            from alphaapollo.domains.robotics.runtime.gripper_commands import (
                NUMERIC_GRIPPER_COMMAND_ACTION,
                NUMERIC_GRIPPER_EEF_ACTION,
            )

            capabilities = self.action_capabilities()
            if capabilities is not None and (
                {NUMERIC_GRIPPER_COMMAND_ACTION, NUMERIC_GRIPPER_EEF_ACTION}
                & capabilities.semantic_actions
            ):
                # A legacy single-arm observation has no named-arm map. Accept
                # only explicit metric metadata keyed by its declared encoding.
                names = {spec.end_effector for spec in self.gripper_command_specs()}
        return {
            arm: float(value)
            for arm, value in values.items()
            if arm in names and type(value) in (float, int) and math.isfinite(value) and value >= 0
        }

    def reach_check(self, *, arm: str, waypoints: Sequence[Mapping[str, Any]]) -> list[dict]:
        """Robot-only prediction of whether bounded servo steps reach each pose.

        Waypoints are end-effector poses in the same frame as ``eef_pose``
        actions. Nothing moves and no step is spent; contact is not modelled.
        """

        self._require_active("check reach")
        check = getattr(self._backend, "reach_check", None)
        if not callable(check):
            raise RuntimeError("this episode does not expose a reach check")
        return check(arm=arm, waypoints=[dict(w) for w in waypoints])

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        """Optional robot-only controller preview; the required Episode protocol is unchanged."""
        self._require_active("preview_actions")
        preview = getattr(self._backend, "preview_actions", None)
        if not callable(preview):
            raise RuntimeError("this backend does not support nominal controller-target preview")
        return preview(actions)

    def _camera_registry(self, observation: Any) -> dict[str, str]:
        """Return current cameras using aliases reserved for the whole episode.

        A Backend camera key keeps its first alias forever. Vanished keys keep
        their aliases reserved so a different physical camera can never reuse
        them, but only keys present in this observation are returned as active.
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
        active_backend_keys = set(fresh.values())
        return {
            public_name: backend_key
            for public_name, backend_key in self._camera_aliases.items()
            if backend_key in active_backend_keys
        }

    def execute(self, action: RobotAction) -> PublicRobotTransition:
        return self.execute_guarded(action, before_dispatch=None)

    def execute_guarded(
        self, action: RobotAction, *, before_dispatch: Callable[[], None] | None
    ) -> PublicRobotTransition:
        self._require_active("execute")
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        action = action_with_scope(action)
        before = self._backend.status()
        # Once dispatch begins, a raised exception cannot prove whether the
        # native action happened. Keep the episode poisoned unless the complete
        # transition validates and can be projected onto the public contract.
        self._poisoned = True
        with occurrence(
            "public_action",
            boundary="public_episode_execute",
            backend_entered=True,
            steps_before=before.episode_steps_used,
            steps_after=None,
        ) as boundary:
            try:
                transition = execute_with_dispatch_guard(self._backend, action, before_dispatch)
            except Exception:
                # A synchronous Backend may reject before native dispatch. Its
                # complete atomic status proves that case recoverable; an advanced
                # or unreadable status remains fail-closed as possibly dispatched.
                try:
                    unchanged = self._backend.status() == before
                except Exception:
                    unchanged = False
                if unchanged:
                    self._poisoned = False
                raise
            public_transition = self._validated_transition(before, transition)
            if boundary is not None:
                boundary.journal.update(
                    boundary.parent_id, steps_after=public_transition.status.episode_steps_used
                )
            self._poisoned = False
            self._last_action = action
            return public_transition

    def gripper_command_specs(self):
        """Read explicit reset-scoped native command encodings without stepping."""
        from alphaapollo.domains.robotics.runtime.gripper_commands import gripper_channels

        self._require_active("read typed gripper command specs")
        read = getattr(self._backend, "gripper_command_specs", None)
        if not callable(read):
            return ()
        before = self._backend.status()
        specs = tuple(read())
        if self._backend.status() != before:
            self._poisoned = True
            raise RuntimeError("gripper capability discovery unexpectedly changed episode state")
        capabilities = self.action_capabilities()
        if capabilities is None:
            return ()
        gripper_channels(capabilities.native_layout, specs)
        return specs

    def native_gripper_commands(self) -> dict[str, float]:
        """Last acknowledged native scalar intent, never inferred from measured gap."""
        from alphaapollo.domains.robotics.runtime.gripper_commands import native_gripper_commands

        self._require_active("read native gripper commands")
        capabilities = self.action_capabilities()
        if capabilities is None:
            return {}
        specs = self.gripper_command_specs()
        if not specs:
            return {}
        return native_gripper_commands(self._last_action, capabilities.native_layout, specs)

    def gripper_command(self) -> bool | None:
        """Last validated single-arm command, never inferred from finger width.

        Unknown action layouts invalidate the command. All tool and policy actions
        pass through this boundary, so a primitive cannot retain stale local intent.
        """
        self._require_active("read gripper command")
        return None if self._last_action is None else self._commanded_gripper(self._last_action)

    def gripper_commands(self) -> dict[str, bool]:
        """Last validated named-arm commands; any other action invalidates them.

        Continuous opening fractions and measured finger widths do not establish
        boolean command intent. Return a fresh mapping rather than mutable action data.
        """
        self._require_active("read named gripper commands")
        action = self._last_action
        if action is None or action.kind != "eef_pose":
            return {}
        targets = action.arguments.get("targets")
        if not isinstance(targets, Mapping) or not targets:
            return {}
        if any(
            not isinstance(target, Mapping) or type(target.get("gripper_closed")) is not bool
            for target in targets.values()
        ):
            return {}
        return {name: target["gripper_closed"] for name, target in targets.items()}

    def _commanded_gripper(self, action: RobotAction) -> bool | None:
        if action.kind in {"eef_pose", "body_command"}:
            value = action.arguments.get("gripper_closed")
            return value if type(value) is bool else None
        if action.kind != "continuous":
            return None
        capabilities = self.action_capabilities()
        layout = None if capabilities is None else capabilities.native_layout
        if layout is None or action.kind != layout.action_kind:
            return None
        values = action.arguments.get("values")
        if not isinstance(values, Sequence) or len(values) != layout.dimensions:
            return None
        channel = layout.binary_gripper_channel
        if channel is None:
            return None
        offset, representation = channel
        value = values[offset]
        if type(value) not in (int, float) or not math.isfinite(value):
            return None
        if representation == "binary_close_01":
            return value >= 0.5
        return value > 0 if value != 0 else None

    def _validated_transition(
        self,
        before: RobotEpisodeStatus,
        transition: Any,
    ) -> PublicRobotTransition:
        after = self._backend.status()
        delta = after.episode_steps_used - before.episode_steps_used
        # The step-accounting contract: one RobotAction is exactly one native simulator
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
        # Status is the read-only audit channel used to recover authoritative
        # progress after an action result is lost or fails validation.
        self._require_initialized("read status")
        return self._backend.status()

    def action_capabilities(self) -> RobotActionCapabilities | None:
        """Forward optional reset-scoped facts without changing RobotEpisode's requirements."""

        self._require_active("read action capabilities")
        return read_robot_action_capabilities(self._backend)

    def camera_metadata(self) -> Mapping[str, Any]:
        """Return the current scene's calibration keyed by public camera names.

        The episode adapter is the one place that may see Backend camera keys;
        every consumer above it works with the public aliases and this adapter
        translates them back before any Backend call, so each advertised name
        round-trips through inspection, grounding, and back-projection.
        """

        self._require_active("read camera metadata")
        try:
            observation = self._backend.observe()
            cameras = _public_camera_metadata(observation.backend_metadata)
            registry = self._camera_registry(observation)
        except Exception:  # noqa: BLE001 - Backend details must stay private
            failure = _public_camera_failure("camera metadata read")
        else:
            failure = None
        if failure is not None:
            # Raise after leaving the handler so the private exception is not
            # retained as __context__ on the public failure.
            raise failure
        if not cameras:
            return cameras
        # Validate every allowed value as calibration data. Merely allowlisting
        # the field names would still let private strings cross inside them.
        return _freeze_public_json(
            {
                public_name: _public_camera_calibration(
                    cameras[backend_key],
                    camera=public_name,
                )
                for public_name, backend_key in registry.items()
                if backend_key in cameras
            }
        )

    def camera_names(self) -> tuple[str, ...]:
        """Return the public camera names valid for inspection and grounding."""

        self._require_active("read camera names")
        try:
            names = tuple(self._camera_registry(self._backend.observe()))
        except Exception:  # noqa: BLE001 - Backend details must stay private
            failure = _public_camera_failure("camera discovery")
        else:
            failure = None
        if failure is not None:
            raise failure
        return names

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint:
        """Ground one planner-visible pixel against the current stored frame."""

        self._require_active("back project")
        if not isinstance(self._backend, RobotGeometryBackend):
            raise RuntimeError("this episode does not expose live metric depth")
        try:
            observation = self._backend.observe()
            registry = self._camera_registry(observation)
        except Exception:  # noqa: BLE001 - Backend details must stay private
            failure = _public_camera_failure("back_project", camera=camera)
        else:
            failure = None
        if failure is not None:
            raise failure
        backend_camera = registry.get(camera)
        if backend_camera is None:
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(registry)}")
        try:
            backend_pixel_x, backend_pixel_y, dimensions = _resolve_stored_pixel(
                observation,
                registry=registry,
                camera=camera,
                backend_camera=backend_camera,
                pixel_x=pixel_x,
                pixel_y=pixel_y,
            )
            point = self._backend.back_project(
                camera=backend_camera,
                pixel_x=backend_pixel_x,
                pixel_y=backend_pixel_y,
            )
            if point.camera != backend_camera:
                raise ValueError("grounded point camera disagrees with the requested camera")
            if (point.pixel_x, point.pixel_y) != (backend_pixel_x, backend_pixel_y):
                raise ValueError("grounded point pixel disagrees with the requested stored pixel")
            if dimensions is not None and (point.image_width, point.image_height) != (
                dimensions["width"],
                dimensions["height"],
            ):
                raise ValueError("grounded point image size disagrees with camera metadata")
            # ``episode_steps_used`` is an atomic Backend status field. Do not
            # let a stale or malformed geometry result create a conflicting
            # counter in the public inspection payload.
            if point.steps_used != self._backend.status().episode_steps_used:
                raise ValueError("grounded point step count disagrees with episode status")
            public_point = RobotGroundedPoint(
                camera=camera,
                # The private Backend reports the stored pixel it grounded;
                # callers must continue to receive the point they selected in
                # the planner-visible frame.
                pixel_x=pixel_x,
                pixel_y=pixel_y,
                image_width=(point.image_width if dimensions is None else dimensions["width"]),
                image_height=(point.image_height if dimensions is None else dimensions["height"]),
                depth_m=point.depth_m,
                world_xyz=point.world_xyz,
                steps_used=point.steps_used,
                observation_timestamp=point.observation_timestamp,
            )
        except Exception:  # noqa: BLE001 - Backend details must stay private
            failure = _public_camera_failure("back_project", camera=camera)
        else:
            failure = None
        if failure is not None:
            raise failure
        # Re-label with the public alias so the Backend camera key never
        # leaves the adapter.
        return public_point

    def surface_objects(self, *, camera: str) -> dict:
        """Surfaces above the support plane in one planner-visible depth view."""

        self._require_active("locate objects")
        measure = getattr(self._backend, "surface_objects", None)
        if not callable(measure):
            raise RuntimeError("this episode does not expose a metric surface map")
        try:
            observation = self._backend.observe()
            registry = self._camera_registry(observation)
            public = to_public_robot_observation(observation, camera_name_map=registry)
            view = next((item for item in public.rgb_views if item.name == camera), None)
            upright = (
                view is not None
                and planner_image_transform(view.orientation) is PlannerImageTransform.IDENTITY
            )
        except Exception:  # noqa: BLE001 - Backend details must stay private
            failure = _public_camera_failure("surface_objects", camera=camera)
        else:
            failure = None
        if failure is not None:
            raise failure
        backend_camera = registry.get(camera)
        if backend_camera is None:
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(registry)}")
        if not upright:
            raise ValueError("surface map requires an upright planner-visible view")
        return dict(measure(camera=backend_camera), camera=camera)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._backend.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("robot episode is closed")

    def _require_initialized(self, operation: str) -> None:
        self._require_open()
        if not self._active:
            raise RuntimeError(f"reset must be called before {operation}")

    def _require_active(self, operation: str) -> None:
        self._require_initialized(operation)
        if self._poisoned:
            raise RuntimeError(
                "this robot episode is poisoned: an action was dispatched but its "
                "result could not be validated, so only status() and close() are allowed"
            )


__all__ = ["HAND_IN_ACTION", "BackendRobotEpisode"]
