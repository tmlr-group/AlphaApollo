# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""The RoboCasa backend: one kitchen episode through RoboCasa365.

Backend interaction only (issue #252): scenes are created through
``robocasa.utils.env_utils.create_env`` (robosuite ``make`` with
``layout_ids``/``style_ids``/``seed``), a built scene is reused across
resets by refreshing the placement RNG (robosuite carries seeding as plain
``env.seed``/``env.rng`` attributes), and the skill primitives drive the
mobile manipulator's OSC-delta composite controller with proportional
waypoint tracking in the robot base frame. Episode budgets and authoritative
termination live in ``common/environment/robotics``.

The PandaOmron rig is the verified default embodiment (RoboCasa365's reset
logic repositions its mobile base and its default cameras are Omron-only):
left/right agentview + eye-in-hand.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotEpisodeSpec,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)

__all__ = ["RoboCasaBackend", "configure_render_backend"]

_RENDER_BACKENDS = {"egl", "glfw", "osmesa"}

#: Admissible skill primitives and their argument names.
ACTION_SIGNATURES: dict[str, tuple[str, ...]] = {
    "pick_place": ("object", "location"),
    "grasp": ("object",),
    "place": ("location",),
}

# --- skill runtime constants (verified against the live simulator) ---
_MAX_SEGMENT_STEPS = 120
_DELTA_CLAMP = 1.0
_POSITION_TOL = 0.04
_GRASP_POSITION_TOL = 0.03
_LIFT_HEIGHT = 0.15
_APPROACH_CLEARANCE = 0.06
_GRASP_DEPTH = -0.005
_FRONT_APPROACH_OFFSET = np.array([0.0, 0.3, 0.08])
_GRIP_CLOSE = 1.0
_GRIP_OPEN = -1.0


def configure_render_backend(backend: str) -> None:
    """Pin ``MUJOCO_GL`` before MuJoCo loads; no-op once it already has."""

    if backend not in _RENDER_BACKENDS:
        allowed = ", ".join(sorted(_RENDER_BACKENDS))
        raise ValueError(f"render backend must be one of {allowed}; got {backend!r}")
    if "mujoco" in sys.modules:
        return
    os.environ["MUJOCO_GL"] = backend


def _won(env: Any, info: Mapping[str, Any]) -> bool:
    for key in ("won", "success"):
        if key in info:
            return bool(info[key])
    target = getattr(env, "unwrapped", env)
    check = getattr(target, "_check_success", None)
    return bool(check()) if callable(check) else False


class RoboCasaBackend:
    """One RoboCasa kitchen episode behind the RobotBackend contract."""

    action_signatures = ACTION_SIGNATURES

    def __init__(self, config: Mapping[str, Any] | None = None):
        try:
            import robocasa  # noqa: F401  (registers the kitchen envs)
        except ImportError as exc:
            raise ImportError(
                "RoboCasa support requires the robocasa runtime; see "
                "docs/environments/robotic.md and the UPSTREAM notes beside "
                "this package"
            ) from exc
        options = dict(config or {})
        backend = options.pop("render_backend", None)
        if backend is not None:
            configure_render_backend(str(backend))
        self.robots = str(options.pop("robots", "PandaOmron"))
        self.camera_names = list(
            options.pop(
                "camera_names",
                ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
            )
        )
        self._create_options = options
        self.env: Any = None
        self._signature: tuple[str, int | None, int | None] | None = None

    def _create_env(self, spec: RobotEpisodeSpec, seed: int) -> Any:
        from robocasa.utils.env_utils import create_env

        return create_env(
            env_name=spec.task_name,
            robots=self.robots,
            seed=int(seed),
            layout_ids=spec.layout_id,
            style_ids=spec.style_id,
            render_onscreen=False,
            camera_names=list(self.camera_names),
            **dict(self._create_options),
        )

    def reset(self, spec: RobotEpisodeSpec) -> RobotResetResult:
        signature = (str(spec.task_name), spec.layout_id, spec.style_id)
        seed = int(spec.scene_seed if spec.scene_seed is not None else 0) % 2**31
        if self.env is None or signature != self._signature:
            self.env = self._create_env(spec, seed)
            self._signature = signature
        # robocasa carries placement seeding as plain attributes; refreshing
        # both makes the episode reproducible without rebuilding the scene.
        self.env.seed = seed
        self.env.rng = np.random.default_rng(seed)
        observation = self._observe(self.env.reset())
        return RobotResetResult(
            observation=observation,
            info={"data_source": "robocasa", "task_name": spec.task_name},
        )

    def get_observation(self) -> RobotObservation:
        if self.env is None:
            raise RuntimeError("RoboCasa backend must be reset before observation")
        return self._last_observation

    def execute(self, action: RobotAction) -> RobotTransition:
        if self.env is None:
            raise RuntimeError("RoboCasa backend must be reset before execute")
        if action.command not in self.action_signatures:
            raise ValueError(f"Unknown RoboCasa skill: {action.command!r}")
        steps_used, state_changed, failure, observation, info = _execute_skill(
            self.env, action, camera_names=self.camera_names
        )
        won = _won(self.env, info)
        done = bool(won)
        return RobotTransition(
            observation=observation,
            reward=float(won) if done else 0.0,
            done=done,
            success=bool(won) if done else None,
            termination_reason="success" if done else None,
            steps_used=steps_used,
            info={
                "data_source": "robocasa",
                "action_is_effective": state_changed,
                **({"skill_failure_reason": failure} if failure else {}),
                **info,
            },
        )

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
        self.env = None

    # --- observation assembly ---

    def _observe(self, observation: Mapping[str, Any] | Any) -> RobotObservation:
        task_name = self._signature[0] if self._signature else None
        images: dict[str, Any] = {}
        state: dict[str, Any] = {}
        text_parts = [f"task={task_name or 'unknown'}"]
        if isinstance(observation, Mapping):
            for camera in self.camera_names:
                key = f"{camera}_image"
                if key in observation:
                    images[camera] = np.asarray(observation[key])
            for key in ("robot0_eef_pos", "robot0_gripper_qpos"):
                if key in observation:
                    state[key] = np.asarray(observation[key]).tolist()
            eef = state.get("robot0_eef_pos")
            if eef is not None:
                coordinates = ", ".join(f"{value:.2f}" for value in eef)
                text_parts.append(f"end-effector at ({coordinates})")
            gripper = state.get("robot0_gripper_qpos")
            if gripper is not None:
                text_parts.append(f"gripper={gripper}")
        result = RobotObservation(
            text=" | ".join(text_parts),
            images=images,
            state=state,
            task_name=task_name,
        )
        self._last_observation = result
        return result


# --- scripted skill runtime -------------------------------------------------

_LOCATION_REF_ALIASES = {
    "cabinet": ("cab", "cabinet"),
    "counter": ("counter",),
    "sink": ("sink",),
}


def _eef_pos(env: Any) -> np.ndarray:
    return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]])


def _obj_pos(env: Any, obj_name: str) -> np.ndarray:
    return np.array(env.sim.data.body_xpos[env.obj_body_id[obj_name]])


def _obj_half_height(env: Any, obj_name: str) -> float:
    obj = env.objects[obj_name]
    size = getattr(obj, "size", None)
    if size is not None:
        return float(np.max(np.abs(np.asarray(size))))
    return 0.03


def _world_to_base_delta(env: Any, delta_world: np.ndarray) -> np.ndarray:
    """Rotate a world-frame delta into the robot base frame (OSC input frame)."""

    robot = env.robots[0]
    w, x, y, z = env.sim.data.get_body_xquat(robot.robot_model.root_body)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            cos * delta_world[0] + sin * delta_world[1],
            -sin * delta_world[0] + cos * delta_world[1],
            delta_world[2],
        ]
    )


def _resolve_object(env: Any, name: str) -> str:
    name = name.strip().lower()
    for obj_name in env.objects:
        lang = env.get_obj_lang(obj_name)
        if name in lang.lower():
            return obj_name
    primary = "obj" if "obj" in env.objects else None
    if primary is None and len(env.objects) == 1:
        return next(iter(env.objects))
    if primary is None:
        raise ValueError(f"no object matches {name!r}")
    return primary


def _fixture_target(fixture: Any) -> np.ndarray | None:
    sites = fixture.get_int_sites(relative=False)
    if sites:
        corner, _px, _py, top = next(iter(sites.values()))
        return np.asarray(corner) + 0.5 * (np.asarray(top) - np.asarray(corner))
    position = getattr(fixture, "pos", None)
    return None if position is None else np.asarray(position)


def _resolve_location(env: Any, name: str) -> np.ndarray:
    """World-frame place target for a language location name.

    The task's own registered fixture refs (``fixture_refs``) know which
    cabinet/counter this task means; only fall back to a type scan when no
    registered ref matches.
    """

    from robocasa.models.fixtures import Cabinet, Counter, Sink

    wanted = name.strip().lower()
    refs = dict(getattr(env, "fixture_refs", None) or {})
    for alias in _LOCATION_REF_ALIASES.get(wanted, (wanted,)):
        for ref_name, value in refs.items():
            if alias not in ref_name:
                continue
            candidates = value if isinstance(value, (tuple, list)) else (value,)
            for fixture in candidates:
                target = _fixture_target(fixture) if hasattr(fixture, "get_int_sites") else None
                if target is not None:
                    return target
    type_map = {
        "cabinet": Cabinet,
        "counter": Counter,
        "sink": Sink,
    }
    fixture_type = next((cls for key, cls in type_map.items() if key in wanted), None)
    for fixture in env.fixtures.values():
        if fixture_type is not None and not isinstance(fixture, fixture_type):
            continue
        target = _fixture_target(fixture)
        if target is not None:
            return target
    raise ValueError(f"no fixture matches location {name!r}")


def _move_to(
    env: Any,
    target: np.ndarray,
    *,
    gripper: float,
    max_steps: int = _MAX_SEGMENT_STEPS,
    tolerance: float = _POSITION_TOL,
) -> tuple[int, bool, Any]:
    """Track one waypoint with proportional OSC deltas; returns (steps, reached, obs).

    The OSC controller consumes deltas in the robot base frame and the
    composite controller needs the arm control-mode channel set; saturated
    commands move the EEF roughly 2 cm per control step.
    """

    observation = None
    for step in range(1, max_steps + 1):
        error = target - _eef_pos(env)
        reached = bool(np.linalg.norm(error) <= tolerance)
        delta = (
            np.zeros(3)
            if reached
            else np.clip(_world_to_base_delta(env, error * 3.0), -_DELTA_CLAMP, _DELTA_CLAMP)
        )
        action = np.zeros(12)
        action[0:3] = delta
        action[6] = gripper
        action[11] = 1.0
        observation, _reward, _done, _info = env.step(action)
        if reached:
            return step, True, observation
    return max_steps, False, observation


def _hold(env: Any, gripper: float, steps: int) -> tuple[int, Any]:
    observation = None
    for _ in range(steps):
        action = np.zeros(12)
        action[6] = gripper
        action[11] = 1.0
        observation, _reward, _done, _info = env.step(action)
    return steps, observation


def _grasp(env: Any, obj_name: str) -> tuple[int, bool, Any]:
    total = 0
    before = _obj_pos(env, obj_name)
    half_height = _obj_half_height(env, obj_name)
    above = before + np.array([0.0, 0.0, half_height + _APPROACH_CLEARANCE])
    steps, reached, obs = _move_to(env, above, gripper=_GRIP_OPEN)
    total += steps
    if not reached:
        return total, False, obs
    # Descend so the fingers straddle the object body, not hover above its top.
    grasp_at = before + np.array([0.0, 0.0, _GRASP_DEPTH])
    steps, reached, obs = _move_to(env, grasp_at, gripper=_GRIP_OPEN, tolerance=_GRASP_POSITION_TOL)
    total += steps
    if not reached:
        return total, False, obs
    steps, obs = _hold(env, _GRIP_CLOSE, 25)
    total += steps
    steps, _reached, obs = _move_to(
        env, grasp_at + np.array([0.0, 0.0, _LIFT_HEIGHT]), gripper=_GRIP_CLOSE
    )
    total += steps
    lifted = bool(np.linalg.norm(_obj_pos(env, obj_name) - before) > 0.05)
    return total, lifted, obs


def _place(env: Any, location: str, *, held_object: str | None) -> tuple[int, bool, Any]:
    total = 0
    target = _resolve_location(env, location)
    above = target + np.array([0.0, 0.0, _LIFT_HEIGHT])
    # Stage in front of the fixture first, then insert horizontally: a
    # straight vertical descent lands the arm on the cabinet's ceiling.
    front = target + _FRONT_APPROACH_OFFSET
    steps, reached, obs = _move_to(env, above, gripper=_GRIP_CLOSE)
    total += steps
    if not reached:
        return total, False, obs
    steps, reached, obs = _move_to(env, front, gripper=_GRIP_CLOSE)
    total += steps
    if not reached:
        return total, False, obs
    steps, reached, obs = _move_to(env, target, gripper=_GRIP_CLOSE, tolerance=0.05)
    total += steps
    if not reached:
        return total, False, obs
    steps, obs = _hold(env, _GRIP_OPEN, 20)
    total += steps
    steps, _reached, obs = _move_to(env, front, gripper=_GRIP_OPEN)
    total += steps
    moved = True
    if held_object is not None:
        moved = bool(np.linalg.norm(_obj_pos(env, held_object) - target) < 0.3)
    return total, moved, obs


def _execute_skill(
    env: Any,
    action: RobotAction,
    *,
    camera_names: tuple[str, ...] | list[str],
) -> tuple[int, bool, str | None, RobotObservation, dict[str, Any]]:
    """Run one skill to completion; the caller builds the transition."""

    if action.command == "grasp":
        obj_name = _resolve_object(env, action.args["object"])
        steps, ok, obs = _grasp(env, obj_name)
        return (
            steps,
            ok,
            None if ok else "grasp_failed",
            _observation_from(env, obs, camera_names),
            {"object": obj_name},
        )
    if action.command == "place":
        held = next((name for name in ("obj",) if name in getattr(env, "objects", {})), None)
        steps, ok, obs = _place(env, action.args["location"], held_object=held)
        return (
            steps,
            ok,
            None if ok else "place_failed",
            _observation_from(env, obs, camera_names),
            {},
        )
    if action.command == "pick_place":
        obj_name = _resolve_object(env, action.args["object"])
        steps_grasp, ok, obs = _grasp(env, obj_name)
        if not ok:
            return (
                steps_grasp,
                False,
                "grasp_failed",
                _observation_from(env, obs, camera_names),
                {"object": obj_name},
            )
        steps_place, ok_place, obs = _place(env, action.args["location"], held_object=obj_name)
        total = steps_grasp + steps_place
        failure = None if ok_place else "place_failed"
        return (
            total,
            ok_place,
            failure,
            _observation_from(env, obs, camera_names),
            {"object": obj_name},
        )
    raise ValueError(f"no runtime for skill {action.command!r}")


def _observation_from(env: Any, obs: Any, camera_names) -> RobotObservation:
    """Assemble a RobotObservation from the last raw sim observation."""

    task_name = getattr(env, "name", None) or "unknown"
    images = {}
    state = {}
    text_parts = [f"task={task_name}"]
    if isinstance(obs, Mapping):
        for camera in camera_names:
            key = f"{camera}_image"
            if key in obs:
                images[camera] = np.asarray(obs[key])
        for key in ("robot0_eef_pos", "robot0_gripper_qpos"):
            if key in obs:
                state[key] = np.asarray(obs[key]).tolist()
    eef = state.get("robot0_eef_pos")
    if eef is not None:
        coordinates = ", ".join(f"{value:.2f}" for value in eef)
        text_parts.append(f"end-effector at ({coordinates})")
    gripper = state.get("robot0_gripper_qpos")
    if gripper is not None:
        text_parts.append(f"gripper={gripper}")
    return RobotObservation(
        text=" | ".join(text_parts), images=images, state=state, task_name=task_name
    )
