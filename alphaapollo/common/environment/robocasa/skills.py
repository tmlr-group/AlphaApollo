# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Scripted skill-primitive runtime for the RoboCasa worker.

First-cut primitives drive the mobile manipulator's OSC-delta composite
controller with proportional waypoint tracking toward world positions read
straight from the sim state (``body_xpos`` for objects, the EEF site for the
gripper, fixture interior sites for place targets). The base stays parked:
arm deltas plus gripper only, with the base channels zeroed.

Object arguments are language names ("bowl"); they resolve to the logical
object handles ("obj", "distr_counter", ...) through RoboCasa's own
``get_obj_lang`` mapping, falling back to the task's primary graspable
object when the name does not match. Location arguments ("cabinet",
"counter") resolve to fixtures by type.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from alphaapollo.common.environment.robocasa.projection import SkillCommand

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


def _eef_pos(env: Any) -> np.ndarray:
    return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]])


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


def _obj_pos(env: Any, obj_name: str) -> np.ndarray:
    return np.array(env.sim.data.body_xpos[env.obj_body_id[obj_name]])


def _obj_half_height(env: Any, obj_name: str) -> float:
    obj = env.objects[obj_name]
    size = getattr(obj, "size", None)
    if size is not None:
        return float(np.max(np.abs(np.asarray(size))))
    return 0.03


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


_LOCATION_REF_ALIASES = {
    "cabinet": ("cab", "cabinet"),
    "counter": ("counter",),
    "sink": ("sink",),
}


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


def execute_skill(
    env: Any,
    skill: SkillCommand,
) -> tuple[int, bool, str | None, Any, dict[str, Any]]:
    """Run one skill to completion; returns (steps_used, state_changed, failure, obs, info).

    The cumulative low-level budget is enforced by the worker's truncation
    check; individual segments have their own step caps.
    """

    if skill.name == "grasp":
        obj_name = _resolve_object(env, skill.args["object"])
        steps, ok, obs = _grasp(env, obj_name)
        return steps, ok, None if ok else "grasp_failed", obs, {"object": obj_name}
    if skill.name == "place":
        held = next(
            (name for name in ("obj",) if name in getattr(env, "objects", {})),
            None,
        )
        steps, ok, obs = _place(env, skill.args["location"], held_object=held)
        return steps, ok, None if ok else "place_failed", obs, {}
    if skill.name == "pick_place":
        obj_name = _resolve_object(env, skill.args["object"])
        steps_grasp, ok, obs = _grasp(env, obj_name)
        if not ok:
            return steps_grasp, False, "grasp_failed", obs, {"object": obj_name}
        steps_place, ok_place, obs = _place(env, skill.args["location"], held_object=obj_name)
        total = steps_grasp + steps_place
        failure = None if ok_place else "place_failed"
        return total, ok_place, failure, obs, {"object": obj_name}
    raise ValueError(f"no runtime for skill {skill.name!r}")
