"""Scripted stand-in for the in-container ``robot`` module, for skill script tests.

Same call shapes and result dicts as the default toolset's move, grasp and release
(``DefaultToolset`` receipts plus steps_remaining, seconds_remaining, episode_ended).
The arm travels in a straight line at the profile's step size; nothing else is
simulated. ``FAKE_ROBOT_SCENARIO`` (JSON) scripts deviations by 1-based call number
per tool, e.g. ``{"move": {"3": "stalled"}, "grasp": {"1": "no_contact"}}``:

    move:   stalled | unreachable | max_steps | drop | raise | refused | done
    grasp:  no_contact | timeout | done
    (done: the call finishes normally and the episode is over with steps left, as
    when the task is achieved on that step; reported as episode_ended: true)
    steps_remaining: the episode's step budget (default 800)
    quiet_end: when the budget runs out on the last step of a call, keep that call's
               own stop_reason and report the end only as "flag" (episode_ended: true)
               or only as "steps" (steps_remaining: 0)
    stall_error_m:   how far short a stalled move stops (default 0.05)
    gripper_settles: true: grasp and release end after 3 steps with stop_reason "settled",
                     as the toolsets from v1.2.1 report a gripper whose fingers stopped moving

``FAKE_ROBOT_LOG`` names a file that receives one JSON line per call.
"""

import json
import math
import os

_SCENARIO = json.loads(os.environ.get("FAKE_ROBOT_SCENARIO", "{}"))
_LOG = os.environ.get("FAKE_ROBOT_LOG")
_STEP_M = {"approach": 0.04, "precision": 0.01}
_TOL_M = {"approach": 0.02, "precision": 0.005}
_OPEN_M, _OBJECT_M = 0.088, 0.03

_HOME = {
    "left": [-0.30, -0.35, 0.92, 0.0, 0.0, 0.0],
    "right": [0.30, -0.35, 0.92, 0.0, 0.0, 0.0],
}
_pose = {arm: list(_SCENARIO.get("start_pose", {}).get(arm, pose)) for arm, pose in _HOME.items()}
_holding = {arm: arm in _SCENARIO.get("holding", ()) for arm in _HOME}
_opening = {arm: _OBJECT_M if _holding[arm] else _OPEN_M for arm in _HOME}
_opening.update(_SCENARIO.get("start_opening", {}))
_calls = {"move": 0, "grasp": 0, "release": 0}
_state = {"remaining": int(_SCENARIO.get("steps_remaining", 800)), "ended": False}
_QUIET = _SCENARIO.get("quiet_end")


def _scripted(tool):
    _calls[tool] += 1
    return _SCENARIO.get(tool, {}).get(str(_calls[tool]))


def _arms():
    return {
        arm: {"pose": [round(v, 3) for v in _pose[arm]], "opening_m": round(_opening[arm], 4)}
        for arm in _pose
    }


def _spend(steps):
    """Steps actually executed; the episode ends when its budget is used up."""

    used = min(steps, _state["remaining"])
    _state["remaining"] -= used
    if _state["remaining"] == 0:
        _state["ended"] = True
    return used


def _finish(tool, arguments, result):
    result["steps_remaining"] = _state["remaining"]
    result["seconds_remaining"] = 5000.0
    if _state["ended"] and _QUIET != "steps":
        result["episode_ended"] = True
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"tool": tool, "arguments": arguments, "result": result}) + "\n")
    return result


def _over(tool, arguments):
    return _finish(tool, arguments, {"executed": False, "stop_reason": "episode_ended"})


def move(targets, profile="approach", max_steps=24):
    arguments = {"targets": targets, "profile": profile}
    scripted = _scripted("move")
    if _state["ended"]:
        return _over("move", arguments)
    if scripted == "raise":
        raise ConnectionError("robot entry is not reachable")
    if scripted == "refused":
        return _finish("move", arguments, {"executed": False, "error": "bad_argument: scripted"})
    arm, goal = targets[0]["arm"], [float(v) for v in targets[0]["pose"]]
    if scripted == "unreachable":
        result = {
            "executed": False,
            "stop_reason": "unreachable",
            "arms": _arms(),
            "steps_used": 0,
            "error": f"unreachable: no joint solution for the {arm} arm at this pose.",
            "unreachable_arms": [arm],
        }
        return _finish("move", arguments, result)
    start = _pose[arm]
    distance = math.dist(start[:3], goal[:3])
    wanted = math.ceil(distance / _STEP_M[profile] - 1e-9)
    if scripted == "stalled":
        # Stops short of the goal after making no progress for the stall window.
        travel = max(0.0, distance - float(_SCENARIO.get("stall_error_m", 0.05)))
        wanted, stop_reason = math.ceil(travel / _STEP_M[profile]) + 6, "stalled"
    elif scripted == "max_steps" or wanted > max_steps:
        travel, wanted, stop_reason = distance / 2, max_steps, "max_steps"
    else:
        travel, stop_reason = distance, "reached"
    used = _spend(wanted)
    if used < wanted:
        travel, stop_reason = travel * used / wanted, "episode_ended"
    elif _state["ended"] and not _QUIET:
        stop_reason = "episode_ended"
    fraction = travel / distance if distance else 1.0
    _pose[arm] = [s + (g - s) * fraction for s, g in zip(start[:3], goal[:3], strict=True)]
    _pose[arm] += goal[3:]
    if scripted == "drop" and _holding[arm]:
        _holding[arm], _opening[arm] = False, 0.0
    if scripted == "done":
        _state["ended"] = True
    error = math.dist(_pose[arm][:3], goal[:3])
    result = {"executed": used > 0, "stop_reason": stop_reason, "arms": _arms()}
    result["steps_used"] = used
    result["arms"][arm].update(
        pose_reached=error <= _TOL_M[profile],
        position_error_m=round(error, 4),
        orientation_error_rad=0.0,
    )
    return _finish("move", arguments, result)


def _gripper(tool, arms, steps, close):
    arguments = {"arms": arms}
    scripted = _scripted(tool)
    if _state["ended"]:
        return _over(tool, arguments)
    settles = bool(_SCENARIO.get("gripper_settles")) and scripted != "timeout"
    if settles:
        steps = min(steps, 3)
    used = _spend(steps)
    stop_reason = "completed" if used == steps and scripted != "timeout" else "timeout"
    if settles and used == steps:
        stop_reason = "settled"
    if _state["ended"] and not (_QUIET and used == steps):
        stop_reason = "episode_ended"
    if scripted == "done":
        _state["ended"] = True
    for arm in arms:
        _holding[arm] = close and scripted != "no_contact"
        _opening[arm] = (_OBJECT_M if _holding[arm] else 0.0) if close else _OPEN_M
    result = {"executed": used > 0, "stop_reason": stop_reason, "arms": _arms()}
    result["steps_used"] = used
    if close:
        for arm in arms:
            result["arms"][arm]["contact"] = _opening[arm] > 0.004
    return _finish(tool, arguments, result)


def grasp(arms, steps=10):
    return _gripper("grasp", arms, steps, True)


def release(arms, opening_m=None, steps=10):
    return _gripper("release", arms, steps, False)


def observe(cameras=None):
    arms = _arms()
    for arm, block in arms.items():
        block["home_pose"] = list(_HOME[arm])
    return _finish("observe", {"cameras": cameras}, {"arms": arms})


def locate(points):
    raise NotImplementedError("the fake robot module has no cameras")


def wait(steps):
    used = _spend(steps)
    return _finish("wait", {"steps": steps}, {"executed": used > 0, "steps_used": used})


def above(point, height):
    values = [float(value) for value in point]
    values[2] += float(height)
    return values


def distance(a, b):
    return math.dist([float(v) for v in a[:3]], [float(v) for v in b[:3]])


def top_down_pose(point, yaw=0.0):
    return [float(point[0]), float(point[1]), float(point[2]), 0.0, math.pi / 2, float(yaw)]
