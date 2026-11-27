"""Grasp one object from above with one arm and lift it; it ends holding the object.

    python skills/c5_stage_skills/scripts/grasp_and_lift.py \
        --arm left --pick -0.12 0.05 0.79 --yaw 1.57

Stages: open, approach_pick, descend_pick, grasp, lift. At the first unexpected result
it stops, prints one status line and one JSON summary line, and sends nothing more
(after a failed descent, grasp, or slip during lift it opens and rises clear).
Exit status: 0 held, 1 stopped, 2 bad arguments (nothing moved).
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from robot import grasp, move, observe, release

ARMS = ("left", "right")
TABLE_Z_M = 0.765
CLEARANCE_M = 0.10
GRASP_DEPTH_M = 0.02
MAX_GRASP_DEPTH_M = 0.08
LIFT_M = 0.05
MOVE_CALLS = 3
MIN_HELD_OPENING_M = 0.004
DESCEND_TOLERANCE_M = 0.015
DOWN_PITCH = math.pi / 2
GRIPPER_DONE = ("completed", "settled")


class BadArgument(ValueError):
    """A mistake in the arguments: reported before anything moves."""


class _Stop(Exception):
    def __init__(self, stage: str, reason: str):
        super().__init__(reason)
        self.stage, self.reason = stage, reason


def _number(name, value, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise BadArgument(f"{name} = {value!r} must be a number from {low:g} to {high:g}")
    return float(value)


def _point(name, value):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in value
        )
    ):
        raise BadArgument(f"{name} must be three numbers [x, y, z] in metres")
    return [float(v) for v in value]


class Stages:
    """Shared stage runner: calls, stop checks, and summary formatting."""

    def __init__(self, arm: str):
        self.arm = arm
        self.stages: list[dict] = []
        self.used = 0
        self.ended = False
        self.contact: bool | None = None
        self.last: dict = {}

    def _record(self, result: dict) -> None:
        if "arms" in result or "steps_remaining" in result:
            self.last = result
        if (
            result.get("stop_reason") == "episode_ended"
            or result.get("episode_ended")
            or result.get("steps_remaining") == 0
        ):
            self.ended = True

    def call(self, stage, tool, calls=1, **arguments):
        """One stage: the last call's result."""

        result, steps = {}, 0
        for _ in range(calls):
            if self.ended:
                result = {"stop_reason": "episode_ended"}
                break
            try:
                result = dict(tool(**arguments))
            except Exception as error:
                result = {"stop_reason": "error", "error": f"{type(error).__name__}: {error}"}
            if "stop_reason" not in result:
                result["stop_reason"] = "refused"
            steps += int(result.get("steps_used") or 0)
            self._record(result)
            if result["stop_reason"] != "max_steps":
                break
        self.used += steps
        self.stages.append({"stage": stage, "stop_reason": result["stop_reason"], "steps": steps})
        return result

    def look(self, stage):
        """observe (no control step, not a stage): the result, or a stop at ``stage``."""

        self.check_ended(stage)
        try:
            result = dict(observe())
        except Exception as error:
            raise _Stop(stage, f"{type(error).__name__}: {error}") from None
        if not isinstance(result.get("arms"), dict):
            raise _Stop(stage, str(result.get("error") or "observe returned no arms"))
        self._record(result)
        self.check_ended(stage)
        return result

    def move_to(self, stage, pose, profile="approach", arm=None):
        target = {"arm": arm or self.arm, "pose": [float(v) for v in pose]}
        return self.call(stage, move, calls=MOVE_CALLS, targets=[target], profile=profile)

    def go(self, stage, x, y, z, heading, profile="approach"):
        """A top-down pose of this arm's grasp site."""

        return self.move_to(stage, [x, y, z, 0.0, DOWN_PITCH, heading], profile)

    def measured(self, result, arm=None):
        return result.get("arms", {}).get(arm or self.arm, {})

    def why(self, result):
        if self.ended:
            return "episode_ended"
        return str(result.get("error") or result["stop_reason"])

    def check_ended(self, stage):
        if self.ended:
            raise _Stop(stage, "episode_ended")

    def lost(self, result):
        """The measured gap says the closed fingers hold nothing."""

        opening = self.measured(result).get("opening_m")
        return opening is not None and opening <= MIN_HELD_OPENING_M

    def back_off(self, rise_z):
        """Open and rise to ``rise_z`` where it is (nothing is sent after the episode ended)."""

        opened = self.call("recover_open", release, arms=[self.arm])
        pose = self.measured(opened).get("pose")
        if pose:
            self.go("recover_rise", pose[0], pose[1], rise_z, pose[5])

    def run(self, sequence, done, arms=None):
        """Run ``sequence`` and return summary; ``done`` is its result when no stage stopped."""

        summary: dict = {"result": done}
        try:
            sequence()
        except _Stop as stop:
            summary = {"result": stop.stage, "reason": stop.reason}
        summary.update(stages=self.stages, steps_used=self.used)
        if self.contact is not None:
            summary["contact_at_grasp"] = self.contact
        last = self.last
        keys = ("pose", "opening_m")
        if arms is None and self.measured(last):
            summary["arm"] = {
                key: self.measured(last)[key] for key in keys if key in self.measured(last)
            }
        elif arms is not None:
            blocks = {arm: self.measured(last, arm) for arm in arms if self.measured(last, arm)}
            if blocks:
                summary["arms"] = {
                    arm: {key: block[key] for key in keys if key in block}
                    for arm, block in blocks.items()
                }
        for key in ("steps_remaining", "seconds_remaining"):
            if last.get(key) is not None:
                summary[key] = last[key]
        return summary


def report(summary, done, line):
    """Print the first line and the JSON summary line; return the exit status."""

    if summary["result"] == done:
        print(line)
    elif summary["result"] == "bad_argument":
        print(f"bad_argument: {summary['reason']}. Nothing moved.")
    else:
        print(f"stopped at {summary['result']}: {summary['reason']}")
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return {done: 0, "bad_argument": 2}.get(summary["result"], 1)


def arguments_of(parser, argv, required):
    """Parse flags merged over --json (flags win), checked for ``required``."""

    options = vars(parser.parse_args(argv))
    try:
        arguments = json.loads(options.pop("json") or "{}")
    except json.JSONDecodeError as error:
        raise BadArgument(str(error)) from None
    if not isinstance(arguments, dict):
        raise BadArgument("--json must be one JSON object")
    arguments.update({key: value for key, value in options.items() if value is not None})
    missing = [key for key in required if key not in arguments]
    if missing:
        raise BadArgument(f"missing {missing}")
    return arguments


def grasp_and_lift(
    arm,
    pick,
    yaw,
    grasp_depth_m=GRASP_DEPTH_M,
    object_height_m=None,
    clearance_m=CLEARANCE_M,
    lift_m=LIFT_M,
):
    """Grasp and lift one object and return the summary dict."""

    if arm not in ARMS:
        raise BadArgument("arm must be left or right")
    px, py, pz = _point("pick", pick)
    yaw = _number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    depth = _number("grasp_depth_m", grasp_depth_m, 0.0, MAX_GRASP_DEPTH_M)
    height = _number(
        "object_height_m",
        max(0.01, pz - TABLE_Z_M) if object_height_m is None else object_height_m,
        0.005,
        0.5,
    )
    clearance = _number("clearance_m", clearance_m, 0.02, 0.30)
    lift = _number("lift_m", lift_m, 0.01, 0.10)
    grasp_z = pz - depth
    run = Stages(arm)

    def sequence():
        opened = run.call("open", release, arms=[arm])
        if opened["stop_reason"] not in GRIPPER_DONE:
            raise _Stop("open", run.why(opened))

        approach = run.go("approach_pick", px, py, pz + clearance, yaw)
        if approach["stop_reason"] != "reached":
            raise _Stop("approach_pick", run.why(approach))

        descend = run.go("descend_pick", px, py, grasp_z, yaw, "precision")
        run.check_ended("descend_pick")
        error = run.measured(descend).get("position_error_m")
        if descend["stop_reason"] != "reached" and not (
            descend["stop_reason"] == "stalled"
            and error is not None
            and error <= DESCEND_TOLERANCE_M
        ):
            reason = run.why(descend)
            run.back_off(pz + clearance)
            raise _Stop("descend_pick", reason)

        closed = run.call("grasp", grasp, arms=[arm])
        run.check_ended("grasp")
        if closed["stop_reason"] not in GRIPPER_DONE:
            reason = f"the gripper did not finish closing ({run.why(closed)}), contact not measured"
            run.back_off(pz + clearance)
            raise _Stop("grasp", reason)
        run.contact = bool(run.measured(closed).get("contact"))
        if not run.contact:
            run.back_off(pz + clearance)
            raise _Stop("grasp", "no contact: the fingers closed on nothing")

        lifted = run.go("lift", px, py, grasp_z + lift, yaw, "precision")
        run.check_ended("lift")
        if lifted["stop_reason"] not in ("reached", "stalled", "max_steps"):
            raise _Stop("lift", run.why(lifted))
        if run.lost(lifted):
            run.back_off(pz + clearance)
            raise _Stop("lift", "the object slipped out during the lift")

    summary = run.run(sequence, "held")
    summary.update(grasp_depth_m=round(depth, 4), object_height_m=round(height, 4))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--pick", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--yaw", type=float, help="gripper heading at the pick, radians")
    parser.add_argument("--grasp-depth", type=float, dest="grasp_depth_m")
    parser.add_argument("--object-height", type=float, dest="object_height_m")
    parser.add_argument("--clearance", type=float, dest="clearance_m")
    parser.add_argument("--lift", type=float, dest="lift_m")
    parser.add_argument(
        "--json", help="the same arguments as one JSON object; flags given as well win"
    )
    try:
        summary = grasp_and_lift(**arguments_of(parser, argv, ("arm", "pick", "yaw")))
    except (BadArgument, TypeError) as error:
        summary = {"result": "bad_argument", "reason": str(error), "steps_used": 0}
    line = f"held: grasped and lifted, the gripper holds the object ({summary['steps_used']} steps)"
    return report(summary, "held", line)


if __name__ == "__main__":
    sys.exit(main())
