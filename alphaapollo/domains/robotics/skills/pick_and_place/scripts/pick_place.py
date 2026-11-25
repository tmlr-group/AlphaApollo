"""Pick one object up and set it down somewhere else, with one arm, fingers pointing down.

    python skills/pick_and_place/scripts/pick_place.py \
        --arm left --pick -0.12 0.05 0.79 --place -0.20 0.10 0.80 --yaw 1.57

Stages: open, approach_pick, descend_pick, grasp, lift, carry, descend_place, release,
retreat. The result of every stage is checked before the next one starts. At the first
result that is not what the sequence assumes, it stops, prints one line with the stage
and the reason, and sends nothing more (after a failed descent, grasp or lift it first
opens the gripper and rises above the pick point). The last line printed is a JSON
summary. Exit status: 0 placed, 1 stopped, 2 bad arguments (nothing moved).

It uses only the robot module, so every call costs control steps and time exactly as
the tool of the same name does. See ../SKILL.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from robot import grasp, move, release

ARMS = ("left", "right")
# Table top in the world frame (the arm bases stand on it). It gives the default object
# height: the pick point's height above the table.
TABLE_Z_M = 0.765
CLEARANCE_M = 0.10  # approach, carry and retreat height above the pick and place points
GRASP_DEPTH_M = 0.02  # grasp site below the measured top surface
MAX_GRASP_DEPTH_M = 0.08
LIFT_M = 0.05  # first lift, after which the grasp is checked
MOVE_CALLS = 3  # move calls per stage while a call stops at max_steps
MIN_HELD_OPENING_M = 0.004  # a closed gripper at or below this gap holds nothing
DESCEND_TOLERANCE_M = 0.015  # a descent that stalls this close to the grasp height is used
DOWN_PITCH = math.pi / 2  # fingers straight down
# A gripper call that ran to its end: "completed" when it used all its steps, "settled"
# when the fingers stopped moving first (toolsets from v1.2.1 end a grasp or release there).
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


def pick_place(
    arm,
    pick,
    place,
    yaw,
    place_yaw=None,
    grasp_depth_m=GRASP_DEPTH_M,
    object_height_m=None,
    clearance_m=CLEARANCE_M,
    lift_m=LIFT_M,
):
    """Run one pick-and-place and return the summary dict (see SKILL.md).

    Raises BadArgument before anything moves; a failed stage is reported in the
    summary, never raised.
    """

    if arm not in ARMS:
        raise BadArgument("arm must be left or right")
    px, py, pz = _point("pick", pick)
    qx, qy, qz = _point("place", place)
    yaw = _number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    place_yaw = _number(
        "place_yaw", yaw if place_yaw is None else place_yaw, -2 * math.pi, 2 * math.pi
    )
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
    # Grasp site height when the held object's bottom rests on the place surface.
    set_z = qz + height - depth
    carry_z = max(grasp_z + lift, set_z) + clearance

    stages: list[dict] = []
    state = {"used": 0, "ended": False, "contact": None, "last": {}}

    def call(stage, tool, calls=1, **arguments):
        """One stage: the last call's result. Nothing is sent once the episode is over."""

        result, steps = {}, 0
        for _ in range(calls):
            if state["ended"]:
                result = {"stop_reason": "episode_ended"}
                break
            try:
                result = dict(tool(**arguments))
            except Exception as error:  # the robot entry failed; stop and report it
                result = {"stop_reason": "error", "error": f"{type(error).__name__}: {error}"}
            if "stop_reason" not in result:
                # A refused call (bad argument) carries only an error text.
                result["stop_reason"] = "refused"
            steps += int(result.get("steps_used") or 0)
            if "arms" in result or "steps_remaining" in result:
                state["last"] = result
            if (
                result["stop_reason"] == "episode_ended"
                or result.get("episode_ended")
                or result.get("steps_remaining") == 0
            ):
                state["ended"] = True
            if result["stop_reason"] != "max_steps":
                break
        state["used"] += steps
        stages.append({"stage": stage, "stop_reason": result["stop_reason"], "steps": steps})
        return result

    def go(stage, x, y, z, heading, profile="approach"):
        pose = [x, y, z, 0.0, DOWN_PITCH, heading]
        return call(
            stage, move, calls=MOVE_CALLS, targets=[{"arm": arm, "pose": pose}], profile=profile
        )

    def measured(result):
        return result.get("arms", {}).get(arm, {})

    def why(result):
        if state["ended"]:
            return "episode_ended"
        return str(result.get("error") or result["stop_reason"])

    def check_ended(stage):
        if state["ended"]:
            raise _Stop(stage, "episode_ended")

    def lost(result):
        """The measured gap says the closed fingers hold nothing."""

        opening = measured(result).get("opening_m")
        return opening is not None and opening <= MIN_HELD_OPENING_M

    def back_off():
        """Open and rise above the pick point (nothing is sent after the episode ended)."""

        opened = call("recover_open", release, arms=[arm])
        pose = measured(opened).get("pose")
        if pose:
            go("recover_rise", pose[0], pose[1], pz + clearance, pose[5])

    def sequence():
        opened = call("open", release, arms=[arm])
        if opened["stop_reason"] not in GRIPPER_DONE:
            raise _Stop("open", why(opened))

        approach = go("approach_pick", px, py, pz + clearance, yaw)
        if approach["stop_reason"] != "reached":
            raise _Stop("approach_pick", why(approach))

        descend = go("descend_pick", px, py, grasp_z, yaw, "precision")
        check_ended("descend_pick")
        error = measured(descend).get("position_error_m")
        if descend["stop_reason"] != "reached" and not (
            descend["stop_reason"] == "stalled"
            and error is not None
            and error <= DESCEND_TOLERANCE_M
        ):
            reason = why(descend)
            back_off()
            raise _Stop("descend_pick", reason)

        closed = call("grasp", grasp, arms=[arm])
        check_ended("grasp")
        if closed["stop_reason"] not in GRIPPER_DONE:
            # The fingers did not finish closing, so their gap says nothing of contact.
            reason = f"the gripper did not finish closing ({why(closed)}), contact not measured"
            back_off()
            raise _Stop("grasp", reason)
        state["contact"] = bool(measured(closed).get("contact"))
        if not state["contact"]:
            back_off()
            raise _Stop("grasp", "no contact: the fingers closed on nothing")

        lifted = go("lift", px, py, grasp_z + lift, yaw, "precision")
        check_ended("lift")
        if lifted["stop_reason"] not in ("reached", "stalled", "max_steps"):
            raise _Stop("lift", why(lifted))  # nothing was opened: the gripper is still closed
        if lost(lifted):
            back_off()
            raise _Stop("lift", "the object slipped out during the lift")

        for x, y, heading in ((px, py, yaw), (qx, qy, place_yaw)):
            carried = go("carry", x, y, carry_z, heading)
            if carried["stop_reason"] != "reached":
                raise _Stop("carry", why(carried))
            if lost(carried):
                raise _Stop("carry", "the object slipped out during the carry")

        down = go("descend_place", qx, qy, set_z + 0.005, place_yaw, "precision")
        if state["ended"] or down["stop_reason"] not in ("reached", "stalled"):
            raise _Stop("descend_place", why(down))
        if lost(down):
            raise _Stop("descend_place", "the object slipped out before the release")

        opened = call("release", release, arms=[arm])
        if opened["stop_reason"] not in GRIPPER_DONE:
            raise _Stop("release", why(opened))

        away = go("retreat", qx, qy, set_z + clearance, place_yaw)
        if away["stop_reason"] != "reached":
            raise _Stop("retreat", why(away))

    summary: dict = {"result": "placed"}
    try:
        sequence()
    except _Stop as stop:
        summary = {"result": stop.stage, "reason": stop.reason}
    summary.update(stages=stages, steps_used=state["used"])
    if state["contact"] is not None:
        summary["contact_at_grasp"] = state["contact"]
    last = state["last"]
    if measured(last):
        summary["arm"] = {
            key: measured(last)[key] for key in ("pose", "opening_m") if key in measured(last)
        }
    for key in ("steps_remaining", "seconds_remaining"):
        if last.get(key) is not None:
            summary[key] = last[key]
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--pick", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--place", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--yaw", type=float, help="gripper heading at the pick, radians")
    parser.add_argument("--place-yaw", type=float, help="heading at the place (default: yaw)")
    parser.add_argument("--grasp-depth", type=float, dest="grasp_depth_m")
    parser.add_argument("--object-height", type=float, dest="object_height_m")
    parser.add_argument("--clearance", type=float, dest="clearance_m")
    parser.add_argument("--lift", type=float, dest="lift_m")
    parser.add_argument(
        "--json", help="the same arguments as one JSON object; flags given as well win"
    )
    options = vars(parser.parse_args(argv))
    try:
        arguments = json.loads(options.pop("json") or "{}")
        if not isinstance(arguments, dict):
            raise BadArgument("--json must be one JSON object")
        arguments.update({key: value for key, value in options.items() if value is not None})
        missing = [key for key in ("arm", "pick", "place", "yaw") if key not in arguments]
        if missing:
            raise BadArgument(f"missing {missing}")
        summary = pick_place(**arguments)
    except (BadArgument, TypeError, json.JSONDecodeError) as error:
        # TypeError: an argument name pick_place does not take.
        summary = {"result": "bad_argument", "reason": str(error), "steps_used": 0}
    if summary["result"] == "placed":
        print(f"placed: released at the place point and rose clear ({summary['steps_used']} steps)")
    elif summary["result"] == "bad_argument":
        print(f"bad_argument: {summary['reason']}. Nothing moved.")
    else:
        print(f"stopped at {summary['result']}: {summary['reason']}")
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return {"placed": 0, "bad_argument": 2}.get(summary["result"], 1)


if __name__ == "__main__":
    sys.exit(main())
