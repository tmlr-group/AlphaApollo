"""Return one or both arms to their home poses through a raised waypoint.

    python skills/c5_stage_skills/scripts/return_home.py --arms left right --open

Exit status: 0 home, 1 stopped, 2 bad arguments (nothing moved).
"""

from __future__ import annotations

import argparse
import math
import os
import sys

for _directory in (
    os.path.dirname(os.path.abspath(__file__)),
    "/workspace/skills/c5_stage_skills/scripts",
):
    if os.path.isdir(_directory) and _directory not in sys.path:
        sys.path.insert(0, os.path.normpath(_directory))

from grasp_and_lift import (  # noqa: E402
    ARMS,
    CLEARANCE_M,
    GRIPPER_DONE,
    BadArgument,
    Stages,
    _number,
    _Stop,
    arguments_of,
    report,
)
from robot import release  # noqa: E402

HOME_POSITION_M = 0.01
HOME_ANGLE_RAD = 0.05


def _at(pose, home):
    turns = [math.remainder(a - b, 2 * math.pi) for a, b in zip(pose[3:], home[3:], strict=True)]
    return math.dist(pose[:3], home[:3]) <= HOME_POSITION_M and all(
        abs(turn) <= HOME_ANGLE_RAD for turn in turns
    )


def return_home(arms, open_grippers=False, clearance_m=CLEARANCE_M):
    """Bring each arm of ``arms`` home and return the summary dict."""

    if (
        isinstance(arms, str)
        or not isinstance(arms, (list, tuple))
        or not arms
        or any(arm not in ARMS for arm in arms)
        or len(set(arms)) != len(arms)
    ):
        raise BadArgument("arms must be left, right or both, each once")
    if type(open_grippers) is not bool:
        raise BadArgument("open_grippers must be true or false")
    clearance = _number("clearance_m", clearance_m, 0.02, 0.30)
    arms = list(arms)
    run = Stages(arms[0])

    def sequence():
        start = run.look("observe")
        homes = {}
        for arm in arms:
            block = run.measured(start, arm)
            if not block.get("pose") or not block.get("home_pose"):
                raise _Stop("observe", f"observe gave no pose or home_pose for the {arm} arm")
            homes[arm] = [float(v) for v in block["home_pose"]]

        if open_grippers:
            opened = run.call("open", release, arms=arms)
            if opened["stop_reason"] not in GRIPPER_DONE:
                raise _Stop("open", run.why(opened))

        for arm in arms:
            home = homes[arm]
            pose = run.measured(run.last, arm).get("pose") or run.measured(start, arm)["pose"]
            if _at(pose, home):
                continue
            waypoint = [*pose[:2], max(pose[2] + clearance, home[2]), *pose[3:]]
            for stage, target in ((f"rise_{arm}", waypoint), (f"home_{arm}", home)):
                moved = run.move_to(stage, target, arm=arm)
                if moved["stop_reason"] != "reached":
                    raise _Stop(stage, run.why(moved))

    return run.run(sequence, "home", arms=arms)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument(
        "--open",
        action="store_const",
        const=True,
        dest="open_grippers",
        help="open the given grippers first",
    )
    parser.add_argument("--clearance", type=float, dest="clearance_m")
    parser.add_argument(
        "--json", help="the same arguments as one JSON object; flags given as well win"
    )
    try:
        summary = return_home(**arguments_of(parser, argv, ("arms",)))
    except (BadArgument, TypeError) as error:
        summary = {"result": "bad_argument", "reason": str(error), "steps_used": 0}
    line = f"home: every given arm is at its home pose ({summary['steps_used']} steps)"
    return report(summary, "home", line)


if __name__ == "__main__":
    sys.exit(main())
