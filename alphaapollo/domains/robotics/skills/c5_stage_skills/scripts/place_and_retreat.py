"""Set down a held object at a place point, release it and rise clear.

    python skills/c5_stage_skills/scripts/place_and_retreat.py \
        --arm left --place -0.20 0.10 0.80 --yaw 1.57 --object-height 0.04 --grasp-depth 0.02

Stages: carry (up, then across), descend_place, release, retreat. Requires explicit
--object-height (from grasp_and_lift's summary) and clamps set height to >= place z
so thin objects never target below the placement surface.
Exit status: 0 placed, 1 stopped, 2 bad arguments (nothing moved).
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
    GRASP_DEPTH_M,
    GRIPPER_DONE,
    MAX_GRASP_DEPTH_M,
    BadArgument,
    Stages,
    _number,
    _point,
    _Stop,
    arguments_of,
    report,
)
from robot import release  # noqa: E402


def place_and_retreat(
    arm,
    place,
    yaw,
    object_height_m,
    grasp_depth_m=GRASP_DEPTH_M,
    clearance_m=CLEARANCE_M,
):
    """Place the held object and return the summary dict.

    Computes ``set_z = place_z + max(0.0, object_height_m - grasp_depth_m)`` so the
    held object's bottom meets the surface without driving thin objects below ``place_z``.
    """

    if arm not in ARMS:
        raise BadArgument("arm must be left or right")
    qx, qy, qz = _point("place", place)
    yaw = _number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    if object_height_m is None:
        raise BadArgument("object_height_m is required (take it from grasp_and_lift summary)")
    height = _number("object_height_m", object_height_m, 0.005, 0.5)
    depth = _number("grasp_depth_m", grasp_depth_m, 0.0, MAX_GRASP_DEPTH_M)
    clearance = _number("clearance_m", clearance_m, 0.02, 0.30)
    set_z = qz + max(0.0, height - depth)
    run = Stages(arm)

    def sequence():
        start = run.measured(run.look("observe"))
        pose = start.get("pose")
        if not pose:
            raise _Stop("observe", f"observe gave no pose for the {arm} arm")
        if run.lost(run.last):
            raise _Stop("carry", "the gripper holds nothing: its fingers are closed")
        carry_z = max(pose[2], set_z) + clearance
        for x, y, heading in ((pose[0], pose[1], pose[5]), (qx, qy, yaw)):
            carried = run.go("carry", x, y, carry_z, heading)
            if carried["stop_reason"] != "reached":
                raise _Stop("carry", run.why(carried))
            if run.lost(carried):
                raise _Stop("carry", "the object slipped out during the carry")

        down = run.go("descend_place", qx, qy, set_z + 0.005, yaw, "precision")
        if run.ended or down["stop_reason"] not in ("reached", "stalled"):
            raise _Stop("descend_place", run.why(down))
        if run.lost(down):
            raise _Stop("descend_place", "the object slipped out before the release")

        opened = run.call("release", release, arms=[arm])
        if opened["stop_reason"] not in GRIPPER_DONE:
            raise _Stop("release", run.why(opened))

        away = run.go("retreat", qx, qy, set_z + clearance, yaw)
        if away["stop_reason"] != "reached":
            raise _Stop("retreat", run.why(away))

    return run.run(sequence, "placed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--place", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--yaw", type=float, help="gripper heading at the place, radians")
    parser.add_argument("--object-height", type=float, dest="object_height_m")
    parser.add_argument("--grasp-depth", type=float, dest="grasp_depth_m")
    parser.add_argument("--clearance", type=float, dest="clearance_m")
    parser.add_argument(
        "--json", help="the same arguments as one JSON object; flags given as well win"
    )
    try:
        summary = place_and_retreat(
            **arguments_of(parser, argv, ("arm", "place", "yaw", "object_height_m"))
        )
    except (BadArgument, TypeError) as error:
        summary = {"result": "bad_argument", "reason": str(error), "steps_used": 0}
    line = f"placed: released at the place point and rose clear ({summary['steps_used']} steps)"
    return report(summary, "placed", line)


if __name__ == "__main__":
    sys.exit(main())
