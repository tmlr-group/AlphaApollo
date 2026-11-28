---
name: pick_and_place
description: Top-down pick-and-place of one object with one arm, as one program - open, approach, descend, grasp, lift check, carry, place, release, retreat - that stops at the first unexpected result. Use it once the pick and place points are located.
---

# pick_and_place

One program for the steps of "Pick, carry, place". It replaces about nine single
calls by one `bash` call. It only uses `move`, `grasp` and `release` from the `robot`
module, so it costs the same control steps (about 100 to 120) and time as those calls.

## When to use it

- The object is grasped from above and set down upright on a surface.
- You have measured both points with `locate` in the current scene: `pick` on the top
  surface of the object, `place` on the surface the object should stand on.
- Do not use it for pushing, pressing, folding, stacking by feel, or a grasp that is
  not top-down. Use `move`, `grasp` and `release` yourself, or adapt the script.

## Run it

Set the following variables from points measured in the current observation and
the object's observed orientation; do not copy coordinates from another scene.

```
python skills/pick_and_place/scripts/pick_place.py --arm left \
    --pick "${PICK_X:?}" "${PICK_Y:?}" "${PICK_Z:?}" \
    --place "${PLACE_X:?}" "${PLACE_Y:?}" "${PLACE_Z:?}" --yaw "${YAW:?}"
```

| Argument | Meaning |
|---|---|
| `--arm` | `left` or `right`. Prefer the arm on the same side as the object. |
| `--pick X Y Z` | Measured point on the top surface of the object, metres, world frame. |
| `--place X Y Z` | Measured point on the surface the object should stand on. |
| `--yaw` | Gripper heading in radians. The fingers close along the gripper's local y: choose the yaw that closes them across the object's narrow side. |
| `--place-yaw` | Heading at the place point. Default: `--yaw`. |
| `--grasp-depth` | How far below the pick point to hold the object. Default 0.02, at most 0.08. |
| `--object-height` | Height of the object. If omitted, the script estimates it from its configured table height. Supply a measured height when that assumption does not match the current surface. |
| `--clearance` | Height above the pick and place points for approach, carry and retreat. Default 0.10. Raise it when something taller is on the route. |
| `--lift` | First lift after the grasp. Default 0.05. |

`--json '{"arm": "left", "pick": [x, y, z], "place": [x, y, z], "yaw": 1.57}'` gives the
same arguments as one object (other keys: `place_yaw`, `grasp_depth_m`,
`object_height_m`, `clearance_m`, `lift_m`).

## What it prints

First one line, then one JSON summary line. Exit status 0 placed, 1 stopped, 2 bad
arguments.

- `placed: ...`: every stage ran and the gripper rose clear.
- `stopped at <stage>: <reason>`: the sequence stopped there and sent nothing more.
- `bad_argument: ...`: nothing moved.

Summary fields: `result` (`placed`, or the stage that stopped), `reason`, `stages`
(each stage's `stop_reason` and `steps`), `steps_used`, `contact_at_grasp`, `arm` (the
measured `pose` and `opening_m` after the last call), `steps_remaining`,
`seconds_remaining`.

| Stopped at | What happened, and the state it leaves |
|---|---|
| `open`, `approach_pick` | Nothing was touched. `unreachable`: nothing moved. `stalled`: something is in the way. |
| `descend_pick` | The gripper could not get down to the grasp height. It opened and rose above the pick point. |
| `grasp` | `no contact`: the fingers closed on nothing. It opened and rose. Locate the object again. |
| `lift` | `the object slipped out during the lift`: it opened and rose. Any other reason: the gripper is still closed where it stopped. |
| `carry`, `descend_place` | The gripper is still closed where it stopped. `slipped out`: the object fell on the way; find it in the images. Otherwise the object is still held. |
| `release` | The gripper did not finish opening. |
| `retreat` | The object was released, but the gripper did not rise clear. |
| any, `episode_ended` | The episode is over. |

## What it does not prove

- `placed` means that the sequence ran. It does not mean that the object is where you
  wanted it, upright, or still there. Look at the newest images and locate the object
  again before you count it as done.
- `contact_at_grasp` true means that something was between the fingers. Only the gap
  after the lift, after each carry move and before the release is checked.
- It never looks at an image, and it avoids no obstacle: every move is a straight line.

## After a stop

Do not run the same command again unchanged. Observe, locate the object again, and
change what the reason points to: the pick point, `--yaw`, `--grasp-depth`, the arm,
or `--clearance`. After `unreachable`, try the other arm or a point closer to its base.

## Adapt it

The skill directory is read-only. Copy the script and edit the copy:

```
cp skills/pick_and_place/scripts/pick_place.py scripts/my_pick_place.py
```

To handle several located objects in one program, import the function and stop at the
first one that is not placed. Set each point and yaw below from current observations
before running the example:

```python
# scripts/place_all.py
import sys
sys.path.insert(0, "/workspace/skills/pick_and_place/scripts")
from pick_place import pick_place

jobs = [("left", first_pick_point, first_place_point, first_yaw),
        ("left", second_pick_point, second_place_point, second_yaw)]
for arm, pick, place, yaw in jobs:
    summary = pick_place(arm, pick, place, yaw)
    print(pick, "->", place, summary["result"], summary.get("reason", ""))
    if summary["result"] != "placed":
        break
```
