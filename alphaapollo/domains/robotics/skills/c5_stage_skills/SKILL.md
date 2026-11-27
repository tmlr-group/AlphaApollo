---
name: c5_stage_skills
description: Stage-split top-down pick-and-place CLI scripts (grasp_and_lift, place_and_retreat with object-height/grasp-depth, return_home) as the S2 control arm.
---

Stage programs under `skills/c5_stage_skills/scripts/` stop at the first unexpected result and print one status line plus one JSON summary line (exit 0 done, 1 stopped, 2 bad arguments).

- `grasp_and_lift`: pick half alone; ends holding the object at lift height so you can look before carrying.
  ```
  python skills/c5_stage_skills/scripts/grasp_and_lift.py --arm left --pick X Y Z --yaw RAD
  ```
  Optional: `--grasp-depth`, `--object-height`, `--clearance`, `--lift`. Summary prints `object_height_m` (`H`) and `grasp_depth_m` (`D`).
- `place_and_retreat`: place half for an object already held. Always pass `--object-height H --grasp-depth D` from `grasp_and_lift`'s summary.
  ```
  python skills/c5_stage_skills/scripts/place_and_retreat.py --arm left --place X Y Z --yaw RAD --object-height H --grasp-depth D
  ```
  Optional: `--clearance`.
- `return_home`:
  ```
  python skills/c5_stage_skills/scripts/return_home.py --arms left right [--open]
  ```
