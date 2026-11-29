---
name: rigid_skills
description: Composable precision pick, place, and pick_and_place Python helpers on PYTHONPATH.
---

`from rigid_skills import pick, place, pick_and_place`
- `pick(arm, xyz, yaw=1.57, depth=0.02)` -> `{ok, bottom_offset}`
- `place(arm, xyz, bottom_offset, yaw=None, *, park=None)` -> `{ok}`
- `pick_and_place(arm, pick_xyz, place_xyz, pick_yaw=1.57, place_yaw=None, *, park=None)`
~8-10 actions/pnp (32/bash); precision.
