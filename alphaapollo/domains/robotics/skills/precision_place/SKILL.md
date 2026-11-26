---
name: precision_place
description: Centered surface/stack placement with exact height, vertical depart, and fused park.
---

Rigid place (not cloth/drop). Locate 2-4 base pts:
```python
import sys; sys.path[:0] = ["skills/precision_place/scripts"]
from place_geom import DONE, is_held, mv, ok, place_poses
from robot import move, release
p, go = place_poses(pts, obj_h, depth, yaw, xy_off, cur, park), lambda q: move(targets=mv(arm, q))
for k in ("carry_up", "above", "set"):
    if k in p:
        if not ok(r := go(p[k]), k == "set"): print("stop", k, r["stop_reason"]); sys.exit(1)
        if not is_held(r, arm): print("dropped", k); sys.exit(1)
if release(arms=[arm])["stop_reason"] not in DONE: sys.exit(1)
for k in ("depart", "park"):
    if k in p and go(p[k])["stop_reason"] != "reached": print("stop", k); sys.exit(1)
```
Fix: stall->+clearance; drift->2+ pts+xy_off; drop->relocate.
