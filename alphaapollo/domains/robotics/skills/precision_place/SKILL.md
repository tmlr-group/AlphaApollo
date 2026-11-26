---
name: precision_place
description: Centered surface/stack placement with precision set-down, vertical depart, and optional park.
---

Trigger: rigid surface/stack placement (not cloth). Locate 2-4 support top corners, then run:
```python
from place_geom import place_poses
from robot import move, observe, release
cur = observe()["arms"][arm]["pose"]
p = place_poses(pts, obj_h, depth, yaw, cur=cur)
for stage, prof in (("carry_up", "approach"), ("above", "approach"), ("set", "precision")):
    r = move(targets=[{"arm": arm, "pose": p[stage]}], profile=prof)
    s = r["stop_reason"]
    if s != "reached" and not (stage == "set" and s == "stalled"):
        print("stop", stage, s); raise SystemExit(0)
    if r["arms"][arm]["opening_m"] <= 0.004:
        print("dropped", stage); raise SystemExit(0)
if release(arms=[arm])["stop_reason"] not in ("completed", "settled"): raise SystemExit(0)
for stage in ("depart", "park"):
    if stage in p and move(targets=[{"arm": arm, "pose": p[stage]}])["stop_reason"] != "reached":
        print("stop", stage); raise SystemExit(0)
```
Fix: stall -> `clearance=0.10`; drift -> 3-4 support corners + `xy_off`; park -> `park=pose`.
