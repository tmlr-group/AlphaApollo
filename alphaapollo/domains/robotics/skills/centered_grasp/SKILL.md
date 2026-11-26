---
name: centered_grasp
description: Centered narrow-side grasp with height-adaptive depth and post-lift slip check for rigid top-down picks.
---

Rigid pick (not cloth/push). Locate 2-4 top pts:
```python
import sys; sys.path[:0] = ["skills/centered_grasp/scripts"]
from grasp_geom import DONE, grasp_frame, is_held, mv, ok
from robot import grasp, move, release
g, go = grasp_frame(pts), lambda q: move(targets=mv(arm, q))
if release(arms=[arm])["stop_reason"] not in DONE: sys.exit(1)
for k, t in (("approach", 0), ("grasp", .015)):
    if not ok(r := go(g[k]), arm, t): go(g["approach"]); print("stop", k, r["stop_reason"]); sys.exit(1)
r = grasp(arms=[arm])
if not r["arms"][arm]["contact"] or not ok(r := go(g["lift"]), arm) or not is_held(r, arm):
    release(arms=[arm]); go(g["approach"]); print("grasp_fail"); sys.exit(1)
print("held", g["obj_h"], g["depth"])
```
Fix: stall->+z_margin; fail->2+ pts/yaw+=1.57; unreach->arm.
