---
name: centered_grasp
description: Centered narrow-side top-down rigid grasp with precision descend/lift and slip check.
---

Trigger: every rigid top-down pick (not cloth/push). Locate 2 long-axis ends or 3-4 top corners, then run:
```python
from grasp_geom import grasp_frame
from robot import grasp, move, observe, release
g = grasp_frame(pts)
if observe()["arms"][arm]["opening_m"] < 0.08 and release(arms=[arm])["stop_reason"] not in ("completed", "settled"): raise SystemExit(0)
for stage, prof in (("approach", "approach"), ("grasp", "precision")):
    r = move(targets=[{"arm": arm, "pose": g[stage]}], profile=prof)
    err = r["arms"][arm].get("position_error_m")
    if r["stop_reason"] != "reached" and not (stage == "grasp" and r["stop_reason"] == "stalled" and err is not None and err <= 0.015):
        if stage == "grasp": move(targets=[{"arm": arm, "pose": g["approach"]}])
        print("stop", stage, r["stop_reason"]); raise SystemExit(0)
c = grasp(arms=[arm])
l = move(targets=[{"arm": arm, "pose": g["lift"]}], profile="precision") if c["stop_reason"] in ("completed", "settled") and c["arms"][arm]["contact"] else None
if not l or l["stop_reason"] != "reached" or l["arms"][arm]["opening_m"] <= 0.004 or (c["arms"][arm]["opening_m"] - l["arms"][arm]["opening_m"]) >= 0.003:
    release(arms=[arm]); move(targets=[{"arm": arm, "pose": g["approach"]}]); print("grasp_fail"); raise SystemExit(0)
print("held", g["obj_h"], g["depth"], g["yaw"])
```
Fix: stall -> `grasp_frame(pts, z_margin=0.008)`; grasp_fail -> 3-4 corners or `yaw=g["yaw"]+1.57`; unreachable -> switch arm first (or `yaw=1.57`). Batch carry+place+release+retreat in bash (avoid single move turns).
