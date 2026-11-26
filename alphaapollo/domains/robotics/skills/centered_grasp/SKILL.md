---
name: centered_grasp
description: Centered narrow-side grasp with height-adaptive depth and post-lift slip check for rigid top-down picks.
---

Rigid pick (!cloth/push); 2-4 top pts:
```python
from sys import exit
from grasp_geom import grasp_frame
from robot import grasp,move,release
g,a=grasp_frame(pts),[arm]; up=g["approach"]; go=lambda q:move(targets=[{"arm":arm,"pose":q}])
if release(arms=a)["stop_reason"] not in ("completed","settled"): exit(1)
for k in ("approach","grasp"):
  r=go(g[k]); s=r["stop_reason"]
  if s!="reached" and not (k=="grasp" and s=="stalled" and r["arms"][arm]["position_error_m"]<=.015):
    go(up); print("stop",k,s); exit(1)
l=go(g["lift"]) if grasp(arms=a)["arms"][arm]["contact"] else None
if not l or l["stop_reason"]!="reached" or l["arms"][arm]["opening_m"]<=.004:
  release(arms=a); go(up); print("grasp_fail"); exit(1)
print("held",g["obj_h"],g["depth"])
```
Fix: stall->+z_margin; fail->2+pts/yaw+=1.57; unreach->arm.
