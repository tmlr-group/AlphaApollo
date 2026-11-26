---
name: precision_place
description: Centered surface/stack placement with exact height, vertical depart, and fused park.
---

Rigid place (!cloth/drop); 2-4 base pts:
```python
from sys import exit
from place_geom import place_poses
from robot import move,release
p=place_poses(pts,obj_h,depth,yaw,xy_off,cur,park); go=lambda q:move(targets=[{"arm":arm,"pose":q}])
for k in [x for x in ("carry_up","above","set") if x in p]:
  r=go(p[k]); s=r["stop_reason"]
  if s!="reached" and not (k=="set" and s=="stalled"): print("stop",k,s); exit(1)
  if r["arms"][arm]["opening_m"]<=.004: print("dropped",k); exit(1)
if release(arms=[arm])["stop_reason"] not in ("completed","settled"): exit(1)
for k in [x for x in ("depart","park") if x in p]:
  if go(p[k])["stop_reason"]!="reached": print("stop",k); exit(1)
```
Fix: stall->+clearance; drift->2+pts+xy_off; drop->relocate.
