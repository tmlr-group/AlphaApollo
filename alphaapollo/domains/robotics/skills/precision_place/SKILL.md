---
name: precision_place
description: Centered surface/stack placement with precision set-down, vertical depart, and optional park.
---

Place (!cloth); 2-4 support corners:
```python
from sys import exit
from place_geom import DONE,place_poses
from robot import move,observe,release
m=lambda r:r["arms"][arm]
p=place_poses(pts,obj_h,depth,yaw,cur=m(observe())["pose"])
A,P,R,S="approach","precision","reached","stop_reason"
go=lambda q,v=A:move(targets=[{"arm":arm,"pose":q}],profile=v)
for k,v in (("carry_up",A),("above",A),("set",P)):
  r=go(p[k],v);s=r[S]
  if s!=R and not(k=="set" and s=="stalled"):exit(print("stop",k,s))
  if m(r)["opening_m"]<=.004:exit(print("dropped",k))
if release(arms=[arm])[S] not in DONE:exit()
for k in ("depart","park"):
  if k in p and go(p[k])[S]!=R:exit(print("stop",k))
```
Fix: stall:+clearance; drift:3-4pts+xy_off; park=pose
