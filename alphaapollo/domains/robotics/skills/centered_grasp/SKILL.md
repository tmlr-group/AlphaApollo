---
name: centered_grasp
description: Centered narrow-side rigid grasp with precision descend/lift and slip check.
---

Pick (!cloth); 2 long ends/3-4 corners:
```python
from sys import exit
from grasp_geom import DONE,grasp_frame
from robot import grasp,move,release
g,a,m=grasp_frame(pts),[arm],lambda r:r["arms"][arm]
A,P,R,S,O="approach","precision","reached","stop_reason","opening_m"
go=lambda q,p=A:move(targets=[{"arm":arm,"pose":q}],profile=p)
if release(arms=a)[S] not in DONE:exit()
for k,p in ((A,A),("grasp",P)):
  r=go(g[k],p);s=r[S]
  if s!=R and not(k=="grasp" and s=="stalled" and m(r)["position_error_m"]<=.015):go(g[A]);exit(print("stop",k,s))
c=grasp(arms=a);l=go(g["lift"],P) if m(c)["contact"] else None
o=l and m(l)[O]
if not o or l[S]!=R or o<=.004 or m(c)[O]-o>=.003:release(arms=a);go(g[A]);exit(print("grasp_fail"))
print("held",g["obj_h"],g["depth"],g["yaw"])
```
Fix: stall:+z_margin; fail:3-4pts/yaw+=1.57; unreach:arm
