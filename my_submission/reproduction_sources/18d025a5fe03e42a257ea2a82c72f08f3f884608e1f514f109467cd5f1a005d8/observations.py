import math,json
import numpy as np
from shapely.geometry import Polygon
def box(pos,theta,l,w):
    n=np.array([-math.sin(theta),math.cos(theta)]);e=np.array([n[1],-n[0]])
    return Polygon([pos+a*e*l/2+b*n*w/2 for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))])

def sample_observations(sc,t,states,initial,par,previous):
    for k in range(previous+1,t+1):
        ego=states[k] if states is not None and k<len(states) else initial if k==t else None
        if ego is None:continue
        xy=np.asarray(ego.position);e=box(xy,ego.orientation,par.l,par.w);actors=[]
        for ob in sc.dynamic_obstacles:
            act=ob.state_at_time(k)
            if act is None:continue
            p=np.asarray(act.position);d=float(np.linalg.norm(p-xy));sh=ob.obstacle_shape
            if d>32 or not hasattr(sh,'length'):continue
            b=box(p,act.orientation,sh.length,sh.width);actors.append([int(ob.obstacle_id),float(b.distance(e)),float(b.intersection(e).area),*map(float,p),float(act.velocity),float(act.orientation)])
        actors.sort(key=lambda a:a[1]);print('A_OBS '+json.dumps([k,*map(float,xy),float(ego.velocity),float(ego.orientation),actors]),flush=True)

