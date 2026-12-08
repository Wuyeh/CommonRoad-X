"""Generate an inside-turn corridor when approaching behind traffic in the same lane."""
import math
import numpy as np
import guess
import tolopt

def approach_zone(sc, problem, path, z, pb, cfg):
    start=problem.initial_state
    xy=np.asarray(start.position)
    forward=np.array([math.cos(start.orientation),math.sin(start.orientation)])
    left=np.array([-forward[1],forward[0]])
    lead=[]
    for obs in sc.dynamic_obstacles:
        s=obs.state_at_time(start.time_step)
        if s is None:continue
        rel=np.asarray(s.position)-xy
        if rel@forward<=0 or abs(rel@left)>2.0 or math.cos(s.orientation-start.orientation)<0.85:continue
        lead.append((float(rel@forward),s))
    if not lead:return []
    arc=guess.arclength(path);anchor,_=guess.project(path,arc,xy)
    svals=np.arange(anchor,arc[-1],.2)
    if len(svals)<12:return []
    route=guess.interp(path,arc,svals)
    ang=np.unwrap(np.arctan2(np.gradient(route[:,1]),np.gradient(route[:,0])))
    turns=np.flatnonzero(abs(ang-ang[0])>math.radians(8))
    if not len(turns):return []
    k=turns[0]
    sign=np.sign(ang[k]-ang[0])
    station=(route[k]-xy)@forward
    centers=tolopt.centers(pb,z)
    progress=(centers-xy)@forward
    window=np.where((progress>=station-cfg['lead_in']) & (progress<=station+cfg['lead_out']))[0]
    if not len(window):return []
    # Keep the entire footprint inside the passing side relative to the observed lead's center line.
    normal=-sign*left
    observed=min(lead,key=lambda pair:pair[0])[1]
    offset=normal@observed.position-cfg['separation']
    return [[max(1,int(window[0])),int(window[-1]),float(normal[0]),float(normal[1]),float(offset)]]
