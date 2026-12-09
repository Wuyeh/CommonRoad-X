"""A curvature-aware path and speed seed constructed solely from the current route geometry."""
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
import guess

def seed(sc, pp, car, n, dt, route, side):
    initial = pp.initial_state
    start = np.asarray(initial.position)
    arclen = guess.arclength(route)
    start_s, initial_offset = guess.project(route, arclen, start)
    grid = np.arange(start_s,arclen[-1],0.2)
    ref = guess.interp(route,arclen,grid)
    goal = guess.goal_polygon(pp.goal)
    hits = np.flatnonzero(contains_xy(goal,ref[:,0],ref[:,1]))
    if not len(hits):
        raise ValueError('No intersection between public route and goal polygon')
    stop = min(hits[0]+4,hits[-1])
    end_s = grid[stop]
    grid = np.linspace(start_s,end_s,max(6,round((end_s-start_s)/2)+1))
    u = (grid-start_s)/(end_s-start_s)
    lane = guess.interp(route,arclen,grid)
    tangent = np.gradient(lane,axis=0)
    tangent /= np.maximum(1e-8,np.linalg.norm(tangent,axis=1,keepdims=True))
    normals = np.column_stack((-tangent[:,1],tangent[:,0]))
    lateral = initial_offset*np.exp(-(grid-start_s)/4.0) + side*np.sin(np.pi*u)**2
    pts = lane + lateral[:,None]*normals
    pts[0] = start
    # Prefer straighter connections only when the entire chord fits inside the drivable region.
    from shapely import union_all
    area=union_all([l.polygon.shapely_object.buffer(0) for l in sc.lanelet_network.lanelets]).buffer(-(car.w/2+.1))
    for j in range(3):
        q=pts.copy()
        for k in range(1,len(q)-1):
            proposal=.5*pts[k]+.25*(pts[k-1]+pts[k+1])
            if area.covers(LineString([pts[k-1],proposal,pts[k+1]])):
                q[k]=proposal
        pts=q
    spline=CubicSpline(grid,pts,bc_type=((1,np.array([np.cos(initial.orientation),np.sin(initial.orientation)])),(1,tangent[-1])))
    sg=np.linspace(grid[0],grid[-1],max(n*4,160))
    samples=spline(sg)
    lengths=guess.arclength(samples)
    dist=lengths[-1]
    deriv=spline(sg,1)
    heading=np.unwrap(np.arctan2(deriv[:,1],deriv[:,0]))
    curvature=np.gradient(heading,lengths)
    bound=np.minimum(45,np.sqrt(4.0/np.maximum(np.abs(curvature),.002)))
    initial_v=float(initial.velocity)
    def speeds(scale):
        cap=np.maximum(.3,scale*bound.copy());cap[0]=initial_v
        # Apply comfortable braking/acceleration envelopes along arclength.
        for j in range(len(cap)-2,0,-1):cap[j]=min(cap[j],np.sqrt(cap[j+1]**2+12*(lengths[j+1]-lengths[j])))
        for j in range(1,len(cap)):cap[j]=min(cap[j],np.sqrt(cap[j-1]**2+12*(lengths[j]-lengths[j-1])))
        return cap
    def times(v):return np.r_[0,np.cumsum(2*np.diff(lengths)/np.maximum(.05,v[1:]+v[:-1]))]
    def elapsed(scale):return times(speeds(scale))[-1]-n*dt
    scale=brentq(elapsed,.005,50) if elapsed(.005)*elapsed(50)<0 else 50
    v=speeds(scale); clock=times(v); target=np.linspace(0,clock[-1],n+1)
    idx=np.interp(target,clock,sg); pos=spline(idx); a=spline(idx,1)
    th=np.unwrap(np.arctan2(a[:,1],a[:,0]));th+=initial.orientation-th[0]
    speed=np.interp(idx,sg,v)*clock[-1]/(n*dt);speed[0]=initial_v
    rear=pos-car.b*np.column_stack((np.cos(th),np.sin(th)))
    delta=np.arctan(car.lwb*np.interp(idx,sg,gaussian_filter1d(curvature,1)))
    delta=np.clip(delta,-car.dmax,car.dmax);delta[0]=getattr(initial,'steering_angle',0.) or 0.
    for j in range(1,n+1):delta[j]=np.clip(delta[j],delta[j-1]-dt*car.wmax,delta[j-1]+dt*car.wmax)
    return np.r_[np.column_stack((rear,th,speed,delta)).ravel(),np.diff(delta)/dt],dict(distance=dist)
