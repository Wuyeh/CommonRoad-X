"""Construct an ingress through an observed goal boundary using heading-constrained cubics."""
import math
import numpy as np
import shapely
from shapely.ops import nearest_points
from goal_cells import polygons, halfspaces


def axis(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def build(scenario, problem, region, goal, car, cfg):
    initial = problem.initial_state
    center = np.asarray(initial.position, dtype=float)
    tangent = axis(float(initial.orientation))
    p0 = shapely.Point(center)
    pieces = polygons(goal, center)
    start = center - car.b * tangent
    roads = region.buffer(-0.49 * car.w)
    shape_centers = []
    for cell in pieces[:12]:
        inner = cell.buffer(-0.065)
        if inner.is_empty:
            continue
        coords = np.array(inner.exterior.coords)
        # Sample the boundary at both sides and midway along each straight edge.
        points = [np.array(nearest_points(p0, inner)[1].coords[0])]
        for f in (0.18, 0.5, 0.82):
            points.extend(coords[:-1]*(1-f)+coords[1:]*f)
        for point in points:
            shape_centers.append((float(np.linalg.norm(point-center)), point, cell))
    shape_centers.sort(key=lambda t:t[0]); end_samples=[]
    point=shapely.Point(center)
    # Guarantee a nominee from each convex arm of a lanelet first. A compact
    # cluster on its nearest edge must not consume the entire sampling budget.
    for cell in pieces[:12]:
        members=[a for a in shape_centers if a[2] is cell]
        if members:end_samples.append(min(members,key=lambda q:q[0]))
    for distance,p,cell in shape_centers:
        if all(np.linalg.norm(p-v[1])>0.38 for v in end_samples):end_samples.append((distance,p,cell))
        if len(end_samples)>=int(cfg.get('sample_limit',35)):break
    if not end_samples:
        raise ValueError('Empty observed goal')
    condition = getattr(problem.goal.state_list[0], 'orientation', None)
    interp = np.linspace(0, 1, 41)[:, None]
    basis = np.hstack([(1-interp)**3, 3*(1-interp)**2*interp, 3*(1-interp)*interp**2, interp**3])
    candidates = []
    for distance,p,cell in end_samples:
        if condition is None:
            ids=scenario.lanelet_network.find_lanelet_by_position([p])[0]
            headings=[]
            for k in sorted(ids):
                lane=scenario.lanelet_network.find_lanelet_by_id(k);v=lane.center_vertices
                j=int(np.argmin(np.sum((0.5*(v[:-1]+v[1:])-p)**2,axis=1)));d=v[j+1]-v[j];headings.append(math.atan2(d[1],d[0]))
            if not headings:headings=[math.atan2(*(p-center)[::-1])]
        else:
            lo,hi=float(condition.start),float(condition.end)
            if hi<lo:hi+=2*math.pi
            headings=[lo+alpha*(hi-lo) for alpha in (0.075,0.5,0.925)]
        for yaw in headings:
            final_axis=axis(yaw);end=p-car.b*final_axis
            # Distinct initial/final curvatures also admit a turning maneuver across the intersection.
            for left,right in ((.23,.23),(.5,.2),(.2,.55),(.41,.44),(.7,.5)):
                ctrl=np.vstack([start,start+left*distance*tangent,end-right*distance*final_axis,end]);path=basis@ctrl
                delta=np.diff(path,axis=0);ds=np.linalg.norm(delta,axis=1)
                if ds.min()<1.e-5:continue
                heading=np.unwrap(np.arctan2(delta[:,1],delta[:,0]));kappa=np.diff(heading)/np.maximum(.5*(ds[:-1]+ds[1:]),1.e-5)
                curve=np.abs(kappa);centerline=path[1:]+car.b*delta/ds[:,None]
                # Reject by geometric footprint before spending any trajectory-optimization iterations.
                sample=centerline[::3];inside=shapely.covers(roads,shapely.points(sample));outside=sum(~inside)
                penalty=12*outside + 150*max(curve.max()-.28,0) + 1.5*np.sum(curve**2*(ds[1:]+ds[:-1]))
                score=float(sum(ds)+penalty)
                candidates.append((score,ctrl,cell))
    if not candidates:raise ValueError('No valid terminal curves')
    candidates.sort(key=lambda t:t[0]); alternatives=[]
    for q in candidates:
        ctrl=q[1];t=ctrl[-1]-ctrl[-2];t=t/np.linalg.norm(t);target=ctrl[-1]+car.b*t
        if all(np.linalg.norm(other-target)>.85 or abs(t@old_dir)<.91 for _,other,old_dir in alternatives):alternatives.append((q,target,t))
        if len(alternatives)>=4:break
    rank=min(int(cfg.get('entry_rank',1)),len(alternatives)-1);score,ctrl,cell=alternatives[rank][0]
    h=halfspaces(cell);limits=[(row[:2],float(row[2]-cfg['goal_margin'])) for row in h]
    print('GEOMETRIC_ENTRY',dict(rank=rank,geometric_length_and_penalty=score,terminal_cell_area=cell.area,portal_count=len(end_samples)),flush=True)
    return ctrl,[limits]


def initial_guess(ctrl, initial, car, N, dt):
    t=np.linspace(0,1,190)[:,None];a,b,c,d=ctrl
    path=(1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t**2*c+t**3*d
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    # Match the observed starting speed and the curve length with a smooth acceleration profile.
    clock=np.arange(N+1)*dt;total=clock[-1];v0=float(initial.velocity)
    weight=clock/total*(2-clock/total);v=v0+(arc[-1]-v0*total)*weight/np.trapezoid(weight,dx=dt)
    v=np.maximum(.12,v);distance=np.r_[0,np.cumsum(.5*(v[:-1]+v[1:])*dt)]*arc[-1]/np.trapezoid(v,dx=dt)
    sample=np.interp(distance,arc,t[:,0])[:,None];x=(1-sample)**3*a+3*(1-sample)**2*sample*b+3*(1-sample)*sample**2*c+sample**3*d
    v1=3*(1-sample)**2*(b-a)+6*(1-sample)*sample*(c-b)+3*sample**2*(d-c)
    v2=6*(1-sample)*(c-2*b+a)+6*sample*(d-2*c+b)
    yaw=np.unwrap(np.arctan2(v1[:,1],v1[:,0]));curvature=(v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0])/np.maximum(np.linalg.norm(v1,axis=1),1.e-9)**3
    steering=np.clip(np.arctan(car.lwb*curvature),-.9*car.dmax,.9*car.dmax);steering[0]=float(getattr(initial,'steering_angle',0.) or 0.)
    for i in range(N):steering[i+1]=np.clip(steering[i+1],steering[i]-.95*car.wmax*dt,steering[i]+.95*car.wmax*dt)
    return np.r_[np.column_stack([x,yaw,v,steering]).ravel(),np.diff(steering)/dt]
