"""Constrained control-space refinement of the online rerolled incumbent."""
from copy import copy
import json
import math
import numpy as np
from scipy.integrate import simpson
from scipy.linalg import null_space
from commonroad.scenario.trajectory import Trajectory
from planner.common.vendor.route_matcher import LaneletRouteMatcher


def direction_set(u,dt):
    n=len(u)
    t=(np.arange(n)+0.5)/n
    shape=u.copy()
    shape[1:-1]=(u[:-2]+2*u[1:-1]+u[2:])/4
    wu=simpson(np.eye(n),dx=dt,axis=1)
    ws=simpson(np.eye(n+1),dx=dt,axis=1)
    afree=-dt*np.cumsum(ws[:0:-1])[::-1]/(100*wu)
    for channel in (0,1):
        for name,signal in (("cost-scale",-u[:,channel]*0.001),
                            ("smooth",(shape[:,channel]-u[:,channel])*0.05)):
            q=np.zeros_like(u);q[:,channel]=signal
            yield name,q
    q=np.zeros_like(u);q[:,1]=(afree-u[:,1])*0.012
    yield "free-acceleration",q
    for frac in (0.,0.22,0.52,0.79):
        k=min(n-2,int(n*frac))
        for dim,value in enumerate((0.00007,0.0013)):
            q=np.zeros_like(u);q[k,dim]=value;q[k+1,dim]=-value
            yield "balanced",q
    for dim,value in enumerate((0.00004,0.0017)):
        q=np.zeros_like(u);q[-1,dim]=value
        yield "terminal",q
        q=np.zeros_like(u);q[:,dim]=value*np.sin(2*np.pi*t)
        yield "wave",q

    for last in range(1,7):
        for dim,h in ((0,6e-6),(1,3e-4)):
            for mode in ('single','paired'):
                q=np.zeros_like(u);q[-last,dim]=h
                if mode=='paired':q[-last-1,dim]=-h
                yield 'tail-'+str(last)+'-'+mode,q
    for degree in (1,2,3):
        q=np.zeros_like(u)
        q[:,1]=0.0007*np.cos(degree*np.pi*t)
        yield 'smooth-speed',q
        q=np.zeros_like(u)
        q[:,0]=0.000025*np.sin(degree*np.pi*t)
        yield 'smooth-turn',q


def basis_for(u):
    n=len(u)
    if n<=42:
        return np.eye(2*n).reshape(n,2,2*n)
    t=(np.arange(n)+0.5)/n
    frequency=np.stack([np.cos(j*np.pi*t) for j in range(10)],axis=1)
    lobes=np.stack([np.maximum(0,1-abs(t-c)/0.11) for c in np.linspace(.05,.95,9)],axis=1)
    common=np.column_stack((frequency,lobes))
    columns=[]
    for channel in (0,1):
        base=np.diff(np.r_[u[0,channel],u[:,channel]])
        shaped=np.column_stack((common,u[:,channel],base))
        for i in range(shaped.shape[1]):
            scale=np.linalg.norm(shaped[:,i])
            if scale<1e-14:continue
            q=np.zeros_like(u);q[:,channel]=shaped[:,i]/scale
            columns.append(q)
    return np.stack(columns,axis=-1)


def linear_model(planner,sc,drive):
    states,arrays,u=drive
    n=len(u);h=sc.dt
    basis=basis_for(u);directions=basis.shape[-1]
    aa,ww=basis[:,1,:],basis[:,0,:]
    jv=np.vstack((np.zeros(directions),h*np.cumsum(aa,axis=0)))
    jd=np.vstack((np.zeros(directions),h*np.cumsum(ww,axis=0)))
    trace=LaneletRouteMatcher(sc,planner.vt)
    def orient(shift=None):
        items=states if shift is None else [copy(x) for x in states]
        if shift is not None:
            for s in items:s.position=np.asarray(s.position)+shift
        tr,_,_=trace.compute_curvilinear_coordinates(Trajectory(0,items),required_properties=planner.scorer.required_properties)
        return np.array([s.delta_orientation for s in tr.state_list])
    offsets=orient()
    delta=0.00015
    gradient=np.column_stack([(orient(delta*a)-orient(-delta*a))/(2*delta) for a in np.eye(2)])
    # If a perturbation crosses a matched lane boundary the two-sided derivative
    # is discontinuous. Use the fixed-reference direction for this derivative;
    # every resulting candidate is rematched by the actual objective.
    gradient[np.linalg.norm(gradient,axis=1)>4]=0
    jy=np.zeros(directions);jr=np.zeros((2,directions))
    jcost=[np.zeros(directions)]
    nodes=np.array([.5-.5/math.sqrt(3),.5+.5/math.sqrt(3)])
    wb=planner.par.a+planner.par.b
    for k,s in enumerate(states[:-1]):
        def yaw_at(local):
            tau=nodes*local
            v=s.velocity+tau*u[k,1];d=s.steering_angle+tau*u[k,0]
            tan=np.tan(d);factor=local/(2*wb)
            bend=factor*np.sum(v*tan)
            derivative=factor*np.sum(tan[:,None]*(jv[k]+tau[:,None]*aa[k])+
                (v*(1+tan*tan))[:,None]*(jd[k]+tau[:,None]*ww[k]),axis=0)
            return bend,derivative
        for tau in nodes*h:
            bend,dtheta=yaw_at(tau);theta=s.orientation+bend
            dr=np.array([math.cos(theta),math.sin(theta)])
            side=np.array([-dr[1],dr[0]])
            jr+=(h/2)*(np.outer(dr,jv[k]+tau*aa[k])+
                (s.velocity+tau*u[k,1])*np.outer(side,jy+dtheta))
        _,step_yaw=yaw_at(h)
        jy=jy+step_yaw
        th=states[k+1].orientation
        jc=jr+planner.par.b*np.outer([-math.sin(th),math.cos(th)],jy)
        jcost.append(jy+gradient[k+1]@jc)
    ws=simpson(np.eye(n+1),dx=h,axis=1)
    wu=simpson(np.eye(n),dx=h,axis=1)
    sw=np.sqrt(50*ws);iw=np.sqrt(50*wu)
    afree=-h*np.cumsum(ws[:0:-1])[::-1]/(100*wu)
    r=np.r_[iw*(u[:,1]-afree),iw*u[:,0],sw*np.array([s.steering_angle for s in states]),sw*offsets]
    jac=np.vstack((iw[:,None]*aa,iw[:,None]*ww,sw[:,None]*jd,sw[:,None]*np.array(jcost)))
    return r,jac,basis,jc,jy,jv[-1]


def nearby_goal(problem,position):
    from shapely.geometry import Point
    point=Point(position)
    polygons=[]
    for region in problem.goal.state_list:
        shape=getattr(region,"position",None)
        if shape is None:continue
        for part in getattr(shape,"shapes",[shape]):
            geom=getattr(part,"shapely_object",None)
            if geom is not None and geom.geom_type=="Polygon":polygons.append(geom)
    if not polygons:return None,None,None
    poly=min(polygons,key=lambda candidate:candidate.distance(point))
    edge=poly.exterior
    at=edge.project(point)
    near=np.asarray(edge.interpolate(at).coords[0])
    # Select the actual containing edge and its inward direction.
    a=np.asarray(edge.interpolate(max(0,at-0.0001)).coords[0]);b=np.asarray(edge.interpolate(min(edge.length,at+0.0001)).coords[0])
    segment=b-a
    if np.linalg.norm(segment)<1e-12:return poly,near,None
    normal=np.array([-segment[1],segment[0]])/np.linalg.norm(segment)
    if normal@(np.asarray(poly.representative_point().coords[0])-near)<0:normal=-normal
    return poly,near,normal


def recover_goal(planner,sc,problem,drive):
    from shapely.geometry import Point
    if drive is None:return None
    states,x,u=drive
    pos=np.asarray(states[-1].position)
    poly,near,normal=nearby_goal(problem,pos)
    if poly is None or normal is None:return None
    point=Point(pos)
    if poly.covers(point) or not 0<poly.distance(point)<0.035:return None
    inward=np.asarray(poly.representative_point().coords[0])-near
    inward/=max(1e-12,np.linalg.norm(inward))
    displacement=near+inward*0.0000006-pos
    n=len(u);m=min(16,n)
    probes=[]
    for axis,amplitude in ((0,0.000035),(1,0.00017)):
        d=np.zeros_like(u);d[-m:,axis]=1.
        rq=planner.roll(u+amplitude*d,drive,0,sc.dt)
        if rq is None:return None
        probes.append((d,(np.asarray(rq[0][-1].position)-pos)/amplitude))
    matrix=np.column_stack([vec for d,vec in probes])
    scalars=np.linalg.lstsq(matrix,displacement,rcond=1e-6)[0]
    if abs(scalars[0])>0.08 or abs(scalars[1])>0.4:return None
    trial=u+scalars[0]*probes[0][0]+scalars[1]*probes[1][0]
    return planner.reached(planner.roll(trial,drive,0,sc.dt),0,problem)


def newton_directions(planner,sc,problem,drive):
    r,jac,basis,center,heading,speed=linear_model(planner,sc,drive)
    variants=[("free",None),("terminal-xy",center),("terminal-pose",np.vstack((center,heading,speed)))]
    poly,near,normal=nearby_goal(problem,drive[0][-1].position)
    if normal is not None:
        variants.insert(1,("goal-tangent",(normal@center)[None,:]))
    for name,constraint in variants:
        kernel=None if constraint is None else null_space(constraint,rcond=2e-8)
        if kernel is not None and not kernel.shape[1]:continue
        model=jac if kernel is None else jac@kernel
        step=np.linalg.lstsq(model,-r,rcond=1e-8)[0]
        if kernel is not None:step=kernel@step
        du=np.einsum("ndj,j->nd",basis,step)
        factor=max(1.,np.max(np.abs(du[:,0]))/.09,np.max(np.abs(du[:,1]))/.7)
        yield name,du/factor


def choose(planner,sc,problem,base,u,traffic,mode):
    warm=planner.roll(u,base,0,sc.dt)
    if warm is None:
        # Commands infinitesimally beyond an active limit are moved toward zero;
        # state values are always produced by the official dynamics.
        for factor in (1.-1e-12,1.-1e-9,1.-1e-6):
            uu=u*factor;warm=planner.roll(uu,base,0,sc.dt)
            if warm is not None:u=uu;break
    if warm is None:raise RuntimeError("The incumbent physical input initialization failed")
    viable_packet=planner.packet_clear(warm[0],0,traffic,planner.interval)
    best=None;tried=0;valid=0;repair_budget=10
    def test(name,controls,reference):
        nonlocal best,tried,valid,repair_budget
        tried+=1
        raw=planner.roll(controls,reference,0,sc.dt)
        drive=planner.reached(raw,0,problem)
        if drive is None and raw is not None and repair_budget>0 and mode=="basins":
            candidate=recover_goal(planner,sc,problem,raw)
            if candidate is not None:
                drive=candidate
                name+="-goal-corrected"
                repair_budget-=1
        if drive is None:return math.inf
        if viable_packet and not planner.packet_clear(drive[0],0,traffic,planner.interval):return math.inf
        try:cost=float(planner.scorer.evaluate_pp_solution(sc,problem,Trajectory(0,drive[0])).total_costs)
        except (ValueError,RuntimeError,IndexError):return math.inf
        if not math.isfinite(cost):return math.inf
        valid+=1
        if best is None or cost<best[0]:best=(cost,name,drive)
        return cost
    test("online-incumbent",u,warm)
    if mode=="deployed":
        for iteration in range(8):
            anchor=best[2] if best is not None else warm
            a=anchor[2]
            before=best
            anchor_cost=best[0] if best is not None and best[2] is anchor else None
            for name,d in direction_set(a,sc.dt):
                c0=anchor_cost
                if not np.any(d):continue
                plus=test(name+"+",a+d,anchor);minus=test(name+"-",a-d,anchor)
                if c0 is not None and math.isfinite(plus) and math.isfinite(minus):
                    curvature=plus+minus-2*c0
                    if curvature>1e-13:
                        alpha=np.clip((minus-plus)/(2*curvature),-20,20)
                        if 1e-5<abs(alpha)<20:test(name+"-fit",a+alpha*d,anchor)
            if best is None or best is before:break
    else:
        n=len(u);shape=np.zeros_like(u)
        shape[1:-1]=(u[:-2]+u[2:]-2*u[1:-1])*.007
        wave=np.zeros_like(u);t=(np.arange(n)+.5)/n
        wave[:,0]=.00008*np.sin(4*np.pi*t);wave[:,1]=.003*np.cos(2*np.pi*t)
        for label,offset in (("incumbent",None),("smooth",shape),("wave",wave)):
            anchor=warm if offset is None else planner.roll(u+offset,warm,0,sc.dt)
            if anchor is None:continue
            for iteration in range(2):
                previous=best
                try:
                    directions=list(newton_directions(planner,sc,problem,anchor))
                except (RuntimeError,ValueError,np.linalg.LinAlgError,IndexError) as e:
                    print("MicroJacobian",type(e).__name__,flush=True);break
                for direction,d in directions:
                    for alpha in (1.,.4,.08,.008,.0003):
                        test(f"{label}-{iteration}-{direction}-{alpha}",anchor[2]+alpha*d,anchor)
                if best is None or best is previous:break
                anchor=best[2]
    print("MicroSearch "+json.dumps(dict(method=mode,tried=tried,admissible=valid,
          chosen=best[1] if best else None,online_cost=best[0] if best else None)),flush=True)
    return (best[1],best[2]) if best else ("none",None)
