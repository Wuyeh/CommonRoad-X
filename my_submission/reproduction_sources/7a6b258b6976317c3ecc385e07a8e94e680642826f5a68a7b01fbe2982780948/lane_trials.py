"""Realize public alternate-lane gates with smooth physical controls and characterize the full official match."""
import json
import math
from pathlib import Path
import numpy as np
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_checker
from commonroad.common.solution import CostFunction
from planner.common.vendor.route_matcher import LaneletRouteMatcher
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator
from types import SimpleNamespace
import tolopt


def smoothstep(t):
    t=np.clip(t,0.,1.)
    return t**3*(10+t*(-15+6*t))


def drive(planner,start,pb,samples,shift):
    n,h=pb.N,pb.dt
    th=np.unwrap(samples[:,2])
    path=samples[:,:2]+shift
    # Feed forward only the change in tangent/curvature and speed relative to
    # the submitted ego path. This preserves the physical incumbent at zero offset.
    nominal=np.gradient(samples[:,:2],axis=0)
    varied=np.gradient(path,axis=0)
    angles=np.unwrap(np.arctan2(varied[:,1],varied[:,0])-np.arctan2(nominal[:,1],nominal[:,0]))
    angles-=2*np.pi*np.round(angles[0]/(2*np.pi))
    sens=np.gradient(angles)
    length=np.maximum(np.linalg.norm(varied,axis=1),0.05)
    steering=samples[:,4]+np.arctan(planner.car.lwb*sens/length)
    steering[0]=start.steering_angle
    speed=samples[:,3]*np.clip(length/np.maximum(np.linalg.norm(nominal,axis=1),0.05),0.70,1.30)
    speed[0]=start.velocity
    z=np.zeros(6*n+5)
    _,_,_,v,_,w=tolopt.unpack(z,n)
    # Limit the proposed commands before passing them to the official integrator.
    aa=np.clip(np.diff(speed)/h,-0.98*planner.car.amax,0.98*planner.car.amax)
    v[0]=start.velocity
    v[1:]=v[0]+h*np.cumsum(aa)
    w[:]=np.clip(np.diff(steering)/h,-0.99*planner.car.wmax,0.99*planner.car.wmax)
    return planner._rollout(pb,z,start,0),z


def choose(planner,sc,problem,start,cfg,here):
    sid=str(sc.scenario_id)
    row=json.loads((Path(here)/'r4_paths.json').read_text())[sid]
    samples=np.array(row['ego'])
    n=len(samples)-1
    pb=SimpleNamespace(N=n,dt=sc.dt)
    trace=LaneletRouteMatcher(sc,planner.vt)
    scorer=CostFunctionEvaluator(CostFunction.SM1,planner.vt)
    boundary=_construct_boundary_checker(sc)
    traffic=create_collision_checker(predict_observations(sc,0,n+2))
    t=np.arange(n+1)
    variants=row['variants']
    best=None
    def inspect(name,shift,target=None):
        nonlocal best
        st,z=drive(planner,start,pb,samples,shift)
        outcome=dict(trial=name,target=target,N=n)
        if st is not None:
            tr=Trajectory(0,st)
            try:
                _,route,_=trace.compute_curvilinear_coordinates(tr,required_properties=[])
                reached=next((k for k,q in enumerate(st[1:],1) if problem.goal.is_reached(q)),None)
                outcome.update(route=list(map(int,route)),first=reached)
                if reached==n and planner._clear(st,traffic,boundary):
                    cost=float(scorer.evaluate_pp_solution(sc,problem,tr).total_costs)
                    outcome.update(clear=True,cost=cost)
                    if best is None or cost < best[0]:
                        err=planner._errors(st,sc.dt)
                        if all(x[0] for x in err) and max(x[1] for x in err)<=1e-4 and max(x[2] for x in err)<=5e-4:
                            best=(cost,st,dict(t0=0,N=n,guess=name,feas=True,cost=cost,route=outcome['route']))
            except (ValueError,RuntimeError,ArithmeticError) as exc:
                outcome['reason']=str(exc)
        else:
            outcome['reason']='official dynamics rejected a command'
        print('R4Lane',json.dumps(outcome),flush=True)
    inspect('deployed-controls',np.zeros((n+1,2)))
    for variant in variants:
        for mode,gate in variant['gates'].items():
            k=gate['k']
            width=min(k,max(4,round(0.35*n)))
            end=min(n,k+max(4,round((0.25 if mode=='borrow' else 0.65)*n)))
            down=max(0.5,end-k)
            fraction=smoothstep((t-(k-width))/width)*(1-smoothstep((t-k)/down))
            for scale in (0.65,1.0):
                offset=np.asarray(gate['normal'])*gate['offset']*scale
                trial=f"{variant['origin']}-{variant['target']}-{mode}-{scale}"
                inspect(trial,fraction[:,None]*offset,int(variant['target']))
    return best
