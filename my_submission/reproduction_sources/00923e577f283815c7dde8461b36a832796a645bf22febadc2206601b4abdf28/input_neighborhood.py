"""One physical Gauss-Newton correction to the small centered SM1 residual using derivatives in all inputs."""
import json
import math
import numpy as np
from commonroad.common.solution import CostFunction,VehicleType
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc import pycrcc
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_checker
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator
from planner.common.vendor.route_matcher import LaneletRouteMatcher
import tolopt

PROFILE = 'fine'

class InputPath(list):
    """Native solver inputs and the rear states from their unmodified official integration."""

def search(planner,sc,problem,best):
    old_cost,seed,record=best;n=len(seed)-1;h=float(sc.dt)
    assert seed.u.shape==(n,2) and len(seed.rear)==n+1
    scorer=CostFunctionEvaluator(CostFunction.SM1,VehicleType.BMW_320i)
    matcher=LaneletRouteMatcher(sc,planner.vt)
    traffic=create_collision_checker(predict_observations(sc,0,planner.interval+1))
    boundary=_construct_boundary_checker(sc);empty=pycrcc.CollisionChecker()
    qs=tolopt.simpson_weights(n+1,h);qu=tolopt.simpson_weights(n,h)
    ws,wu=np.sqrt(50*qs),np.sqrt(50*qu)
    a_free=-h*np.cumsum(qs[:0:-1])[::-1]/(100*qu)
    al_constant=float(seed[0].velocity*np.sum(qs)-50*np.dot(qu,a_free*a_free))
    x0=seed.u.copy();xrear=np.asarray(seed.rear[0],float).copy();evals=0
    def integrate(u):
        nonlocal evals
        evals+=1
        trial=InputPath([seed[0]]);trial.u=u.copy();trial.rear=[xrear.copy()];x=xrear
        for j in range(n):
            x=planner.dyn.forward_simulation(np.asarray(x,float),u[j],h,throw=False)
            if x is None:return None
            trial.rear.append(x.copy());yaw=float(x[4])
            trial.append(KSState(position=np.array([x[0]+planner.par.b*math.cos(yaw),x[1]+planner.par.b*math.sin(yaw)]),
                orientation=math.atan2(math.sin(yaw),math.cos(yaw)),velocity=float(x[3]),
                steering_angle=float(x[2]),time_step=j+1))
        return trial
    def residual(states):
        speed=np.array([s.velocity for s in states]);steer=np.array([s.steering_angle for s in states])
        projected,_,_=matcher.compute_curvilinear_coordinates(Trajectory(0,states),required_properties=scorer.required_properties)
        angles=np.array([s.delta_orientation for s in projected.state_list])
        return np.r_[wu*(np.diff(speed)/h-a_free),wu*np.diff(steer)/h,ws*steer,ws*angles]
    a_step,w_step,richardson={'moderate':(.0004,.000012,False),'fine':(.000055,.0000024,False),
                                  'extrapolated':(.0013,.00004,True)}[PROFILE]
    r0=residual(seed);J=np.empty((len(r0),2*n))
    for j in range(2*n):
        k,dim=divmod(j,2);step=(w_step,a_step)[dim]
        def difference(scale):
            perturb=np.zeros_like(x0);perturb[k,dim]=scale
            more=integrate(x0+perturb);less=integrate(x0-perturb)
            if more is None or less is None:raise ArithmeticError('input derivative outside physical interval')
            return (residual(more)-residual(less))/(2*scale)
        wide=difference(step)
        J[:,j]=(4*difference(step/2)-wide)/3 if richardson else wide
    # The right-hand side consists only of small weighted residuals. The full official
    # score is used to select real trajectories after computing this direction.
    delta,_,rank,_=np.linalg.lstsq(J,-r0,rcond=None)
    direction=delta.reshape(n,2);projected=J@delta
    predicted=-float(2*np.dot(r0,projected)+np.dot(projected,projected))
    scales={'moderate':(1.,.75,.5,.25,.125,1.5,2.,-.125),'fine':(1.,.9375,.625,.375,.0625,1.25,1.75,2.25),
            'extrapolated':(1.,.875,.6875,.4375,.1875,.03125,1.125,1.375,2.)}[PROFILE]
    candidates=[];logs=[]
    for mode in ('full','steering','acceleration'):
        vec=direction.copy()
        if mode=='steering':vec[:,1]=0.
        if mode=='acceleration':vec[:,0]=0.
        for scale in scales:
            u=x0+scale*vec
            if np.array_equal(u,x0):continue
            trial=integrate(u)
            if trial is None or not problem.goal.is_reached(trial[-1]) or any(problem.goal.is_reached(s) for s in trial[1:-1]):continue
            extent=float(np.max(np.abs(np.asarray(trial.rear)-np.asarray(seed.rear))))
            if not extent:continue
            if not planner._clear(trial,empty,boundary) or not planner._clear(trial[:planner.interval+1],traffic,boundary):continue
            rv=residual(trial);dr=rv.astype(np.longdouble)-r0.astype(np.longdouble)
            relative=float(2*np.dot(r0.astype(np.longdouble),dr)+np.dot(dr,dr))
            score=float(scorer.evaluate_pp_solution(sc,problem,Trajectory(0,trial)).total_costs)
            desc=dict(mode=mode,scale=scale,residual_change=relative,official_online_cost=score,
                      max_control_change=float(np.max(np.abs(u-x0))),max_rear_state_change=extent)
            logs.append(desc)
            if math.isfinite(score):candidates.append((score,relative,len(logs),trial,desc))
    if candidates:
        cost,_,_,trial,choice=min(candidates,key=lambda v:v[:3])
        result=cost,trial,dict(record,refinement='physical-centered-gn-'+PROFILE,cost=cost)
    else:
        choice=None;result=best
    print('CFineTrueJacobian',json.dumps(dict(profile=PROFILE,n=n,native_online_cost=old_cost,al_constant=al_constant,
          base_residual_norm2=float(np.dot(r0,r0)),predicted_model_decrease=predicted,max_direction=float(np.max(np.abs(direction))),
          a_difference=a_step,steer_rate_difference=w_step,richardson=richardson,jacobian_rank=int(rank),
          physical_rollouts=evals,scored_candidates=len(candidates),selected=choice,line_search=logs)),flush=True)
    return result
