"""Differentiate the evaluator's matched heading residual through genuine physical input rollouts."""
import json
import numpy as np
from commonroad.scenario.trajectory import Trajectory
from planner.common.vendor.route_matcher import LaneletRouteMatcher
import tolopt


def candidates(planner,pb,z,start,t0,scenario,scorer,problem):
    from pathlib import Path
    with (Path(__file__).parent/'own_controls.json').open() as f:
        inputs=np.array(json.load(f)[str(scenario.scenario_id)]['inputs'])
    n,h=pb.N,pb.dt
    weights=tolopt.simpson_weights(n+1,h)
    wu=tolopt.simpson_weights(n,h)
    q=np.sqrt(50*wu)
    s=np.sqrt(50*weights)
    free=-h*np.cumsum(weights[:0:-1])[::-1]/(100*wu)
    matcher=LaneletRouteMatcher(scenario,planner.vt)
    x=np.r_[inputs[:,1],inputs[:,0]].copy()
    accumulated=np.vstack((np.zeros(n),h*np.tril(np.ones((n,n)))))
    zero=np.zeros((n,n))
    regular=np.vstack((np.hstack((np.diag(q),zero)),np.hstack((zero,np.diag(q))),
                       np.hstack((np.zeros((n+1,n)),s[:,None]*accumulated))))
    def run(ctrl):
        v=z.copy()
        _,_,_,speed,_,rate=tolopt.unpack(v,n)
        speed[0]=start.velocity
        speed[1:]=speed[0]+h*np.cumsum(ctrl[:n])
        rate[:]=ctrl[n:]
        states=planner._rollout(pb,v,start,t0)
        if states is None: return None
        matched,_,_=matcher.compute_curvilinear_coordinates(Trajectory(t0,states),required_properties=scorer.required_properties)
        angle=np.array([entry.delta_orientation for entry in matched.state_list])
        return v,states,s*angle
    for i,(ea,ew) in enumerate(((.0008,.000018),(.00022,.000005),(.002,.00005))):
        base=run(x)
        if base is None:return
        zbase,states,angle=base
        v=np.array([state.velocity for state in states]);d=np.array([state.steering_angle for state in states])
        residual=np.r_[q*(np.diff(v)/h-free),q*np.diff(d)/h,s*d,angle]
        gradients=np.empty((n+1,2*n))
        for j in range(2*n):
            step=ea if j<n else ew
            dx=np.zeros(2*n);dx[j]=step
            pos,neg=run(x+dx),run(x-dx)
            if pos is None or neg is None:return
            gradients[:,j]=(pos[2]-neg[2])/(2*step)
        J=np.vstack((regular,gradients))
        delta=np.linalg.lstsq(J,-residual,rcond=None)[0]
        print('R5_FD',json.dumps(dict(iteration=i,step_a=ea,step_w=ew,
              predicted_drop=float(np.linalg.norm(J@delta)**2),max_update=float(abs(delta).max()))),flush=True)
        choices=[]
        for scale in (2.,1.,.5,.25,.125,-.125,.03):
            xt=x+scale*delta
            trial=run(xt)
            if trial is None:continue
            zz,tt,_=trial
            if not problem.goal.is_reached(tt[-1]):continue
            score=float(scorer.evaluate_pp_solution(scenario,problem,Trajectory(t0,tt)).total_costs)
            yield score,tt,zz
            choices.append((score,xt))
        if not choices:return
        _,x=min(choices,key=lambda p:p[0])
