"""Bounded deterministic perturbations of physically produced, unrounded native inputs."""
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

PROFILE = 'balanced'


class InputPath(list):
    """Preserve the true solver control sequence and intermediate integrated rear-axle state."""


def direction(n,kind,rng):
    v=np.zeros((n,2))
    if kind=='sparse':
        count=rng.integers(1,min(n,6)+1)
        at=rng.choice(n,count,replace=False)
        dims=rng.integers(0,2,size=count)
        v[at,dims]=rng.choice([-1.,1.],count)*rng.uniform(.45,1.0,count)
    elif kind=='balanced':
        # Repeated local control pairs cancel net velocity or steering-angle change.
        for _ in range(rng.integers(1,5)):
            a,b=np.sort(rng.choice(n,size=2,replace=False))
            d=rng.integers(0,2)
            weight=rng.uniform(-1,1)
            v[a,d]+=weight;v[b,d]-=weight
        if rng.random()<.5:
            indices=np.arange(n)-(n-1)/2.
            v-=np.outer(indices,(indices@v)/(indices@indices))
    else:
        t=(np.arange(n)+.5)/n
        for d in (0,1):
            values=np.zeros(n)
            for _ in range(rng.integers(1,4)):
                values+=rng.normal()*np.sin(2*np.pi*rng.integers(1,5)*t+rng.uniform(-np.pi,np.pi))
            if rng.random()<.5:values-=np.mean(values)
            v[:,d]=values
        if rng.random()<.5:v[:rng.integers(1,n//2+1),:]=0
    return v/max(np.abs(v).max(),1e-30)


def search(planner,sc,problem,best):
    old_cost,seed,record=best;n=len(seed)-1
    assert len(seed.u)==n and len(seed.rear)==n+1
    scorer=CostFunctionEvaluator(CostFunction.SM1,VehicleType.BMW_320i)
    boundary=_construct_boundary_checker(sc)
    traffic=create_collision_checker(predict_observations(sc,0,planner.interval+1))
    empty=pycrcc.CollisionChecker()
    scorer_seed=float(scorer.evaluate_pp_solution(sc,problem,Trajectory(0,seed)).total_costs)
    sid=int(str(sc.scenario_id).split('_')[-2])
    profiles={'sparse':141157,'balanced':638423,'mixed':287513}
    rng=np.random.default_rng(sid*9+profiles[PROFILE])
    amplitudes=np.array([1.0e-9,1.6e-9,2.4e-9,4.0e-9,6.8e-9,1.3e-8,3.8e-8,1.0e-7])
    chosen=best;selected=0;scored=0;att=0;physical=0
    carry=0;refinement=None
    for stage in range(2 if PROFILE=='mixed' else 1):
        anchor=chosen[1] if stage else seed
        for index in range(80):
            mode=PROFILE if PROFILE!='mixed' else ('mixed','sparse','balanced')[index%3]
            v=direction(n,mode,rng)
            amp=amplitudes[index%len(amplitudes)]
            for sign in (-1,1):
                att+=1
                du=v*(amp*sign)
                changed=np.flatnonzero(np.any(du!=0,axis=1))
                if not len(changed):continue
                k=int(changed[0])
                u=anchor.u+du
                trial=InputPath(anchor[:k+1]);trial.u=u;trial.rear=list(anchor.rear[:k+1])
                x=trial.rear[-1]
                for j in range(k,n):
                    x=planner.dyn.forward_simulation(np.asarray(x,float),u[j],sc.dt,throw=False)
                    if x is None:break
                    trial.rear.append(x.copy())
                    yaw=float(x[4])
                    trial.append(KSState(position=np.array([x[0]+planner.par.b*math.cos(yaw),x[1]+planner.par.b*math.sin(yaw)]),
                        orientation=math.atan2(math.sin(yaw),math.cos(yaw)),velocity=float(x[3]),
                        steering_angle=float(x[2]),time_step=j+1))
                if len(trial)!=n+1 or not problem.goal.is_reached(trial[-1]):continue
                if any(problem.goal.is_reached(s) for s in trial[k+1:-1]):continue
                # Require a genuine physical state change before an online tie can replace the seed.
                extent=float(np.max(np.abs(np.asarray(trial.rear)-np.asarray(seed.rear))))
                if extent<1e-13:continue
                physical+=1
                try:cost=float(scorer.evaluate_pp_solution(sc,problem,Trajectory(0,trial)).total_costs)
                except (ValueError,RuntimeError,IndexError):continue
                scored+=1
                if not np.isfinite(cost) or cost>chosen[0]:continue
                is_tie=cost==chosen[0]
                # Stable reservoir sampling among ties stops the unchanged seed from
                # winning every equal-cost direction, without changing output serialization.
                carry=carry+1 if is_tie else 1
                if selected and is_tie and rng.integers(carry):continue
                if not planner._clear(trial[k:],empty,boundary) or not planner._clear(trial[:planner.interval+1],traffic,boundary):continue
                desc=dict(profile=PROFILE,stage=stage,index=index,sign=sign,amplitude=float(amp),
                    mode=mode,max_rear_state_change=extent,max_input_change=float(np.max(np.abs(trial.u-seed.u))))
                chosen=(cost,trial,dict(record,refinement='native-'+PROFILE,cost=cost))
                refinement=desc;selected+=1
    print('CFinePhysical',json.dumps(dict(initial_cost=old_cost,recomputed_seed=scorer_seed,online_cost=chosen[0],
          proposed=att,physically_different=physical,scored=scored,replacements=selected,selected=refinement)),flush=True)
    return chosen
