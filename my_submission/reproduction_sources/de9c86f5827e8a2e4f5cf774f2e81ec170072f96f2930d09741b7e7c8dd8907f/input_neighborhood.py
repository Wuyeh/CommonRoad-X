"""Search real physical perturbations of the unrounded controls selected by the online solver."""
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


class InputPath(list):
    """The native solver's own propagated states, physical controls and internal rear-axle states."""


def search(planner,sc,problem,best):
    old_cost,seed,record=best
    n=len(seed)-1
    assert len(seed.u)==n and len(seed.rear)==n+1
    boundary=_construct_boundary_checker(sc)
    traffic=create_collision_checker(predict_observations(sc,0,planner.interval+1))
    empty=pycrcc.CollisionChecker()
    scorer=CostFunctionEvaluator(CostFunction.SM1,VehicleType.BMW_320i)
    chosen=best
    scored=0;attempts=0
    def trial(anchor,delta):
        nonlocal chosen,attempts,scored
        attempts+=1
        start_index=int(np.flatnonzero(np.any(delta!=0,axis=1))[0])
        u=anchor.u+delta
        out=InputPath(anchor[:start_index+1]);out.u=u;out.rear=list(anchor.rear[:start_index+1])
        x=out.rear[-1]
        for j in range(start_index,n):
            x=planner.dyn.forward_simulation(np.asarray(x,float),u[j],sc.dt,throw=False)
            if x is None:return
            th=float(x[4]);out.rear.append(x)
            out.append(KSState(position=np.array([x[0]+planner.par.b*math.cos(th),x[1]+planner.par.b*math.sin(th)]),
                       orientation=math.atan2(math.sin(th),math.cos(th)),velocity=float(x[3]),steering_angle=float(x[2]),time_step=j+1))
        if not problem.goal.is_reached(out[-1]) or any(problem.goal.is_reached(s) for s in out[start_index+1:-1]):return
        try:cost=float(scorer.evaluate_pp_solution(sc,problem,Trajectory(0,out)).total_costs)
        except (ValueError,RuntimeError,IndexError):return
        scored+=1
        if cost>=chosen[0]:return
        if planner._clear(out[start_index:],empty,boundary) and planner._clear(out[:planner.interval+1],traffic,boundary):
            chosen=cost,out,dict(record,refinement='native-input-neighborhood',cost=cost)
    t=(np.arange(n)+.5)/n
    for stage in range(2):
        anchor=chosen[1]
        for dim in (0,1):
            for frac in (0,.18,.39,.61,.83,1):
                k=min(n-1,int(frac*n))
                for paired in (False,True):
                    for size in (1.3e-9,1.7e-8,1.1e-7):
                        for sign in (-1,1):
                            v=np.zeros_like(anchor.u);v[k,dim]=sign*size
                            if paired and k+1<n:v[k+1,dim]=-sign*size
                            elif paired:continue
                            trial(anchor,v)
            for scale in (2e-9,1.3e-8,8.7e-8):
                for wave in (np.sin(2*np.pi*t),np.cos(np.pi*t),np.sin(3*np.pi*t)):
                    for sign in (-1,1):
                        v=np.zeros_like(anchor.u);v[:,dim]=sign*scale*wave
                        trial(anchor,v)
        if chosen[1] is anchor:break
    print('NativeInputNeighborhood',json.dumps(dict(initial=old_cost,online_cost=chosen[0],proposed=attempts,scored=scored)),flush=True)
    return chosen

