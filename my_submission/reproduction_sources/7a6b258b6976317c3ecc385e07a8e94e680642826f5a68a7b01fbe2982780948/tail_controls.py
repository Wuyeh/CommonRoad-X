"""At initial plan selection, polish the last physical commands of the in-memory f60a drive."""
import json
import math
import numpy as np
from commonroad.common.solution import CostFunction,VehicleType
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc import pycrcc
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from planner.common.scoring import CostFunctionEvaluator


def refine(planner,sc,problem,best):
    old_cost,states,record=best
    if len(states)<7 or states[0].time_step!=0:return best
    scorer=CostFunctionEvaluator(CostFunction.SM1,VehicleType.BMW_320i)
    boundary=_construct_boundary_checker(sc)
    empty=pycrcc.CollisionChecker()
    active=best
    tried=0
    history=[]
    # Only the last one to three inputs change. The earlier states are the actual
    # dynamic states of the original online solver, in their original precision.
    for depth in (1,2,3):
        base_cost=active[0]
        prefix=active[1][:-depth]
        old=active[1][-depth-1:]
        u=np.array([[(b.steering_angle-a.steering_angle)/sc.dt,(b.velocity-a.velocity)/sc.dt] for a,b in zip(old,old[1:])])
        x0,_=planner.dyn.state_to_array(prefix[-1])
        def test(candidate):
            nonlocal active,tried
            tried+=1
            x=x0.copy()
            suffix=[]
            for j,command in enumerate(candidate):
                x=planner.dyn.forward_simulation(x,command,sc.dt,throw=False)
                if x is None:return math.inf
                th=float(x[4]);rear=x[:2]
                s=KSState(position=rear+planner.par.b*np.array([math.cos(th),math.sin(th)]),
                          steering_angle=float(x[2]),velocity=float(x[3]),
                          orientation=math.atan2(math.sin(th),math.cos(th)),time_step=prefix[-1].time_step+j+1)
                suffix.append(s)
            if not problem.goal.is_reached(suffix[-1]) or any(problem.goal.is_reached(s) for s in suffix[:-1]):return math.inf
            if not planner._clear([prefix[-1]]+suffix,empty,boundary):return math.inf
            path=prefix+suffix
            try:cost=float(scorer.evaluate_pp_solution(sc,problem,Trajectory(0,path)).total_costs)
            except (ValueError,RuntimeError,IndexError):return math.inf
            if cost<active[0]:
                active=(cost,path,dict(record,refinement='terminal-physical',cost=cost))
            return cost
        probes=(1.1e-9,2e-8,3e-7,1e-5,0.0007) if depth==1 else (3e-8,3e-6,0.0003)
        for dim in (0,1):
            for shape in (([1],) if depth==1 else (([1,-1],[1,1]) if depth==2 else ([1,-2,1],[1,0,-1]))):
                direction=np.zeros_like(u)
                direction[:,dim]=shape
                for size in probes:
                    h=size*(1 if dim==0 else 8)
                    plus=test(u+h*direction);minus=test(u-h*direction)
                    if math.isfinite(plus) and math.isfinite(minus):
                        curvature=plus+minus-2*base_cost
                        if curvature>3e-14:
                            scale=(minus-plus)/(2*curvature)
                            if 0.005<abs(scale)<10:test(u+h*scale*direction)
        history.append(active[0])
    print('TailPhysical',json.dumps(dict(initial=old_cost,online_cost=active[0],evaluations=tried,after_depth=history)),flush=True)
    return active

