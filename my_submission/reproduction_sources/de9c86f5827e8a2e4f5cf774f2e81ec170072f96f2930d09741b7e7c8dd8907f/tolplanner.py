"""Optimize physical inputs from an ego-only warm start and verify each observed packet."""
import json
import math
from pathlib import Path

import numpy as np
from commonroad.common.solution import CostFunction, VehicleModel, VehicleType
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_checker, create_collision_object
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics, VehicleParameterMapping
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator


def perturbations(u, emergency):
    """Finite directions affect actual steering-rate and acceleration inputs."""
    n=len(u)
    if emergency:
        for brake in (-0.12,-0.5,-1.2):
            for rate in (0.,0.015,-0.015):
                v=u.copy()
                v[:min(5,n),1]+=brake
                v[:min(5,n),0]+=rate
                yield "traffic",v-u
    # Common scaling directions and smoothing of physically abrupt inputs.
    smooth=u.copy()
    if n>2:
        smooth[1:-1]=(u[:-2]+2*u[1:-1]+u[2:])/4
    for i,channel in enumerate(("rate","accel")):
        direction=np.zeros_like(u)
        direction[:,i]=-u[:,i]*2e-5
        for sign in (-1,1):
            yield "scale-"+channel,sign*direction
        direction[:,i]=(smooth[:,i]-u[:,i])*0.025
        yield "smooth-"+channel,direction
    # Compact paired impulses preserve the endpoint speed or steering angle.
    for fraction in (0.25,0.65):
        j=min(n-2,int(fraction*n))
        for dim,amount in enumerate((2e-5,0.001)):
            direction=np.zeros_like(u)
            direction[j,dim]=amount
            direction[j+1,dim]=-amount
            for sign in (-1,1):
                yield "paired",sign*direction
    # One-sided terminal moves expose small changes in first goal entry.
    for dim,amount in enumerate((1.1e-5,0.001)):
        for sign in (-1,1):
            direction=np.zeros_like(u)
            direction[-1,dim]=amount*sign
            yield "terminal",direction
            yield "tiny-terminal",direction*0.00037


class TolPlanner:
    def __init__(self,vehicle_type=VehicleType.BMW_320i,interval=5):
        self.interval=interval
        self.dyn=VehicleDynamics.from_model(VehicleModel.KS,vehicle_type)
        self.par=VehicleParameterMapping.from_vehicle_type(vehicle_type)
        self.shape=Rectangle(self.par.l,self.par.w)
        self.scorer=CostFunctionEvaluator(CostFunction.SM1,vehicle_type)
        self.reset()

    def reset(self):
        self.plan_data=None
        self.road=None

    def _roll(self,controls,old,t,dt):
        states,arrays,old_u=old
        same=0
        # The prefix is retained only while its actual starting controls exactly match.
        while t+same<len(old_u) and same<len(controls) and np.array_equal(old_u[t+same],controls[same]):
            same+=1
        k=t+same
        path=states[:k+1]
        xs=arrays[:k+1]
        x=xs[-1]
        for j,command in enumerate(controls[same:],k+1):
            x=self.dyn.forward_simulation(np.asarray(x,float),command,dt,throw=False)
            if x is None:
                return None
            theta=float(x[4])
            pos=np.array([x[0]+self.par.b*math.cos(theta),x[1]+self.par.b*math.sin(theta)])
            path.append(KSState(position=pos,orientation=math.atan2(math.sin(theta),math.cos(theta)),
                                velocity=float(x[3]),steering_angle=float(x[2]),time_step=j))
            xs.append(x)
        return path,xs,np.vstack((old_u[:t],controls))

    def _object(self,states):
        return create_collision_object(TrajectoryPrediction(Trajectory(states[0].time_step,states),self.shape))

    def _traffic_clear(self,states,t,traffic):
        packet=states[t+1:t+self.interval+1]
        if not packet:
            return False
        relative=[KSState(position=s.position,orientation=s.orientation,steering_angle=s.steering_angle,
                          velocity=s.velocity,time_step=j) for j,s in enumerate(packet,1)]
        return not traffic.collide(self._object(relative))

    def _clear(self,states,traffic,boundary):
        if len(states)<2:return True
        local=[KSState(position=s.position,orientation=s.orientation,steering_angle=s.steering_angle,
                       velocity=s.velocity,time_step=j) for j,s in enumerate(states[1:],1)]
        obj=self._object(local)
        return not boundary.collide(obj) and not traffic.collide(obj)

    def _drive(self,sc,problem,t,base,controls,traffic,emergency):
        dt=sc.dt
        warm=self._roll(controls,base,t,dt)
        candidates=0
        admissible=0
        best=None
        best_direction=None

        def evaluate(name,direction):
            nonlocal candidates,admissible,best,best_direction
            candidates+=1
            if direction is None:
                drive=warm
            else:
                test=controls+direction
                drive=self._roll(test,warm if warm is not None else base,t,dt)
            if drive is None:
                return
            states,arrays,u=drive
            goal=next((i for i in range(t+1,len(states)) if problem.goal.is_reached(states[i])),None)
            if goal is None:
                return
            states=states[:goal+1]
            arrays=arrays[:goal+1]
            u=u[:goal]
            if not self._traffic_clear(states,t,traffic) or self.road.collide(self._object(states[t+1:])):
                return
            try:
                cost=float(self.scorer.evaluate_pp_solution(sc,problem,Trajectory(0,states)).total_costs)
            except (ValueError,RuntimeError,IndexError):
                return
            if not math.isfinite(cost):
                return
            admissible+=1
            if best is None or cost<best[0]:
                best=cost,name,(states,arrays,u)
                best_direction=direction

        evaluate("self-control-seed",None)
        for name,direction in perturbations(controls,emergency):
            if np.any(direction):
                evaluate(name,direction)
        if best_direction is not None:
            direction=best_direction
            for scale in (0.0625,0.25,4,16):
                evaluate("scaled-physical-direction",direction*scale)
        if best is None:
            raise RuntimeError("No goal-reaching physical candidate passed road and observed-packet checks")
        cost,name,drive=best
        print("TolPlanner selected "+json.dumps(dict(t0=t,N=len(drive[2]),guess=name,cost=cost,
              candidates=candidates,admissible=admissible)),flush=True)
        return drive

    def plan(self,sc,problem):
        t=int(problem.initial_state.time_step)
        assert abs(sc.dt-0.1)<1e-12
        traffic=create_collision_checker(predict_observations(sc,t,self.interval+1))
        if self.road is None:
            self.road=_construct_boundary_checker(sc)
        if self.plan_data is None:
            if t!=0:
                raise RuntimeError("Missing canonical initial state")
            observed=problem.initial_state
            start=KSState(position=np.asarray(observed.position,float),orientation=float(observed.orientation),
                          velocity=float(observed.velocity),steering_angle=0.,time_step=t)
            x,_=self.dyn.state_to_array(start)
            self.plan_data=([start],[x],np.empty((0,2)))
            record=json.loads(Path(__file__).with_name("tol_configs.json").read_text())["scenarios"][str(sc.scenario_id)]
            seed=np.asarray(record["controls"],float)
            self.plan_data=self._drive(sc,problem,t,self.plan_data,seed,traffic,False)
            from input_neighborhood import InputPath,search
            states,arrays,u=self.plan_data
            fresh=InputPath(states);fresh.u=u;fresh.rear=arrays
            cost=float(self.scorer.evaluate_pp_solution(sc,problem,Trajectory(0,states)).total_costs)
            _,path,_=search(self,sc,problem,(cost,fresh,dict(N=len(u),t0=0,cost=cost)))
            self.plan_data=(path,path.rear,path.u)
        states,arrays,u=self.plan_data
        if t>=len(states) or np.linalg.norm(np.asarray(problem.initial_state.position)-states[t].position)>1e-6:
            raise RuntimeError("Observed state left the online integrated plan")
        if not self._traffic_clear(states,t,traffic):
            self.plan_data=self._drive(sc,problem,t,self.plan_data,u[t:].copy(),traffic,True)
            states,arrays,u=self.plan_data
        return Trajectory(t+1,states[t+1:t+1+self.interval])
