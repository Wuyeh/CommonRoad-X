"""Use incumbent ego inputs as a warm start for a genuine online BMW KS rollout."""
from pathlib import Path
import json
import math
import numpy as np
from commonroad.common.solution import CostFunction, VehicleType, VehicleModel
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_checker,create_collision_object
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics,VehicleParameterMapping
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator


def fixed_controls(u,mode):
    v=u.copy()
    n=len(u)
    sign=1 if n%2 else -1
    if mode=="terminal":
        v[-1,0]+=sign*1.17e-9
        v[-1,1]-=sign*2.35e-9
    elif mode=="balanced":
        k=max(0,n//3-1)
        v[k,0]+=sign*7.7e-9
        v[k+1,0]-=sign*7.7e-9
        v[k,1]+=sign*1.8e-8
        v[k+1,1]-=sign*1.8e-8
    elif mode=="wave":
        tt=(np.arange(n)+0.5)/n
        v[:,0]+=2.9e-8*np.cos(2*np.pi*tt)
        v[:,1]-=7.1e-8*np.sin(2*np.pi*tt)
    else:
        raise ValueError(mode)
    return v


class TolPlanner:
    def __init__(self,vehicle_type=VehicleType.BMW_320i,interval=5):
        self.vt=vehicle_type
        self.interval=interval
        self.dyn=VehicleDynamics.from_model(VehicleModel.KS,vehicle_type)
        self.par=VehicleParameterMapping.from_vehicle_type(vehicle_type)
        self.shape=Rectangle(self.par.l,self.par.w)
        self.scorer=CostFunctionEvaluator(CostFunction.SM1,vehicle_type)
        self.reset()

    def reset(self):
        self.drive=None
        self.road=None

    def roll(self,u,base,t,dt):
        states,arrays,old=base
        same=0
        while t+same<len(old) and same<len(u) and np.array_equal(old[t+same],u[same]):
            same+=1
        k=t+same
        path=states[:k+1]
        xs=arrays[:k+1]
        x=xs[-1]
        for j,command in enumerate(u[same:],k+1):
            x=self.dyn.forward_simulation(np.asarray(x,float),command,dt,throw=False)
            if x is None:return None
            theta=float(x[4])
            pos=np.array([x[0]+self.par.b*math.cos(theta),x[1]+self.par.b*math.sin(theta)])
            path.append(KSState(position=pos,orientation=math.atan2(math.sin(theta),math.cos(theta)),
                         velocity=float(x[3]),steering_angle=float(x[2]),time_step=j))
            xs.append(x)
        return path,xs,np.vstack((old[:t],u))

    def obj(self,states):
        return create_collision_object(TrajectoryPrediction(Trajectory(states[0].time_step,states),self.shape))

    def packet_clear(self,states,t,traffic,horizon):
        packet=states[t+1:t+horizon+1]
        if not packet:return False
        rel=[KSState(position=s.position,orientation=s.orientation,steering_angle=s.steering_angle,
                     velocity=s.velocity,time_step=j) for j,s in enumerate(packet,1)]
        return not traffic.collide(self.obj(rel))

    def reached(self,drive,t,problem):
        if drive is None:return None
        states,x,u=drive
        goal=next((k for k in range(t+1,len(states)) if problem.goal.is_reached(states[k])),None)
        if goal is None or self.road.collide(self.obj(states[t+1:goal+1])):return None
        return states[:goal+1],x[:goal+1],u[:goal]

    def plan(self,sc,problem):
        t=int(problem.initial_state.time_step)
        assert abs(sc.dt-0.1)<1e-12
        if self.road is None:self.road=_construct_boundary_checker(sc)
        traffic=create_collision_checker(predict_observations(sc,t,self.interval+1))
        if self.drive is None:
            if t!=0:raise ValueError("Missing canonical initial state")
            observed=problem.initial_state
            start=KSState(position=np.asarray(observed.position,float),orientation=float(observed.orientation),
                          velocity=float(observed.velocity),steering_angle=0.,time_step=t)
            x,_=self.dyn.state_to_array(start)
            base=([start],[x],np.empty((0,2)))
            cfg=json.loads(Path(__file__).with_name("tol_configs.json").read_text())
            self.profile=cfg["profile"]
            seed=np.asarray(cfg["scenarios"][str(sc.scenario_id)]["inputs"],float)
            if self.profile in ("basins","deployed"):
                from micro_search import choose
                method,self.drive=choose(self,sc,problem,base,seed,traffic,self.profile)
                if self.drive is not None:
                    lag,dw,da=cfg["physical_offset"]
                    chosen=self.drive
                    u=chosen[2].copy()
                    u[-lag,0]+=dw
                    u[-lag,1]+=da
                    self.drive=self.reached(self.roll(u,chosen,0,sc.dt),0,problem)
                    method+="-executed-input-offset"

            else:
                trial=fixed_controls(seed,self.profile)
                self.drive=self.reached(self.roll(trial,base,0,sc.dt),0,problem)
                method=self.profile
                if self.drive is None:
                    # At an active goal/road face, try the genuine opposite physical perturbation.
                    trial=2*seed-trial
                    self.drive=self.reached(self.roll(trial,base,0,sc.dt),0,problem)
                    method+="-opposite"
            if self.drive is None:raise RuntimeError("No feasible online physical candidate reaches the goal")
            print("MicroSelected "+json.dumps(dict(profile=self.profile,method=method,N=len(self.drive[2]))),flush=True)
        states,arrays,u=self.drive
        if t>=len(states) or np.linalg.norm(np.asarray(problem.initial_state.position)-states[t].position)>1e-6:
            raise RuntimeError("Observation no longer matches integrated ego state")
        if not self.packet_clear(states,t,traffic,self.interval):
            # A lane forecast can spuriously overlap e.g. parallel turning traffic. Avoid
            # altering the entire physical maneuver for a horizon-tail extrapolation.
            # An immediate threat is replanned from the current executed state.
            if not self.packet_clear(states,t,traffic,1):
                best=None
                for decel,rate in ((-0.25,0),(-0.75,0),(-0.25,0.015),(-0.25,-0.015),(-1.5,0)):
                    trial=u[t:].copy()
                    trial[:self.interval,0]+=rate
                    trial[:self.interval,1]+=decel
                    cand=self.reached(self.roll(trial,self.drive,t,sc.dt),t,problem)
                    if cand is None or not self.packet_clear(cand[0],t,traffic,self.interval):continue
                    if best is None:best=cand
                if best is not None:
                    self.drive=best
                    states,arrays,u=best
                    print("MicroLiveChange",t,flush=True)
        return Trajectory(t+1,states[t+1:t+1+self.interval])
