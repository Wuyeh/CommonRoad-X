"""Plan a left-hand pass at a fork from the initial observation and the public goal."""
import math

import numpy as np
import shapely
from shapely.ops import nearest_points
from commonroad.common.solution import CostFunction, VehicleType, VehicleModel
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object, create_collision_checker
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator
import bend
import guess
import scene
import tolopt


VEHICLE = VehicleType.BMW_320i
GOAL_INSET = 0.000015


from physics import rollout, record_inputs


def leading_vehicle(scenario, initial):
    forward=np.array([math.cos(initial.orientation),math.sin(initial.orientation)])
    left=np.array([-forward[1],forward[0]])
    eligible=[]
    for obstacle in scenario.dynamic_obstacles:
        state=obstacle.state_at_time(initial.time_step)
        if state is None:
            continue
        delta=state.position-initial.position
        if delta@forward>0 and abs(delta@left)<2.8 and math.cos(state.orientation-initial.orientation)>.8:
            eligible.append((float(delta@forward),state))
    if not eligible:
        return None
    distance, state = min(eligible,key=lambda item:item[0])
    return distance,state,forward,left


def passing_constraints(problem, nominal, leader, start):
    distance, lead, forward, left = leader
    # The competition planner's opening/closing-gap settings for the fork.
    lateral_allowance = 1.817 if start.velocity>lead.velocity else 1.77
    time=np.arange(problem.N+1)*problem.dt
    braking_time = np.minimum(time,lead.velocity/8.8)
    predicted = distance+lead.velocity*braking_time-.5*8.8*braking_time**2
    progress = (tolopt.centers(problem,nominal)-start.position)@forward
    blend=np.clip((5.8-np.abs(progress-predicted))/3.0,0.,1.)
    offset=(3.-2.*blend)*blend**2*lateral_allowance
    axis=-left
    return [[int(k),int(k),float(axis[0]),float(axis[1]),float(axis@lead.position-offset[k])]
            for k in range(1,len(time)) if offset[k]>.04]


def controls(problem,z):
    _,_,_,velocity,_,steering_rate=tolopt.unpack(z,problem.N)
    return np.column_stack((steering_rate,np.diff(velocity)/problem.dt))


class ForkPlanner:
    def plan(self, scenario, planning_problem):
        initial=planning_problem.initial_state
        now=int(initial.time_step)
        dt=float(scenario.dt)
        leader=leading_vehicle(scenario,initial)
        if leader is None:
            raise ValueError('The passing maneuver needs an observed vehicle ahead')
        dyn=VehicleDynamics.KS(VEHICLE)
        car=tolopt.Car(dyn.parameters)
        shape=Rectangle(car.l, car.w)
        start=KSState(position=np.asarray(initial.position),orientation=initial.orientation,
                      steering_angle=float(getattr(initial,'steering_angle',0.) or 0.),velocity=initial.velocity,time_step=now)
        x0,_=dyn.state_to_array(start)
        target=guess.goal_polygon(planning_problem.goal)
        inner=target.buffer(-GOAL_INSET)
        route=guess.reference_path(scenario,planning_problem)
        goal_hp=scene.goal_halfplanes(planning_problem.goal,margin=GOAL_INSET)
        yaw=scene.goal_heading(planning_problem.goal)
        lane=scene.LaneRef(scenario,VEHICLE,t0=now)
        road=scene.Road(scenario.lanelet_network,margin=.00002)
        road_check=_construct_boundary_checker(scenario)
        coast=target.distance(shapely.Point(initial.position))/(dt*max(.1,initial.velocity))
        lo,hi=scene.goal_time(planning_problem.goal)
        horizons=sorted({n for n in (math.floor(coast),math.ceil(coast)) if max(2,lo-now)<=n<=hi-now})
        current_traffic=create_collision_checker(predict_observations(scenario,now,6))
        scorer=CostFunctionEvaluator(CostFunction.SM1,VEHICLE)
        best_cost=math.inf
        best=None
        for n in horizons:
            pb=tolopt.Problem(car,dt,x0,n,lane,goal_halfplanes=goal_hp,goal_heading=yaw,road=road)
            pb.fric=.99999
            pb.wmax=car.wmax*.99999
            initial_guess,_=bend.seed(scenario,planning_problem,car,n,dt,route,0.)
            plan,_=tolopt.solve(pb,initial_guess,iters=32,tol=2e-7)
            bounds=passing_constraints(pb,plan,leader,start)
            if not bounds:
                continue
            for allowance in (.3,0.):
                pb.center_hp=[[*row[:-1],row[-1]+allowance] for row in bounds]
                plan,_=tolopt.solve(pb,plan,iters=20,rho=16000.,tol=2e-7)
            candidates = [(plan, list(pb.center_hp))]
            for _ in range(3):
                revised = passing_constraints(pb, plan, leader, start)
                if not revised:
                    break
                pb.center_hp = revised
                revised_plan, _ = tolopt.solve(pb, plan, iters=20, rho=16000., tol=2e-7)
                shift = tolopt.centers(pb, revised_plan) - tolopt.centers(pb, plan)
                plan = revised_plan
                if np.max(np.linalg.norm(shift,axis=1)) < 1.e-5:
                    break
            candidates.append((plan, list(pb.center_hp)))
            for plan, passing_bounds in candidates:
                pb.center_hp = list(passing_bounds)
                # The convex hull of a curved goal can contain points outside the lanelet.
                # Constrain the actual endpoint to the interior of the observed polygon.
                for _ in range(4):
                    inputs=controls(pb,plan)
                    states=rollout(dyn,initial,inputs,dt)
                    if not states:
                        break
                    end=shapely.Point(states[-1].position)
                    if inner.covers(end):
                        hit=next((k for k,s in enumerate(states[1:],1) if planning_problem.goal.is_reached(s)),None)
                        if hit is None or not target.contains(shapely.Point(states[hit].position)):
                            break
                        states=states[:hit+1]
                        traj=Trajectory(now,states)
                        body=create_collision_object(TrajectoryPrediction(traj,shape))
                        immediate=create_collision_object(TrajectoryPrediction(Trajectory(now,states[:7]),shape))
                        if not road_check.collide(body) and not current_traffic.collide(immediate):
                            cost=float(scorer.evaluate_pp_solution(scenario,planning_problem,traj).total_costs)
                            if cost<best_cost:
                                best_cost=cost
                                best=(states,inputs[:hit])
                        break
                    projected=np.array(nearest_points(end,inner)[1].coords[0])
                    normal=states[-1].position-projected
                    distance=np.linalg.norm(normal)
                    if distance<1e-12:
                        break
                    normal/=distance
                    pb.center_hp.append([n,n,*normal,normal@projected-2.e-6])
                    plan,_=tolopt.solve(pb,plan,iters=24,rho=18000.,tol=1e-7)
        if best is None:
            raise RuntimeError('No integrated passing trajectory reached the observed goal')
        states,inputs=best
        record_inputs(inputs)
        return Trajectory(now+1,states[1:])
