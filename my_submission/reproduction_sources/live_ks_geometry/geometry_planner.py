"""Optimize KS inputs between the current ego pose and the observed goal region."""
import math
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.affinity import translate
from commonroad.common.solution import CostFunction, VehicleType
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics
from planner.common.scoring import CostFunctionEvaluator

import approach
import guess
from guide import LanePolygon
from lane import LaneRef
from physics import record_inputs, rollout
from road_exact import drivable
from shooting import Shooting
from support import Boundary, unit


VEHICLE = VehicleType.BMW_320i


def arrival_steps(curve, speed, dt, lower, upper, follow_lanes):
    a, b, c, d = curve
    t = np.linspace(0, 1, 120)[:, None]
    path = (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    coast = np.clip(length / (max(speed, 0.1)*dt), lower, upper)
    seeds = [math.floor(coast), math.ceil(coast)]
    if np.linalg.norm(d-a) < 0.99*length:
        factors = (.80, .88, .94, 1.06, 1.12) if follow_lanes else (.90, 1.10)
        seeds.extend(round(f*coast) for f in factors)
    return sorted({min(max(int(n), lower, 3), upper) for n in seeds})


def open_road(scenario, initial, follow_lanes):
    road = drivable(scenario, initial.position)
    obstacles = list(scenario.static_obstacles)
    if follow_lanes:
        for vehicle in scenario.dynamic_obstacles:
            state = vehicle.state_at_time(initial.time_step)
            if state is not None and abs(state.velocity) < .15:
                obstacles.append(vehicle)
    if not obstacles:
        return road
    occupied = [ob.occupancy_at_time(initial.time_step).shape.shapely_object for ob in obstacles]
    available = road.difference(shapely.union_all(occupied).buffer(.12, join_style='mitre'))
    start = shapely.Point(initial.position)
    return next(part for part in shapely.get_parts(available) if part.covers(start))


def optimizer_states(states, origin, rear_distance):
    heading = np.unwrap([s.orientation for s in states])
    center = np.array([s.position for s in states]) - origin
    rear = center - rear_distance*unit(heading)
    return np.column_stack((rear, heading, [s.velocity for s in states], [s.steering_angle for s in states]))


class GeometryPlanner:
    def __init__(self, follow_lanes):
        self.follow_lanes = follow_lanes

    def plan(self, scenario, problem):
        initial = problem.initial_state
        now = int(initial.time_step)
        origin = np.asarray(initial.position, dtype=float)
        dt = float(scenario.dt)
        dynamics = VehicleDynamics.KS(VEHICLE)
        p = dynamics.parameters
        car = SimpleNamespace(b=p.b, lwb=p.a+p.b, l=p.l, w=p.w, amax=p.longitudinal.a_max,
                              vsw=p.longitudinal.v_switch, dmax=p.steering.max, wmax=p.steering.v_max)
        goal = problem.goal.state_list[0]
        target = guess.goal_polygon(problem.goal)
        road = open_road(scenario, initial, self.follow_lanes)
        curve, port = approach.build(scenario, problem, road, target, car, {'goal_margin': 0.0})
        boundary = Boundary(translate(road, xoff=-origin[0], yoff=-origin[1]), car)
        cell = np.array([[*normal, limit-normal@origin] for normal, limit in port[0]])
        yaw = getattr(goal, 'orientation', None)
        yaw_range = (yaw.start, yaw.end) if yaw is not None else None
        steps = arrival_steps(curve, initial.velocity, dt, int(goal.time_step.start)-now,
                              int(goal.time_step.end)-now, self.follow_lanes)
        scorer = CostFunctionEvaluator(CostFunction.SM1, VEHICLE)
        lane = LaneRef(scenario, t0=now)
        guidance = LanePolygon(boundary, scenario, problem, car) if self.follow_lanes else boundary
        route = guess.reference_path(scenario, problem) if self.follow_lanes else None
        best = None
        best_cost = math.inf

        for n in steps:
            seed = approach.initial_guess(curve, initial, car, n, dt)
            if route is not None:
                try:
                    seed, _ = guess.path_guess(scenario, problem, car, n, dt, P=route)
                except ValueError:
                    pass
            approx = seed[:5*(n+1)].reshape(-1,5)
            approx[0] = [*(origin-car.b*unit(initial.orientation)), initial.orientation,
                         initial.velocity, float(getattr(initial, 'steering_angle', 0.) or 0.)]
            approx[:, :2] -= origin
            model = Shooting(n, dt, car, guidance, cell, yaw_range,
                             lambda center, heading: lane(center+origin, heading), 'finite')
            for stage in range(2):
                inset = .0001 if stage == 0 else .000002
                iterations = (32 if self.follow_lanes else 20) if stage == 0 else 12
                correction = None
                for solution in model.solve(approx, inset, iterations):
                    inputs = np.diff(solution[:, [4, 3]], axis=0)/dt
                    states = rollout(dynamics, initial, inputs, dt)
                    if not states:
                        continue
                    final_center = shapely.Point(states[-1].position)
                    if stage == 0 and not self.follow_lanes and target.boundary.distance(final_center) < .002:
                        correction = optimizer_states(states, origin, car.b)
                    hit = next((k for k,s in enumerate(states[1:], 1) if problem.goal.is_reached(s)), None)
                    if hit is None or not target.contains(shapely.Point(states[hit].position)):
                        continue
                    executed = states[:hit+1]
                    centers = np.array([s.position for s in executed])-origin
                    headings = np.unwrap([s.orientation for s in executed])
                    unsafe, _ = boundary.audit(centers, headings)
                    if unsafe.any():
                        continue
                    trajectory = Trajectory(now, executed)
                    cost = float(scorer.evaluate_pp_solution(scenario, problem, trajectory).total_costs)
                    if cost < best_cost:
                        best_cost = cost
                        best = executed, inputs[:hit]
                if correction is None:
                    break
                # Account for the difference between the SQP quadrature and the official ODE solver.
                approx = correction
                _, residual = model.dynamics(approx)
                model.bias -= residual.reshape(-1, 3)
        if best is None:
            raise RuntimeError('No forward-integrated candidate reached the goal inside the road')
        states, inputs = best
        record_inputs(inputs)
        return Trajectory(now+1, states[1:])
