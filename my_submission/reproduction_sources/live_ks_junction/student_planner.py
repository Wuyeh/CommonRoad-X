"""Use the live approach observation to choose a passing trajectory or follow the route."""
import math
import sys
from pathlib import Path

import numpy as np
from commonroad.common.solution import CostFunction, VehicleType, VehicleModel
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object, create_collision_checker
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator
from planner.spec import PlannerSpec
from simulation.simulations import SimulationSettings
from following import JunctionPlanner, direction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live_ks_geometry'))
import guess
import scene
import tolopt
from physics import record_inputs, rollout


VEHICLE = VehicleType.BMW_320i
SIDE_CLEARANCE = .05       # lateral distance kept to the lead's braking envelope [m]
ROAD_MARGIN = 1e-4         # numerical margins of the optimizer (road edge, goal region) [m]
GOAL_MARGIN = 1e-5
LIMIT_FRACTION = .9999     # share of the friction circle and of the steering rate limit that is used


def forward_vehicle(scenario, initial):
    axis = direction(initial.orientation)
    normal = direction(initial.orientation + math.pi / 2)
    leads = []
    for obstacle in scenario.dynamic_obstacles:
        state = obstacle.state_at_time(initial.time_step)
        if state is None:
            continue
        delta = state.position - initial.position
        gap = delta @ axis
        if (gap > 0 and abs(delta @ normal) < 2.5
                and math.cos(state.orientation - initial.orientation) > .85):
            leads.append((gap, state, obstacle.obstacle_shape))
    return min(leads, key=lambda x: x[0]) if leads else None


def passing_envelope(problem, plan, leader, goal, initial):
    """Keep the ego footprint clear of the lead's straight-ahead braking envelope."""
    _, state, shape = leader
    axis = direction(state.orientation)
    side = direction(state.orientation + math.pi / 2)
    if (goal - initial.position) @ side < 0:
        side = -side
    centers = tolopt.centers(problem, plan)
    progress = (centers - state.position) @ axis
    time = np.arange(problem.N + 1) * problem.dt
    brake_time = np.minimum(time, state.velocity / 8.)
    near = state.velocity * brake_time - 4. * brake_time**2
    far = state.velocity * time
    half_length = .5 * (problem.car.l + shape.length) + .6
    encounters = np.flatnonzero((progress > near - half_length) & (progress < far + half_length))
    offset = -side @ state.position - shape.width / 2 - SIDE_CLEARANCE
    return [[int(k), int(k), *(-side), float(offset)] for k in encounters if k]


def body(states, car):
    prediction = TrajectoryPrediction(Trajectory(states[0].time_step, states), Rectangle(car.l, car.w))
    return create_collision_object(prediction)


class ApproachPlanner:
    def __init__(self):
        self.dyn = VehicleDynamics.KS(VEHICLE)
        self.car = tolopt.Car(self.dyn.parameters)
        self.follower = JunctionPlanner()
        self.states = None
        self.inputs = []

    def prepare(self, scenario, problem):
        initial = problem.initial_state
        leader = forward_vehicle(scenario, initial)
        if leader is None:
            return
        base = KSState(time_step=initial.time_step, position=initial.position, orientation=initial.orientation,
                       velocity=initial.velocity, steering_angle=float(getattr(initial, 'steering_angle', 0.) or 0.))
        x0, _ = self.dyn.state_to_array(base)
        self.follower.x = x0
        route = guess.reference_path(scenario, problem)
        goal = guess.goal_polygon(problem.goal)
        target = np.asarray(goal.centroid.coords[0])
        arc = guess.arclength(route)
        distance = guess.project(route, arc, target)[0] - guess.project(route, arc, initial.position)[0]
        coast = distance / (max(1., initial.velocity) * scenario.dt)
        lower, upper = scene.goal_time(problem.goal)
        # every arrival step between 1.15 and 1.28 times the coasting time, plus two longer ones
        first, last = round(coast * 1.15), round(coast * 1.28)
        horizons = sorted({int(np.clip(n, max(3, lower), upper))
                           for n in (*range(first, last + 1), round(coast * 1.42), round(coast * 1.60))})
        road = scene.Road(scenario.lanelet_network, margin=ROAD_MARGIN)
        road.use_vertices()
        lane = scene.LaneRef(scenario, VEHICLE, t0=initial.time_step)
        goal_hp = scene.goal_halfplanes(problem.goal, margin=GOAL_MARGIN)
        yaw = scene.goal_heading(problem.goal)
        boundary = _construct_boundary_checker(scenario)
        traffic = create_collision_checker(predict_observations(scenario, initial.time_step, 6))
        scorer = CostFunctionEvaluator(CostFunction.SM1, VEHICLE)
        winner = math.inf
        for n in horizons:
            pb = tolopt.Problem(self.car, scenario.dt, x0, n, lane, goal_halfplanes=goal_hp,
                                goal_heading=yaw, road=road)
            pb.fric = LIMIT_FRACTION
            pb.wmax = self.car.wmax * LIMIT_FRACTION
            seed, _ = guess.path_guess(scenario, problem, self.car, n, scenario.dt, P=route)
            plan, _ = tolopt.solve(pb, seed, iters=38)
            for _ in range(2):
                pb.body_hp = passing_envelope(pb, plan, leader, target, initial)
                plan, _ = tolopt.solve(pb, plan, iters=32, rho=18000.)
            _, _, _, speed, _, rate = tolopt.unpack(plan, n)
            controls = np.column_stack((rate, np.diff(speed) / scenario.dt))
            states = rollout(self.dyn, initial, controls, scenario.dt)
            hit = next((k for k, s in enumerate(states[1:], 1) if problem.goal.is_reached(s)), None)
            if hit is None:
                continue
            states = states[:hit + 1]
            if boundary.collide(body(states, self.car)) or traffic.collide(body(states[:6], self.car)):
                continue
            score = float(scorer.evaluate_pp_solution(scenario, problem, Trajectory(initial.time_step, states)).total_costs)
            if score < winner:
                winner = score
                self.states = states
                self.inputs = controls[:hit].tolist()

    def plan(self, scenario, problem):
        now = problem.initial_state.time_step
        if now == 0:
            self.prepare(scenario, problem)
        if self.states is not None:
            packet = self.states[now:now + 5]
            traffic = create_collision_checker(predict_observations(scenario, now, len(packet)))
            if traffic.collide(body(packet, self.car)):
                self.follower.inputs = self.inputs[:now]
                self.states = None
            else:
                state = self.states[now + 1]
                self.follower.x = self.dyn.forward_simulation(
                    self.follower.x, np.asarray(self.inputs[now]), scenario.dt, throw=True)
                if problem.goal.is_reached(state):
                    record_inputs(self.inputs[:now + 1])
                return Trajectory(now + 1, [state])
        return self.follower.plan(scenario, problem)


def create_planner():
    return PlannerSpec(ApproachPlanner(), vehicle_type=VEHICLE, vehicle_model=VehicleModel.KS,
                       settings=SimulationSettings.for_vehicle(VEHICLE, simulation_steps=200, replanning_interval=1))
