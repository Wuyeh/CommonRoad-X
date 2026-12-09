"""Select a maneuver using only the map and vehicles in the current SUMO observation."""
import math

import numpy as np
import shapely
from shapely.ops import nearest_points
from commonroad.common.solution import VehicleModel, VehicleType
from planner.spec import PlannerSpec
from simulation.simulations import SimulationSettings

import guess
from fork_planner import ForkPlanner, leading_vehicle
from geometry_planner import GeometryPlanner


def fork_before_goal(network, position, forward, goal_progress):
    """Follow the current aligned lane until the first junction or the goal station."""
    for lane_id in network.find_lanelet_by_position([position])[0]:
        lane = network.find_lanelet_by_id(lane_id)
        vertices = lane.center_vertices
        nearest = np.argmin(np.sum((vertices[:-1] - position)**2, axis=1))
        direction = vertices[nearest+1] - vertices[nearest]
        if direction @ forward <= 0.75*np.linalg.norm(direction):
            continue
        visited = set()
        while lane.lanelet_id not in visited:
            visited.add(lane.lanelet_id)
            end = (lane.center_vertices[-1] - position) @ forward
            if end >= goal_progress:
                break
            if len(lane.successor) > 1 and end > 0:
                return True
            if len(lane.successor) != 1:
                break
            lane = network.find_lanelet_by_id(lane.successor[0])
    return False


class UrbanPlanner:
    def plan(self, scenario, problem):
        start = problem.initial_state
        start_point = shapely.Point(start.position)
        target = guess.goal_polygon(problem.goal)
        entry = nearest_points(start_point, target)[1]
        displacement = np.asarray(entry.coords[0]) - start.position
        forward = np.array([math.cos(start.orientation), math.sin(start.orientation)])
        left = np.array([-forward[1], forward[0]])
        lateral = abs(float(displacement @ left))
        distance = np.linalg.norm(displacement)
        lead = leading_vehicle(scenario, start)
        if (lead is not None and start.velocity > 15.0 and lead[0] < 1.5*start.velocity
                and lead[1].velocity > 15.0 and distance > 30.0 and lateral < 1.6
                and fork_before_goal(scenario.lanelet_network, start.position, forward, displacement @ forward)):
            return ForkPlanner().plan(scenario, problem)
        near = []
        for obstacle in scenario.dynamic_obstacles:
            state = obstacle.state_at_time(start.time_step)
            if state is not None and np.linalg.norm(state.position-start.position) < 25.0:
                near.append(state)
        turns_in_traffic = lateral > .4*distance and len(near) >= 4
        return GeometryPlanner(follow_lanes=turns_in_traffic).plan(scenario, problem)


def create_planner():
    vehicle = VehicleType.BMW_320i
    return PlannerSpec(UrbanPlanner(), vehicle_type=vehicle, vehicle_model=VehicleModel.KS,
                       settings=SimulationSettings.for_vehicle(vehicle, simulation_steps=200, replanning_interval=200))
