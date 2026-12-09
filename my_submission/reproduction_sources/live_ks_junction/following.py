"""Follow the observed lane route and regulate speed from currently visible traffic."""
import json
import math

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d

from commonroad.common.solution import VehicleType
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics
from commonroad_route_planner.route_planner import RoutePlanner
from commonroad_route_planner.reference_path_planner import ReferencePathPlanner


VEHICLE = VehicleType.BMW_320i


def direction(angle):
    return np.array([math.cos(angle), math.sin(angle)])


class ReferenceRoute:
    def __init__(self, scenario, problem, car):
        routes = RoutePlanner(scenario.lanelet_network, problem).plan_routes()
        reference = ReferencePathPlanner(scenario.lanelet_network, problem, routes).plan_shortest_reference_path()
        vertices = np.asarray(reference.reference_path)
        vertices = vertices[np.r_[True, np.linalg.norm(np.diff(vertices, axis=0), axis=1) > 1e-6]]
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
        self.arc = np.linspace(0., arc[-1], int(math.ceil(arc[-1] / .4)) + 1)
        self.points = np.column_stack([np.interp(self.arc, arc, values) for values in vertices.T])
        spacing = self.arc[1]
        start = int(np.argmin(np.linalg.norm(self.points - problem.initial_state.position, axis=1)))
        goal_position = problem.goal.state_list[0].position.center
        finish = int(np.argmin(np.linalg.norm(self.points - goal_position, axis=1)))
        road = shapely.union_all([lane.polygon.shapely_object for lane in scenario.lanelet_network.lanelets])
        shapely.prepare(road)
        section = slice(start, min(len(self.points), finish + 8))
        for width in (12., 9., 7., 5., 3., 1.5):
            curve = gaussian_filter1d(self.points, width / spacing, axis=0, mode='nearest')
            tangent = np.gradient(curve, axis=0)[section]
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
            normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
            corners = np.stack([curve[section] + a * tangent * (car.l / 2 + .12) + b * normal * (car.w / 2 + .12)
                                for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))], axis=1)
            drift = np.linalg.norm(curve[[start, finish]] - self.points[[start, finish]], axis=1)
            if max(drift) < .3 and np.all(shapely.covers(road, shapely.polygons(corners))):
                self.points = curve
                break
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        tangent = np.gradient(self.points, axis=0)
        angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        self.heading = gaussian_filter1d(angle, 1.0 / spacing, mode='nearest')
        self.curvature = np.gradient(self.heading, self.arc)
        self.segments = np.diff(self.points, axis=0)
        self.segment_lengths = np.linalg.norm(self.segments, axis=1)
        self.goal, _ = self.station(goal_position)

    def station(self, point):
        delta = np.asarray(point) - self.points[:-1]
        fractions = np.clip(np.sum(delta * self.segments, axis=1) / self.segment_lengths**2, 0., 1.)
        offsets = delta - fractions[:, None] * self.segments
        index = int(np.argmin(np.sum(offsets**2, axis=1)))
        return (self.arc[index] + fractions[index] * (self.arc[index + 1] - self.arc[index]),
                np.linalg.norm(offsets[index]))

    def point(self, station):
        return np.array([np.interp(station, self.arc, coord) for coord in self.points.T])

    def bend_acceleration(self, station, speed):
        ahead = np.arange(1., max(3., min(90., self.goal + 2. - station)), 1.)
        curvature = np.abs(np.interp(station + ahead, self.arc, self.curvature))
        corner_speed_sq = 5.2 / np.maximum(curvature, 1e-5)
        return float(np.min((corner_speed_sq - speed**2) / (2. * ahead)))


class JunctionPlanner:
    def __init__(self):
        self.dynamics = VehicleDynamics.KS(VEHICLE)
        self.route = None
        self.inputs = []
        self.x = None

    def traffic_acceleration(self, scenario, state, station):
        speed = state.velocity
        car = self.dynamics.parameters
        limit = math.inf
        for obstacle in scenario.dynamic_obstacles:
            observed = obstacle.state_at_time(state.time_step)
            if observed is None:
                continue
            forward = direction(observed.orientation)
            other, lateral = self.route.station(observed.position)
            gap = other - station
            length = getattr(obstacle.obstacle_shape, 'length', 2.)
            width = getattr(obstacle.obstacle_shape, 'width', 1.)
            alignment = forward @ direction(np.interp(other, self.route.arc, self.route.heading))
            if gap > 0 and lateral < (width + car.w) / 2 + .3 and alignment > .50:
                clearance = gap - (length + car.l) / 2
                lead_speed = max(0., observed.velocity * alignment)
                lead_acc = float(np.clip(self.route.bend_acceleration(other, lead_speed), -4.5, 0.))
                prev = obstacle.state_at_time(state.time_step - 1) if state.time_step else None
                if prev is not None:
                    lead_acc = min(lead_acc, max(-5., (observed.velocity - prev.velocity) / scenario.dt))
                times = np.arange(.5, 4.1, .5)
                brake_time = np.minimum(times, lead_speed / max(1e-6, -lead_acc))
                advance = lead_speed * brake_time + .5 * lead_acc * brake_time**2
                headway = .8
                follow = (clearance + advance - speed * times - 1.8 - headway * speed) / (
                    .5 * times**2 + headway * times)
                limit = min(limit, float(np.min(follow)))
                continue
            if abs(alignment) > .75 or observed.velocity < .7:
                continue
            for lead_time in (.5, 1., 1.5, 2., 2.5):
                projected, side = self.route.station(observed.position + forward * observed.velocity * lead_time)
                crossing = projected - station
                if (side < (length + car.w) / 2 and crossing > 0
                        and abs(crossing - speed * lead_time) < (length + car.l) / 2 + 1.):
                    distance = max(.25, crossing - (length + car.l) / 2 - 1.5)
                    limit = min(limit, -speed**2 / (2 * distance))
        return limit

    def plan(self, scenario, problem):
        now = problem.initial_state
        dt = float(scenario.dt)
        car = self.dynamics.parameters
        if self.route is None:
            self.route = ReferenceRoute(scenario, problem, car)
        if self.x is None:
            initial = KSState(time_step=now.time_step, position=now.position, orientation=now.orientation,
                              velocity=now.velocity, steering_angle=float(getattr(now, 'steering_angle', 0.) or 0.))
            self.x, _ = self.dynamics.state_to_array(initial)

        x = self.x
        station, _ = self.route.station(now.position)
        rear, _ = self.route.station(x[:2])
        target = self.route.point(rear + np.clip(2.5 + .4 * now.velocity, 4., 9.))
        offset = target - x[:2]
        local_y = offset @ direction(x[4] + math.pi / 2)
        curvature = 2 * local_y / max(.1, offset @ offset)
        steering = math.atan((car.a + car.b) * curvature)
        rate = float(np.clip((steering - x[2]) / .27, car.steering.v_min, car.steering.v_max))

        deadline = float(problem.goal.state_list[0].time_step.end)
        time_left = max(1., (deadline - now.time_step) * dt - 1.)
        required = max(0., 2. * (self.route.goal - station - now.velocity * time_left) / time_left**2)
        acc = min(required, self.route.bend_acceleration(station, now.velocity),
                  self.traffic_acceleration(scenario, now, station))
        lateral = now.velocity**2 * math.tan(x[2]) / (car.a + car.b)
        available = math.sqrt(max(.01, (.98 * car.longitudinal.a_max)**2 - lateral**2))
        acc = float(np.clip(acc, max(-7.0, -available, -now.velocity / dt), min(2.1, available)))
        control = np.array([rate, acc])
        self.x = self.dynamics.forward_simulation(x, control, dt, throw=True)
        state = self.dynamics.array_to_state(self.x, now.time_step + 1)
        state.orientation = math.atan2(math.sin(state.orientation), math.cos(state.orientation))
        self.inputs.append(control.tolist())
        if problem.goal.is_reached(state):
            print('APPLIED_KS_INPUTS ' + json.dumps(self.inputs, separators=(',', ':')), flush=True)
        return Trajectory(state.time_step, [state])
