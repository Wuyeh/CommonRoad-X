"""Generate a smooth alternative path from current pose and the route into the goal."""
import math
import numpy as np
from shapely import contains_xy

import guess


def initial_guess(sc, problem, car, n, dt, route, lateral=0.0):
    length = guess.arclength(route)
    start = np.asarray(problem.initial_state.position, float)
    s0, _ = guess.project(route, length, start)
    grid = np.arange(s0, length[-1], 0.1)
    xy = guess.interp(route, length, grid)
    inside = contains_xy(guess.goal_polygon(problem.goal), xy[:, 0], xy[:, 1])
    if not np.any(inside):
        raise ValueError("Lanelet reference path misses the goal")
    s1 = grid[np.flatnonzero(inside)[0]]
    # End well inside the goal where possible. SQP will independently choose its terminal point.
    end_s = min(s1 + 1.0, grid[np.flatnonzero(inside)[-1]])
    end = guess.interp(route, length, end_s)
    tangent = guess.interp(route, length, end_s + 0.25) - guess.interp(route, length, end_s - 0.25)
    tangent /= max(1e-8, np.linalg.norm(tangent))
    heading = float(problem.initial_state.orientation)
    start_tangent = np.array([math.cos(heading), math.sin(heading)])
    arm = np.linalg.norm(end - start) / 3.0
    handles = np.array([start, start + arm * start_tangent, end - arm * tangent, end])
    t = np.linspace(0, 1, 257)[:, None]
    curve = ((1-t)**3 * handles[0] + 3*t*(1-t)**2*handles[1]
             + 3*t*t*(1-t)*handles[2] + t**3*handles[3])
    direction = np.gradient(curve, axis=0)
    direction /= np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
    curve += 16*t*t*(1-t)**2*lateral*np.column_stack((-direction[:,1], direction[:,0]))
    # Seed with the curvature of this specific path and the observed starting steering.
    return guess.curve_guess(sc, problem, car, n, dt, curve)


def branch_guess(sc, problem, car, n, dt, index):
    """Build the path on one public lanelet sequence to a reachable terminal lanelet."""
    from commonroad_route_planner.route_planner import RoutePlanner
    from commonroad_route_planner.reference_path_planner import ReferencePathPlanner
    routes = sorted(RoutePlanner(sc.lanelet_network, problem).plan_routes(),key=lambda route: tuple(route.lanelet_ids))
    ref = ReferencePathPlanner(sc.lanelet_network, problem,[routes[index]]).plan_shortest_reference_path()
    points = np.asarray(ref.reference_path, float)
    keep = np.r_[True, np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-6]
    return guess.curve_guess(sc,problem,car,n,dt,points[keep])
