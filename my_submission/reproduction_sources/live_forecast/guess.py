"""Initial guesses for the optimizer from the route planner's reference path."""
import math
import numpy as np
import shapely
import shapely.ops
from commonroad_route_planner.route_planner import RoutePlanner
from commonroad_route_planner.reference_path_planner import ReferencePathPlanner


def reference_path(scenario, problem):
    rp = RoutePlanner(scenario.lanelet_network, problem)
    routes = rp.plan_routes()
    ref = ReferencePathPlanner(scenario.lanelet_network, problem, routes).plan_shortest_reference_path()
    P = np.asarray(ref.reference_path, float)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    return P[keep]


def arclength(P):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def interp(P, S, s):
    s = np.clip(s, 0, S[-1])
    x = np.interp(s, S, P[:, 0])
    y = np.interp(s, S, P[:, 1])
    return np.stack((x, y), axis=-1)


def project(P, S, p):
    seg = np.diff(P, axis=0)
    L2 = np.maximum(np.sum(seg ** 2, axis=1), 1e-12)
    t = np.clip(np.sum((p - P[:-1]) * seg, axis=1) / L2, 0, 1)
    q = P[:-1] + t[:, None] * seg
    dd = np.linalg.norm(q - p, axis=1)
    i = int(np.argmin(dd))
    s = S[i] + t[i] * math.sqrt(L2[i])
    tang = seg[i] / math.sqrt(L2[i])
    nrm = np.array([-tang[1], tang[0]])
    return s, float((p - q[i]) @ nrm)


def goal_polygon(goal):
    shapes = []
    for st in goal.state_list:
        if hasattr(st, 'position'):
            for shp in getattr(st.position, 'shapes', [st.position]):
                shapes.append(shapely.geometry.Polygon(shp.vertices).buffer(0))
    return shapely.union_all(shapes)


def path_guess(scenario, problem, car, N, dt, lat_decay=25.0, extra=0.05, P=None):
    """z vector (tolopt layout) following the reference path with the initial lateral offset decaying."""
    if P is None:
        P = reference_path(scenario, problem)
    S = arclength(P)
    i0 = problem.initial_state
    c0 = np.asarray(i0.position, float)
    s0, d0 = project(P, S, c0)
    G = goal_polygon(problem.goal)
    ss = np.arange(s0, S[-1], 0.05)
    pts = interp(P, S, ss)
    inside = shapely.contains_xy(G, pts[:, 0], pts[:, 1])
    if not inside.any():
        raise ValueError('reference path does not reach the goal')
    sg = ss[int(np.argmax(inside))] + extra
    D = sg - s0
    v0 = float(i0.velocity)
    vbar = D / (N * dt)
    v = np.array([v0 + (vbar - v0) * min(1.0, k / 10) for k in range(N + 1)])
    s = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
    s *= D / s[-1]
    sk = s0 + s
    base = interp(P, S, sk)
    ahead = interp(P, S, sk + 0.5)
    tang = ahead - base
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.stack((-tang[:, 1], tang[:, 0]), axis=-1)
    blend = np.clip(1 - s / lat_decay, 0, 1)
    blend = blend ** 2 * (3 - 2 * blend)
    C = base + (d0 * blend)[:, None] * nrm
    C[0] = c0
    th = np.unwrap(np.arctan2(np.gradient(C[:, 1]), np.gradient(C[:, 0])))
    th = th - th[0] + i0.orientation
    th[0] = i0.orientation
    rear = C - car.b * np.stack((np.cos(th), np.sin(th)), axis=-1)
    z = np.zeros(5 * (N + 1) + N)
    for k in range(N + 1):
        z[5 * k:5 * k + 5] = [rear[k, 0], rear[k, 1], th[k], v[k], 0.0]
    return z, dict(D=D, s0=s0, d0=d0)


def line_guess(scenario, problem, car, N, dt, inset=0.05):
    """Straight line from the current center to the nearest goal point (moved inside by `inset`)."""
    i0 = problem.initial_state
    c0 = np.asarray(i0.position, float)
    G = goal_polygon(problem.goal)
    Gi = G.buffer(-inset)
    if Gi.is_empty:
        Gi = G
    q = shapely.ops.nearest_points(Gi, shapely.geometry.Point(c0))[0]
    tgt = np.array([q.x, q.y])
    D = float(np.linalg.norm(tgt - c0))
    phi = math.atan2(tgt[1] - c0[1], tgt[0] - c0[0])
    v0 = float(i0.velocity)
    vbar = D / (N * dt)
    v = np.array([v0 + (vbar - v0) * min(1.0, k / 10) for k in range(N + 1)])
    s = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
    s *= D / s[-1]
    th0 = float(i0.orientation)
    dphi = math.atan2(math.sin(phi - th0), math.cos(phi - th0))
    th = np.array([th0 + dphi * min(1.0, k / 3) for k in range(N + 1)])
    C = c0 + s[:, None] * np.array([math.cos(phi), math.sin(phi)])
    rear = C - car.b * np.stack((np.cos(th), np.sin(th)), axis=-1)
    z = np.zeros(5 * (N + 1) + N)
    for k in range(N + 1):
        z[5 * k:5 * k + 5] = [rear[k, 0], rear[k, 1], th[k], v[k], 0.0]
    return z, dict(D=D, phi=phi, dphi=dphi)


def curve_guess(scenario, problem, car, N, dt, path):
    """Initialize steering from the online reference path's change of heading."""
    z, info = path_guess(scenario, problem, car, N, dt, P=path)
    states = z[:5 * (N + 1)].reshape(N + 1, 5)
    heading = states[:, 2]
    speed = states[:, 3]
    distance = np.maximum(0.5 * dt * (speed[:-1] + speed[1:]), 1e-3)
    desired = np.arctan(car.lwb * np.diff(heading) / distance)
    desired = np.clip(desired, -0.95 * car.dmax, 0.95 * car.dmax)
    delta = states[:, 4]
    delta[0] = float(getattr(problem.initial_state, 'steering_angle', 0.0) or 0.0)
    for k in range(N):
        change = np.clip(desired[k] - delta[k], -car.wmax * dt, car.wmax * dt)
        delta[k + 1] = delta[k] + change
    z[5 * (N + 1):] = np.diff(delta) / dt
    return z, info
