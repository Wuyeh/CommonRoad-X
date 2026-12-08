"""Scenario geometry for the optimizer: official lane orientation, goal half-planes, road signed distance."""
import math
import numpy as np
import shapely
from shapely.geometry import Point
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad.common.solution import VehicleType
from planner.common.vendor.route_matcher import LaneletRouteMatcher
from commonroad_dc.costs.evaluation import SolutionProperties


class Road:
    def __init__(self, lanelet_network, margin=0.05):
        polys = [l.polygon.shapely_object.buffer(0) for l in lanelet_network.lanelets]
        self.region = shapely.union_all(polys).buffer(0)
        self.boundary = self.region.boundary
        self.margin = margin
        self.vertices = None

    def use_vertices(self):
        """boundary vertices of the drivable region (exterior and holes), for the vertex-outside-vehicle rows"""
        geoms = getattr(self.region, 'geoms', [self.region])
        V = []
        for g in geoms:
            V.append(np.asarray(g.exterior.coords)[:-1])
            for r in g.interiors:
                V.append(np.asarray(r.coords)[:-1])
        self.vertices = np.vstack(V)

    def sd(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        P = shapely.points(pts)
        dist = shapely.distance(self.boundary, P)
        inside = shapely.contains_xy(self.region, pts[:, 0], pts[:, 1])
        lines = shapely.shortest_line(self.boundary, P)
        c = shapely.get_coordinates(lines).reshape(-1, 2, 2)
        vec = c[:, 1] - c[:, 0]
        nv = np.linalg.norm(vec, axis=1)
        vec = np.where(nv[:, None] > 1e-12, vec / np.maximum(nv, 1e-12)[:, None], 0.0)
        sgn = np.where(inside, 1.0, -1.0)
        return sgn * dist, sgn[:, None] * vec


class LaneRef:
    """theta_ref(center) from the official route matcher (same code path as the SM1 evaluator)."""

    def __init__(self, scenario, vehicle_type=VehicleType.FORD_ESCORT, t0=0):
        self.scenario = scenario
        self.vt = vehicle_type
        self.t0 = t0
        self.last = None

    def __call__(self, C, th):
        states = [KSState(position=np.array(c), orientation=float(o), velocity=1.0, steering_angle=0.0,
                          time_step=self.t0 + i) for i, (c, o) in enumerate(zip(C, th))]
        matcher = LaneletRouteMatcher(self.scenario, self.vt)
        try:
            tr, _, _ = matcher.compute_curvilinear_coordinates(Trajectory(self.t0, states), required_properties=[])
        except Exception:
            # outside the matcher's projection domain: report a large heading error so the SQP step is rejected
            return np.asarray(th, float) - 1.0, np.zeros((len(C), 2))
        delta = np.array([s.delta_orientation for s in tr.state_list], float)
        ref = th - delta
        # gradient of ref w.r.t. the center: curvature times the tangent direction (finite differences along path)
        n = len(C)
        g = np.zeros((n, 2))
        if n >= 3:
            ds = np.linalg.norm(np.diff(C, axis=0), axis=1)
            dref = np.diff(np.unwrap(ref))
            kap = np.zeros(n)
            seg = np.where(ds > 1e-6, dref / np.maximum(ds, 1e-6), 0.0)
            kap[1:-1] = 0.5 * (seg[:-1] + seg[1:])
            kap[0] = seg[0]
            kap[-1] = seg[-1]
            kap = np.clip(kap, -0.5, 0.5)
            t = np.stack((np.cos(ref), np.sin(ref)), axis=-1)
            g = kap[:, None] * t
        self.last = (ref, g)
        return ref, g


def goal_halfplanes(goal, margin=0.01):
    """Convex goal shapes -> list of (outward normal, offset) with n.c <= offset - margin."""
    out = []
    for st in goal.state_list:
        if not hasattr(st, 'position'):
            continue
        shapes = getattr(st.position, 'shapes', [st.position])
        for shp in shapes:
            poly = shapely.geometry.Polygon(shp.vertices).buffer(0)
            hull = poly.convex_hull
            if hull.area - poly.area > 1e-6:
                poly = hull  # caller must check is_reached exactly
            v = np.array(poly.exterior.coords)[:-1]
            if shapely.geometry.LinearRing(v).is_ccw is False:
                v = v[::-1]
            hp = []
            for i in range(len(v)):
                p, q = v[i], v[(i + 1) % len(v)]
                e = q - p
                nrm = np.array([e[1], -e[0]])
                nn = np.linalg.norm(nrm)
                if nn < 1e-9:
                    continue
                nrm /= nn
                hp.append((nrm, float(nrm @ p) - margin))
            out.append(hp)
    return out


def goal_heading(goal):
    for st in goal.state_list:
        if hasattr(st, 'orientation') and st.orientation is not None:
            o = st.orientation
            return float(o.start), float(o.end)
    return None


def goal_time(goal):
    lo, hi = 0, 10 ** 9
    for st in goal.state_list:
        if hasattr(st, 'time_step'):
            lo, hi = int(st.time_step.start), int(st.time_step.end)
    return lo, hi
