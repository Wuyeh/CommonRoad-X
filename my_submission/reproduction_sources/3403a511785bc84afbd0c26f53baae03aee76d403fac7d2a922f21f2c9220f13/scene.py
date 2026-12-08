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
    """Reference heading and local Cartesian derivative of the official road projection."""

    def __init__(self, scenario, vehicle_type=VehicleType.BMW_320i, t0=0):
        self.matcher = LaneletRouteMatcher(scenario, vehicle_type)
        self.t0 = t0
        self.last_inputs = None
        self.last_match = None

    def _match(self, centers, heading, speed, steering):
        states = [KSState(position=np.asarray(c, float), orientation=float(h), velocity=float(v),
                          steering_angle=float(d), time_step=self.t0 + i)
                  for i, (c, h, v, d) in enumerate(zip(centers, heading, speed, steering))]
        transformed, lanes, _ = self.matcher.compute_curvilinear_coordinates(
            Trajectory(self.t0, states), required_properties=[])
        delta = np.array([s.delta_orientation for s in transformed.state_list])
        lateral = np.array([s.lat_position for s in transformed.state_list])
        return heading - delta, lateral, tuple(lanes)

    def __call__(self, centers, heading, speed, steering, gradient=False):
        values = (centers, heading, speed, steering)
        if self.last_inputs is None or any(not np.array_equal(a,b) for a,b in zip(values, self.last_inputs)):
            try:
                self.last_match = self._match(*values)
            except Exception:
                self.last_match = None
            self.last_inputs = tuple(x.copy() for x in values)
        if self.last_match is None:
            return heading - 1.0, np.zeros_like(centers)
        ref, lateral, lanes = self.last_match
        if not gradient:
            return ref, None
        tangent = np.column_stack((np.cos(ref), np.sin(ref)))
        # Retain the previous local estimate if a coordinate branch changes on either probe.
        distance = np.maximum(np.linalg.norm(np.diff(centers, axis=0), axis=1), 1e-6)
        segments = np.diff(np.unwrap(ref)) / distance
        slope = np.clip(np.r_[segments[0], (segments[:-1]+segments[1:])/2, segments[-1]], -0.5, 0.5)
        step = 0.001  # metres along the current matched tangent; headings and inputs remain fixed
        try:
            plus, lat_plus, lanes_plus = self._match(centers + step*tangent, heading, speed, steering)
            minus, lat_minus, lanes_minus = self._match(centers - step*tangent, heading, speed, steering)
        except Exception:
            return ref, slope[:, None] * tangent
        if lanes != lanes_plus or lanes != lanes_minus:
            return ref, slope[:, None] * tangent
        plus_delta = plus - ref
        minus_delta = ref - minus
        forward = np.arctan2(np.sin(plus_delta), np.cos(plus_delta)) / step
        backward = np.arctan2(np.sin(minus_delta), np.cos(minus_delta)) / step
        central = 0.5 * (forward + backward)
        # A discontinuous projection can switch local coordinate systems even when the
        # whole trajectory's lane sequence is unchanged. Check each sample separately.
        smooth = ((np.abs(lat_plus-lateral) < 5*step) & (np.abs(lat_minus-lateral) < 5*step)
                  & (np.maximum(np.abs(forward), np.abs(backward)) <= 0.5)
                  & (np.abs(forward-backward) <= 0.05 + 0.25*np.abs(central)))
        slope = np.where(smooth, central, slope)
        return ref, slope[:, None] * tangent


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
