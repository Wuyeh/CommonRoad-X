"""Traffic forecasts from the states observed in the current run only (no stored traffic data).

Every observed vehicle is classified from its own measured speed history:
  still  - standing; predicted to stay where it is,
  brake  - clearly decelerating; predicted to keep that deceleration until it stands, then stay,
  move   - otherwise; predicted to follow its lane (framework lane reference) with its measured speed and, for a
           limited time, its measured acceleration,
  yield  - a moving or braking vehicle whose lane path leads into the ego's route lanes, or into the area the ego
           covers during the next `near` steps: the simulated traffic gives way to a vehicle that is already on
           its conflicting lane, so it is predicted to advance only up to that edge and wait there. If its
           measured speed no longer allows it to stop in front of the edge it is predicted as moving instead.
           Vehicles driving ahead of the ego in its direction are never treated this way.
  wait   - a standing vehicle in front of the ego's route lanes may pull up to their edge at any time; it is
           covered by one rectangle from where it stands to that edge.
Standing, braking, waiting and yielding vehicles constrain the whole remaining plan; moving vehicles only the
next `near` steps, because their later behaviour is re-observed before it matters. Vehicles are oriented
rectangles; the optimizer gets linearized separating-axis constraints, acceptance uses exact rectangle tests."""
import math
import numpy as np
import shapely
from commonroad.geometry.shape import Rectangle
from commonroad_clcs.pycrccosy import CurvilinearCoordinateSystem
from planner.common.prediction import _lane_reference

SETTINGS = dict(still_speed=0.05, brake_accel=-1.0, accel_time=1.0, speed_gain=4.0, near=10,
                margin_still=0.10, margin_move=0.15, margin_growth=0.01, check_ratio=0.5,
                yield_rule=True, yield_decel=4.5, yield_buffer=0.05, yield_depth=0.0, wait_depth=0.0, advance_reach=15.0,
                leader_angle=30.0, priority_tau=0.0, priority_decel=4.5, leader_full=False)


def record(sc, t, tracks):
    """Append the states observed up to step t (time order, nothing beyond now)."""
    for obs in sc.dynamic_obstacles:
        track = tracks.setdefault(obs.obstacle_id, [])
        begin = max(0, t - 5) if not track else track[-1][0] + 1
        for k in range(begin, t + 1):
            st = obs.state_at_time(k)
            if st is not None:
                track.append((k, np.array(st.position, float), float(st.orientation), float(st.velocity)))
        del track[:-8]


def _measured_accel(track, dt):
    """Least-squares slope of the measured speed over the last (up to) five consecutive samples."""
    pts = [track[-1]]
    for sample in reversed(track[:-1]):
        if sample[0] != pts[-1][0] - 1 or len(pts) == 5:
            break
        pts.append(sample)
    if len(pts) < 2:
        return None
    ts = np.array([p[0] for p in pts], float) * dt
    vs = np.array([p[3] for p in pts], float)
    return float(np.polyfit(ts, vs, 1)[0])


def _along_lane(network, state, svals):
    """Positions and headings at arclength offsets svals along the vehicle's lane, keeping its lateral offset."""
    svals = np.asarray(svals, float)
    th = float(state.orientation)
    if float(state.velocity) > 0 and svals[-1] > 1e-9:
        ref = _lane_reference(network, state, float(max(svals[-1], 1.0)) + 2.0)
        if ref is not None:
            try:
                frame = CurvilinearCoordinateSystem(ref)
                lon, lat = frame.convert_to_curvilinear_coords(0.0, 0.0)
                P, T = [], []
                for s in svals:
                    P.append(np.asarray(frame.convert_to_cartesian_coords(lon + s, lat)) + state.position)
                    tg = frame.tangent(lon + s)
                    T.append(math.atan2(tg[1], tg[0]))
                P, T = np.array(P), np.array(T)
                P[0], T[0] = state.position, th
                return P, T
            except Exception:
                pass
    u = np.array([math.cos(th), math.sin(th)])
    return np.asarray(state.position, float) + svals[:, None] * u, np.full(len(svals), th)


def route_lanes(network, lanelet_ids, depth=0.0):
    """Area of the ego's route lanelets, shrunk by `depth` (how far waiting traffic may reach into them)."""
    area = shapely.union_all([shapely.geometry.Polygon(network.find_lanelet_by_id(i).polygon.vertices).buffer(0)
                              for i in lanelet_ids])
    return area.buffer(-depth) if depth > 0 else area


def _box(p, th, l, w):
    e = np.array([math.cos(th), math.sin(th)])
    n = np.array([-e[1], e[0]])
    return shapely.geometry.Polygon([p + a * e * l / 2 + b * n * w / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def _yield_distance(network, st, l, w, lanes, reach):
    """Travel along the vehicle's lane path until its rectangle first touches the ego's route lanes, or None
    (already on them, or not reached within `reach` metres)."""
    if _box(np.asarray(st.position, float), float(st.orientation), l, w).intersects(lanes):
        return None
    svals = np.arange(0.0, reach + 0.1, 0.1)
    P, T = _along_lane(network, st, svals)
    for s, p, th in zip(svals[1:], P[1:], T[1:]):
        if _box(p, th, l, w).intersects(lanes):
            return float(s) - 0.1
    return None


def _swept(states, car_l, car_w, pad):
    """Area covered by the ego over the given plan states, padded."""
    return shapely.union_all([_box(np.asarray(s.position, float), float(s.orientation), car_l + 2 * pad, car_w + 2 * pad)
                              for s in states])


def predict(sc, t, horizon, tracks, cfg, lanes=None, ego=None, car=None, inner=None, pull=None, pose=None):
    """List of dicts {id, kind, l, w, P (H+1,2), T (H+1), margin (H+1), steps}; index k = time t + k.
    lanes: area of the ego's route lanelets; inner / pull: the same shrunk by yield_depth / wait_depth (traffic
    that gives way stops a little inside the lanelet edge); ego: the ego's plan states from now on (None before the first plan)."""
    par = dict(SETTINGS)
    par.update(cfg.get('forecast', {}))
    dt = float(sc.dt)
    ts = np.arange(horizon + 1) * dt
    network = sc.lanelet_network
    near_area = None
    if ego is not None and len(ego) > 1 and car is not None:
        near_area = _swept(ego[:int(par['near']) + 1], car.l, car.w, par['margin_still'] + par['yield_buffer'])
        ego_dir = np.array([math.cos(ego[0].orientation), math.sin(ego[0].orientation)])
    out = []
    for obs in sc.dynamic_obstacles:
        st = obs.state_at_time(t)
        shape = obs.obstacle_shape
        if st is None or not isinstance(shape, Rectangle):
            continue
        l, w = float(shape.length), float(shape.width)
        track = tracks.get(obs.obstacle_id) or []
        v = float(st.velocity)
        a = _measured_accel(track, dt) if track else None
        pos = np.asarray(st.position, float)
        rec = dict(id=int(obs.obstacle_id), l=l, w=w, v=v, a=a)
        if v <= par['still_speed'] and (a is None or a > par['brake_accel']):
            kind, speeds, steps = 'still', np.zeros(horizon + 1), horizon
        elif a is not None and a <= par['brake_accel']:
            kind, speeds, steps = 'brake', np.maximum(0.0, v + a * ts), horizon
        else:
            acc = 0.0 if a is None else float(np.clip(a, -9.0, 3.5))
            speeds = np.clip(v + acc * np.minimum(ts, par['accel_time']), 0.0, v + par['speed_gain'])
            kind, steps = 'move', min(horizon, int(par['near']))
        travel = np.r_[0.0, np.cumsum(dt * (speeds[1:] + speeds[:-1]) / 2)]
        limit = None
        if par['yield_rule'] and lanes is not None:
            if kind == 'still':
                # a standing vehicle in front of the ego's route lanes may pull up to their edge at any time:
                # one rectangle from where it stands to that edge
                st1 = st.translate_rotate(np.zeros(2), 0.0)
                st1.velocity = 1.0
                advance = _yield_distance(network, st1, l, w, lanes if pull is None else pull, par['advance_reach'])
                if advance is not None and advance > 0.05:
                    u = np.array([math.cos(st.orientation), math.sin(st.orientation)])
                    rec.update(kind='wait', l=l + advance, P=np.repeat((pos + 0.5 * advance * u)[None], horizon + 1, 0),
                               T=np.full(horizon + 1, float(st.orientation)), steps=horizon,
                               margin=np.full(horizon + 1, par['margin_still']))
                    out.append(rec)
                    continue
            else:
                stops = v * v / (2.0 * par['yield_decel'])
                reach = float(travel[-1]) + 1.0
                limit = _yield_distance(network, st, l, w, lanes if inner is None else inner, reach)
                if near_area is not None:
                    # traffic also gives way to where the ego is about to be, unless it drives ahead of the ego
                    rel = pos - np.asarray(ego[0].position, float)
                    other_dir = np.array([math.cos(st.orientation), math.sin(st.orientation)])
                    leader = rel @ ego_dir > 0 and other_dir @ ego_dir > math.cos(math.radians(par['leader_angle']))
                    if not leader:
                        close = _yield_distance(network, st, l, w, near_area, reach)
                        if close is not None:
                            limit = close if limit is None else min(limit, close)
                can_stop = limit is not None and stops <= limit + 0.05
                if limit is not None and par['priority_tau'] > 0 and pose is not None:
                    # right before left: a vehicle that approaches from the ego's right on a crossing course has
                    # the right of way. It is expected to stop at the edge only while its speed still allows that
                    # with a reaction time and a comfortable deceleration (safe-speed rule); otherwise it goes
                    # through and the ego has to give way.
                    heading = np.array([math.cos(float(pose[1])), math.sin(float(pose[1]))])
                    rel = pos - np.asarray(pose[0], float)
                    course = np.array([math.cos(st.orientation), math.sin(st.orientation)])
                    crossing = course @ heading < math.cos(math.radians(par['leader_angle']))
                    if rel @ heading > 0 and heading[0] * rel[1] - heading[1] * rel[0] < 0 and crossing:
                        b, tau = par['priority_decel'], par['priority_tau']
                        can_stop = v <= -b * tau + math.sqrt(b * b * tau * tau + 2.0 * b * max(limit, 0.0)) + 1e-9
                        rec['priority'] = True
                if can_stop:
                    kind, steps = 'yield', horizon
                    travel = np.minimum(travel, limit)
        if par['leader_full'] and kind == 'move' and near_area is not None:
            # a vehicle driving ahead of the ego in its direction decides when the ego can reach the goal:
            # its forecast constrains the whole remaining plan, not only the next steps
            rel = pos - np.asarray(ego[0].position, float)
            other_dir = np.array([math.cos(st.orientation), math.sin(st.orientation)])
            if rel @ ego_dir > 0 and other_dir @ ego_dir > math.cos(math.radians(par['leader_angle'])):
                steps = horizon
        P, T = _along_lane(network, st, travel)
        calm = kind in ('still', 'yield')
        margin = (par['margin_still'] if calm else par['margin_move']) + (0.0 if calm else par['margin_growth']) * np.arange(horizon + 1)
        rec.update(kind=kind, P=P, T=T, margin=margin, steps=int(steps))
        out.append(rec)
    return out


def _axes_gap(center, heading, car_l, car_w, box, k):
    """Largest separating-axis gap between the ego rectangle and a predicted rectangle at step k."""
    delta = center - box['P'][k]
    e = np.array([math.cos(heading), math.sin(heading)])
    f = np.array([-e[1], e[0]])
    a = np.array([math.cos(box['T'][k]), math.sin(box['T'][k])])
    b = np.array([-a[1], a[0]])
    axes = np.stack((e, f, a, b))
    axes = axes * np.where(axes @ delta < 0, -1.0, 1.0)[:, None]
    gap = axes @ delta - 0.5 * (car_l * np.abs(axes @ e) + car_w * np.abs(axes @ f)
                                + box['l'] * np.abs(axes @ a) + box['w'] * np.abs(axes @ b))
    best = int(np.argmax(gap))
    return float(gap[best]), best, axes[best], delta, e, f, a, b


def linear_separations(pb, z):
    """(slack, row) per near predicted rectangle and step: linearized separating-axis constraint row . z >= ...,
    slack = current gap minus the required margin. Used by tolopt.build_qp / exact_violation."""
    import tolopt
    centers = tolopt.centers(pb, z)
    heading = z[2:5 * (pb.N + 1):5]
    for box in pb.predicted_boxes:
        last = min(pb.N, box['steps'], len(box['P']) - 1)
        reach = 0.5 * (pb.car.l + box['l'] + pb.car.w + box['w']) + 1.5
        for k in range(1, last + 1):
            if np.linalg.norm(centers[k] - box['P'][k]) > reach:
                continue
            gap, best, n, delta, e, f, a, b = _axes_gap(centers[k], heading[k], pb.car.l, pb.car.w, box, k)
            slack = gap - float(box['margin'][k])
            if slack > 1.0:
                continue
            if best < 2:  # axis fixed to the ego body: it turns with the ego heading
                dn = np.array([-n[1], n[0]])
                angular = (dn @ delta + n @ (pb.car.b * f)
                           - 0.5 * (box['l'] * np.sign(n @ a) * (dn @ a) + box['w'] * np.sign(n @ b) * (dn @ b)))
            else:  # axis fixed to the other vehicle
                angular = n @ (pb.car.b * f) - 0.5 * (pb.car.l * np.sign(n @ e) * (n @ f) - pb.car.w * np.sign(n @ f) * (n @ e))
            yield slack, {5 * k: float(n[0]), 5 * k + 1: float(n[1]), 5 * k + 2: float(angular)}


def worst_gap(states, boxes, car_l, car_w, ratio=1.0):
    """Smallest (gap - ratio * margin) of the plan (states[0] = now) against the forecast: (value, id, step, kind)."""
    worst = None
    for box in boxes:
        last = min(len(states) - 1, box['steps'], len(box['P']) - 1)
        for k in range(1, last + 1):
            s = states[k]
            gap = _axes_gap(np.asarray(s.position, float), float(s.orientation), car_l, car_w, box, k)[0]
            rec = (gap - ratio * float(box['margin'][k]), box['id'], k, box['kind'])
            if worst is None or rec < worst:
                worst = rec
    return worst
