"""Traffic hypotheses from the current observation (current and earlier states only).

For every observed dynamic obstacle the planner considers
  - the framework's lane-following constant-speed forecast, and
  - a constant-acceleration forecast along the same lane when the obstacle's observed speed history shows a
    clear acceleration (estimated from its own earlier observed states), and
  - optionally (cfg follow_acc0 > 0) an accelerating forecast for obstacles without history.
Static obstacles stay where they are. Obstacles are approximated by three covering circles for the optimizer
and checked exactly (rectangles, commonroad_dc) for acceptance."""
import math
import numpy as np
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import CustomState
from commonroad.scenario.trajectory import Trajectory
from commonroad_clcs.pycrccosy import CurvilinearCoordinateSystem
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object
import commonroad_dc.pycrcc as pycrcc
from planner.common.prediction import _lane_reference


def _accel_estimate(obs, t, dt, m=5):
    s1 = obs.state_at_time(t)
    for back in range(min(m, t), 0, -1):
        s0 = obs.state_at_time(t - back)
        if s0 is not None and getattr(s0, 'velocity', None) is not None:
            return (float(s1.velocity) - float(s0.velocity)) / (back * dt)
    return None


def _along_lane(network, state, svals):
    """Positions and orientations at arclength offsets svals (>= 0) along the obstacle's lane, keeping its
    lateral offset (same construction as planner.common.prediction)."""
    svals = np.asarray(svals, float)
    th = float(state.orientation)
    if float(state.velocity) > 0:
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
                P = np.array(P)
                T = np.array(T)
                P[0] = state.position
                T[0] = th
                return P, T
            except Exception:
                pass
    u = np.array([math.cos(th), math.sin(th)])
    return np.asarray(state.position, float) + svals[:, None] * u, np.full(len(svals), th)


def hypotheses(sc, t, H, cfg):
    """List of dicts {id, kind, l, w, P (H+1,2), T (H+1)}; index k = time t + k."""
    dt = float(sc.dt)
    out = []
    k = np.arange(H + 1) * dt
    a_thr = float(cfg.get('acc_thr', 0.3))
    t_pers = float(cfg.get('acc_persist', 3.0))
    dv_cap = float(cfg.get('follow_dv', 8.0))
    a0 = float(cfg.get('follow_acc0', 0.0))
    for obs in sc.dynamic_obstacles:
        st = obs.state_at_time(t)
        if st is None:
            continue
        shp = obs.obstacle_shape
        l, w = (shp.length, shp.width) if isinstance(shp, Rectangle) else (4.5, 2.0)
        v0 = float(st.velocity)
        profiles = [('cv', v0 * k)]
        a = _accel_estimate(obs, t, dt)
        if a is None and a0 > 0:
            a = a0
        if a is not None and abs(a) > a_thr and v0 > 0:
            tau = np.minimum(k, t_pers)
            v = np.clip(v0 + a * tau, 0.0, v0 + dv_cap)
            s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
            profiles.append(('acc', s))
        for kind, s in profiles:
            P, T = _along_lane(sc.lanelet_network, st, s)
            out.append(dict(id=obs.obstacle_id, kind=kind, l=l, w=w, P=P, T=T))
    for obs in sc.static_obstacles:
        st = obs.initial_state
        shp = obs.obstacle_shape
        if not isinstance(shp, Rectangle):
            continue
        P = np.repeat(np.asarray(st.position, float)[None], H + 1, axis=0)
        T = np.full(H + 1, float(st.orientation))
        out.append(dict(id=obs.obstacle_id, kind='static', l=shp.length, w=shp.width, P=P, T=T))
    return out


def circles(l, w):
    """Offsets along the body and radius of three circles covering an l x w rectangle."""
    r = math.hypot(l / 6.0, w / 2.0)
    return np.array([-l / 3.0, 0.0, l / 3.0]), r


def obstacle_circles(hyps, N):
    """Per step k = 0..N: (M_k, 2) circle centers and (M_k,) radii over all hypotheses."""
    Cs, Rs = [], []
    for k in range(N + 1):
        cc, rr = [], []
        for h in hyps:
            kk = min(k, len(h['T']) - 1)
            off, r = circles(h['l'], h['w'])
            u = np.array([math.cos(h['T'][kk]), math.sin(h['T'][kk])])
            for o in off:
                cc.append(h['P'][kk] + o * u)
                rr.append(r)
        Cs.append(np.array(cc).reshape(-1, 2))
        Rs.append(np.array(rr))
    return Cs, Rs


def checker(hyps):
    """Exact (rectangle) time-variant collision checker over all non-static hypotheses; time steps are relative
    (1 = next step)."""
    cc = pycrcc.CollisionChecker()
    n = 0
    for h in hyps:
        if h['kind'] == 'static':
            continue
        sts = [CustomState(position=np.array(h['P'][k]), orientation=float(h['T'][k]), time_step=k)
               for k in range(1, len(h['T']))]
        if not sts:
            continue
        cc.add_collision_object(create_collision_object(
            TrajectoryPrediction(Trajectory(1, sts), Rectangle(h['l'], h['w']))))
        n += 1
    return cc, n
