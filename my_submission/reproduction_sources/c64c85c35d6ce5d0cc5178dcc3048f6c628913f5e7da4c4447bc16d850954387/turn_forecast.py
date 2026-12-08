"""Short-horizon forecasts using only states observed during this run."""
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


def update_tracks(sc,t,tracks):
    """Retain geometry observed in this drive, in time order; never read beyond now."""
    for obs in sc.dynamic_obstacles:
        track = tracks.setdefault(obs.obstacle_id,[])
        begin = max(0,t-5) if not track else track[-1][0]+1
        for k in range(begin,t+1):
            st = obs.state_at_time(k)
            if st is not None:
                track.append((k,np.array(st.position,float),float(st.orientation)))


def previous_turn(tracks,actor,t,position,heading,travel):
    """Infer a short turning path where an already-observed leader took this same approach."""
    best = None
    for other,track in tracks.items():
        if other == actor or len(track)<5:
            continue
        xy = np.array([s[1] for s in track])
        angles = np.unwrap([s[2] for s in track])
        lengths = np.linalg.norm(np.diff(xy,axis=0),axis=1)
        arc = np.r_[0,np.cumsum(lengths)]
        for j,length in enumerate(lengths):
            if length<0.05 or track[j+1][0]!=track[j][0]+1:
                continue
            segment = xy[j+1]-xy[j]
            frac = np.clip((position-xy[j])@segment/(length*length),0.,1.)
            foot = xy[j]+frac*segment
            side = np.linalg.norm(position-foot)
            if side>0.42:
                continue
            at = arc[j]+frac*length
            if at+travel[-1] > arc[-1]:
                continue
            angle = angles[j]+frac*(angles[j+1]-angles[j])
            angle_diff = math.remainder(heading-angle,2*math.pi)
            if abs(angle_diff)>0.2:
                continue
            query = at+travel
            tangent = np.interp(query,arc,angles)
            if abs(tangent[-1]-tangent[0])<0.15:
                continue
            points = np.column_stack([np.interp(query,arc,xy[:,col]) for col in (0,1)])
            score = side+0.5*abs(angle_diff)
            if best is None or score<best[0]:
                best = (score,points+position-points[0],tangent+angle_diff,other)
    return best


def live_forecast(sc, t, horizon, history, tracks):
    """Sample each observed actor once per planning call and propagate its measured motion."""
    dt = float(sc.dt)
    ts = np.arange(horizon + 1) * dt
    update_tracks(sc,t,tracks)
    forecasts = []
    for obs in sc.dynamic_obstacles:
        current = obs.state_at_time(t)
        if current is None:
            continue
        actor = obs.obstacle_id
        xy = np.asarray(current.position, float)
        v = float(current.velocity)
        th = float(current.orientation)
        samples = history.setdefault(actor, [])
        if samples and samples[-1][0] == t:
            samples.pop()
        samples.append((t, xy.copy(), th, v))
        del samples[:-3]
        accel = 0.0
        yaw = None
        if len(samples) > 1:
            prev_t, prev_xy, prev_th, prev_v = samples[-2]
            elapsed = (t - prev_t) * dt
            if 0 < elapsed <= 0.6:
                dv = (v - prev_v) / elapsed
                measured_speed = np.linalg.norm(xy - prev_xy) / elapsed
                if abs(measured_speed - (v + prev_v) / 2) < 3.0:
                    if len(samples) == 3:
                        ot, _, _, ov = samples[0]
                        before = (prev_v - ov) / ((prev_t - ot) * dt)
                        if before * dv > 0:
                            dv = 0.75 * dv + 0.25 * before
                        elif abs(dv) < 1.0:
                            dv = 0.0
                    if abs(dv) >= 0.3:
                        accel = float(np.clip(dv, -9.0, 3.5))
                    if min(v, prev_v) > 1.0:
                        yaw = float(np.clip(math.remainder(th - prev_th, 2 * math.pi) / elapsed, -1.0, 1.0))
        speeds = np.maximum(0.0, v + accel * np.minimum(ts, 0.65))
        travel = np.r_[0.0, np.cumsum(dt * (speeds[1:] + speeds[:-1]) / 2)]
        P, T = _along_lane(sc.lanelet_network, current, travel)
        if yaw is not None:
            # Allow the most recent turn and heading to influence the first half-second.
            # Blend relative lane curvature, which avoids a heading jump on lane changes.
            lane_yaw = np.diff(np.unwrap(T), prepend=T[0])
            if len(T) > 1:
                lane_yaw[1] = lane_yaw[2] if len(T) > 2 else yaw * dt
            confidence = 0.7 * np.exp(-ts[1:] / 0.45)
            delta = confidence * np.where(speeds[1:] > 0.2, yaw * dt, 0.0) + (1 - confidence) * lane_yaw[1:]
            T = np.r_[th, th + np.cumsum(delta)]
            middle = (T[:-1] + T[1:]) / 2
            increments = np.diff(travel)[:,None] * np.column_stack((np.cos(middle), np.sin(middle)))
            P = np.vstack((xy, xy + np.cumsum(increments, axis=0)))
        turn = previous_turn(tracks,actor,t,xy,th,travel) if v>1.0 else None
        if turn is not None:
            err,P,T,other = turn
            print('Observed turning path',t,actor,other,round(float(err),6),flush=True)
        shape = obs.obstacle_shape
        length,width = (shape.length,shape.width) if isinstance(shape, Rectangle) else (4.5,2.0)
        forecasts.append(dict(id=actor,kind='observed',P=P,T=T,l=length,w=width,shape=shape))
    return forecasts


def linear_separations(pb, z):
    """Separating-axis constraints for near predicted oriented vehicle rectangles."""
    import tolopt
    centers = tolopt.centers(pb,z)
    heading = z[2:5*(pb.N+1):5]
    for obst in pb.predicted_boxes:
        for k in range(1, min(pb.N+1, len(obst['P']))):
            delta = centers[k] - obst['P'][k]
            if np.linalg.norm(delta) > 0.5*(pb.car.l+obst['l']+pb.car.w+obst['w'])+1.5:
                continue
            e = np.array([math.cos(heading[k]),math.sin(heading[k])])
            f = np.array([-e[1],e[0]])
            a = np.array([math.cos(obst['T'][k]),math.sin(obst['T'][k])])
            b = np.array([-a[1],a[0]])
            axes = np.stack((e,f,a,b))
            axes *= np.where(axes@delta < 0,-1.,1.)[:,None]
            gap = (axes@delta - 0.5*(pb.car.l*np.abs(axes@e) + pb.car.w*np.abs(axes@f)
                   + obst['l']*np.abs(axes@a) + obst['w']*np.abs(axes@b)))
            best = int(np.argmax(gap))
            clearance = float(gap[best]) - 0.008
            if clearance > 1.0:
                continue
            n = axes[best]
            if best < 2:
                dn = np.array([-n[1],n[0]])
                angular = (dn@delta + n@(pb.car.b*f) - 0.5*(
                    obst['l']*np.sign(n@a)*(dn@a) + obst['w']*np.sign(n@b)*(dn@b)))
            else:
                angular = n@(pb.car.b*f) - 0.5*(pb.car.l*np.sign(n@e)*(n@f) - pb.car.w*np.sign(n@f)*(n@e))
            row = {5*k:float(n[0]), 5*k+1:float(n[1]), 5*k+2:float(angular)}
            yield clearance,row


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
            TrajectoryPrediction(Trajectory(1, sts), h['shape'])))
        n += 1
    return cc, n
