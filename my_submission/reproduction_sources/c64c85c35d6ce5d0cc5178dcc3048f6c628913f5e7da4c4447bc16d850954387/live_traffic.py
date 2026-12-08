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


def live_forecast(sc, t, horizon, history):
    """Sample each observed actor once per planning call and propagate its measured motion."""
    dt = float(sc.dt)
    ts = np.arange(horizon + 1) * dt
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
        P,T = measured_centers(obs,t,dt,P,T)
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


def forecast_gap(states, forecasts, ego):
    worst = None
    for actor in forecasts:
        for i, state in enumerate(states):
            dx = np.asarray(state.position) - actor['P'][i]
            h = state.orientation
            th = actor['T'][i]
            e = np.array([math.cos(h),math.sin(h)])
            a = np.array([math.cos(th),math.sin(th)])
            f, b = np.array([-e[1],e[0]]), np.array([-a[1],a[0]])
            axes = np.stack((e,f,a,b))
            gaps = np.abs(axes@dx) - (ego.l*np.abs(axes@e) + ego.w*np.abs(axes@f)
                    + actor['l']*np.abs(axes@a) + actor['w']*np.abs(axes@b))/2
            record = (float(np.max(gaps)), int(actor['id']), i)
            if worst is None or record < worst:
                worst = record
    return worst


def measured_centers(obs, t, dt, predicted, heading):
    # A SUMO vehicle changing lanes may translate across its instantaneous heading.
    # Fit its most recent observed centre positions, all timestamped at or before t.
    points = []
    for step in range(max(t-4,0), t+1):
        state = obs.state_at_time(step)
        if state is None:
            points = []
        else:
            points.append((step, np.asarray(state.position,float)))
    if len(points) < 3:
        return predicted,heading
    times = np.array([(step-t)*dt for step,point in points[:-1]])
    displacement = np.stack([point-points[-1][1] for step,point in points[:-1]])
    model = np.column_stack((times,times**2/2))
    velocity,acceleration = np.linalg.lstsq(model, displacement, rcond=None)[0]
    if np.max(np.linalg.norm(model @ np.stack((velocity,acceleration))-displacement,axis=1)) > 0.18:
        return predicted,heading
    norm = np.linalg.norm(acceleration)
    if norm > 6.0:
        acceleration *= 6.0/norm
    ts = np.arange(len(heading))*dt
    local = points[-1][1] + ts[:,None]*velocity + 0.5*ts[:,None]**2*acceleration
    blend = np.minimum(1.0,0.65/np.maximum(ts,dt))[:,None]
    return blend*local + (1.0-blend)*predicted,heading

def follow_ego(forecast, sc, ego, t, car):
    # A SUMO follower responds to the currently observed ego as its effective leader.
    # Predict a response only for an already-overlapping pair of lane corridors.
    pos=np.asarray(ego.position)
    for act in forecast:
        theta=act['T'][0]
        along=np.array([math.cos(theta),math.sin(theta)])
        across=np.array([-along[1],along[0]])
        rel=pos-act['P'][0]
        lateral=float(rel@across)
        front=float(rel@along)
        dh=math.remainder(float(ego.orientation)-theta,2*math.pi)
        v=float(sc.obstacle_by_id(act['id']).state_at_time(t).velocity)
        half_width = (act['w']+car.w*abs(math.cos(dh))+car.l*abs(math.sin(dh)))/2
        if abs(dh)>0.26 or abs(lateral)>half_width or front<=0:
            continue
        length=(act['l']+car.l*abs(math.cos(dh))+car.w*abs(math.sin(dh)))/2
        gap=front-length
        v = float(np.clip((act['P'][1]-act['P'][0])@along / sc.dt, 0.0, v+1.0))
        speed_ego=max(0.0,float(ego.velocity)*math.cos(dh))
        desired=1.5+max(0.0,v*0.8+v*(v-speed_ego)/(2*math.sqrt(2.0*3.0)))
        if gap>=desired or v<=0:
            continue
        brake=max(-9.0, min(0.0,2.0*(1.0-(desired/max(0.1,gap))**2)))
        times=np.arange(len(act['P']))*float(sc.dt)
        # SUMO advances positions with the updated speed at each discrete traffic tick.
        speed_after = np.maximum(0.0,v+brake*times[1:])
        limit = np.r_[0.0,np.cumsum(float(sc.dt)*speed_after)]
        delta=act['P']-act['P'][0]
        extra=np.maximum(0.0,delta@along-limit)
        act['P']-=extra[:,None]*along
