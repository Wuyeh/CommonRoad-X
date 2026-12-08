"""Full physical-control shooting on short free-terminal-speed KS drives."""
from copy import copy
import json
import numpy as np
from commonroad.scenario.trajectory import Trajectory
from planner.common.vendor.route_matcher import LaneletRouteMatcher
import tolopt


def candidates(planner, pb, z, start, t0, sc, scorer, prefix, target):
    n, h = pb.N, pb.dt
    baseline = planner._rollout(pb, z, start, t0)
    if baseline is None:
        return
    yield "sqp", baseline
    if prefix or t0:
        return
    # In a_j=(v_{j+1}-v_j)/h the official A+L is a positive diagonal quadratic.
    ws = tolopt.simpson_weights(n + 1, h)
    wu = tolopt.simpson_weights(n, h)
    a_free = -h * np.cumsum(ws[:0:-1])[::-1] / (100 * wu)
    sw, iw = np.sqrt(50 * ws), np.sqrt(50 * wu)
    e = np.eye(2*n)
    ca, cw = e[:n], e[n:]
    jv = np.vstack((np.zeros(2*n), h*np.cumsum(ca,axis=0)))
    jd = np.vstack((np.zeros(2*n), h*np.cumsum(cw,axis=0)))
    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes, weights = (nodes+1)/2, weights/2
    matcher = LaneletRouteMatcher(sc, planner.vt)
    wheelbase = planner.car.lwb

    def rollout(a, w):
        prep = z.copy()
        _, _, _, v, _, rates = tolopt.unpack(prep,n)
        v[0] = start.velocity
        v[1:] = v[0] + h*np.cumsum(a)
        rates[:] = w
        return planner._rollout(pb,prep,start,t0)

    def match(states, shift=None):
        if shift is not None:
            states = [copy(s) for s in states]
            for s in states:
                s.position = np.asarray(s.position) + shift
        tr, _, _ = matcher.compute_curvilinear_coordinates(
            Trajectory(t0,states),required_properties=scorer.required_properties)
        return np.array([s.delta_orientation for s in tr.state_list])

    def residual(states):
        v = np.array([s.velocity for s in states])
        d = np.array([s.steering_angle for s in states])
        return np.r_[iw*(np.diff(v)/h-a_free), iw*np.diff(d)/h, sw*d, sw*match(states)]

    def full_jacobian(states, a, w, spatial_step):
        # Obtain each local orientation gradient from the official route matcher.
        grad = np.column_stack([(match(states,axis*spatial_step) - match(states,-axis*spatial_step))
                                / (2*spatial_step) for axis in np.eye(2)])
        heading_jac = np.zeros(2*n)
        rear_jac = np.zeros((2,2*n))
        offset_jacs = [np.zeros(2*n)]
        for k,state in enumerate(states[:-1]):
            theta, speed, steer = state.orientation, state.velocity, state.steering_angle
            def integrated_yaw(t):
                tau = t*nodes
                v = speed + tau*a[k]
                delta = steer + tau*w[k]
                tv = np.tan(delta)
                jvel = jv[k] + tau[:,None]*ca[k]
                jdelta = jd[k] + tau[:,None]*cw[k]
                factor = t*weights/wheelbase
                return factor @ (v*tv), factor @ (tv[:,None]*jvel + (v*(1+tv*tv))[:,None]*jdelta)
            for x,weight in zip(h*nodes,h*weights):
                bend,jbend = integrated_yaw(x)
                angle = theta + bend
                direction = np.array([np.cos(angle),np.sin(angle)])
                perpendicular = np.array([-direction[1],direction[0]])
                rear_jac += weight*(np.outer(direction,jv[k]+x*ca[k]) +
                                    (speed+x*a[k])*np.outer(perpendicular,heading_jac+jbend))
            _, dy = integrated_yaw(h)
            heading_jac += dy
            angle = states[k+1].orientation
            perp = np.array([-np.sin(angle),np.cos(angle)])
            center_jac = rear_jac + planner.car.b * np.outer(perp,heading_jac)
            offset_jacs.append(heading_jac + grad[k+1]@center_jac)
        return np.vstack((iw[:,None]*ca,iw[:,None]*cw,sw[:,None]*jd,
                          sw[:,None]*np.asarray(offset_jacs)))

    _, _, _, vs, _, w_sqp = tolopt.unpack(z,n)
    from multistart import basin_seeds
    seeds = [("sqp",np.diff(vs)/h,w_sqp.copy()),("straight",a_free.copy(),np.zeros(n))]
    target_seed = target.removeprefix("full-").rsplit("-", 2)[0]
    if target_seed.startswith("basin-"):
        seeds.extend(basin_seeds(planner,pb,start,sc,scorer,baseline,a_free,ws,wu,rollout,residual,target_seed))
    for name,a,w in seeds:
        if name != target_seed:
            continue
        for iteration,space_step in enumerate((0.002,0.0007,0.0002,0.0007)):
            states = rollout(a,w)
            if states is None:
                break
            r = residual(states)
            J = full_jacobian(states,a,w,space_step)
            delta = np.linalg.lstsq(J,-r,rcond=None)[0]
            predicted = float(np.linalg.norm(J@delta)**2)
            print("FlatControl",json.dumps(dict(seed=name,iteration=iteration,
                  residual=float(r@r),linear_reduction=predicted)),flush=True)
            best = None
            for scale in (1.0,0.5):
                new_a, new_w = a + scale*delta[:n], w + scale*delta[n:]
                trial = rollout(new_a,new_w)
                if trial is None:
                    continue
                yield "full-%s-%d-%g" % (name,iteration,scale), trial
                q = residual(trial)
                value = q@q
                if best is None or value < best[0]:
                    best = (value,new_a,new_w)
            if best is None or best[0] >= r@r or predicted < 1e-21:
                break
            _,a,w = best
