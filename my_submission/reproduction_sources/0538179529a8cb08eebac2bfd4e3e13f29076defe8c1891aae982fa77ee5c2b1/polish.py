"""Optimize a smooth physical KS drive, then replay each proposed input in the official dynamics."""
import json
import numpy as np
from scipy.optimize import least_squares
from commonroad.scenario.trajectory import Trajectory
from commonroad.scenario.lanelet import Lanelet
from planner.common.vendor.route_matcher import LaneletRouteMatcher, create_cosy_from_lanelet
import tolopt


def integrated_path(controls, pb, start, car, nodes, weights):
    """Gauss integration with piecewise constant inputs; columns can be complex for sensitivities."""
    n, h = pb.N, pb.dt
    accel, rate = np.split(controls, 2, axis=0)
    zero = np.zeros_like(controls[:1])
    speed = start.velocity + h * np.cumsum(np.vstack((zero, accel)), axis=0)
    steering = start.steering_angle + h * np.cumsum(np.vstack((zero, rate)), axis=0)
    durations = np.r_[h * nodes, h]
    times = (durations[:, None] * nodes).reshape(1, len(durations), len(nodes), 1)
    v = speed[:-1, None, None, :] + times * accel[:, None, None, :]
    delta = steering[:-1, None, None, :] + times * rate[:, None, None, :]
    yaw = (v * np.tan(delta) * weights[None, None, :, None]).sum(axis=2)
    yaw *= durations[None, :, None] / car.lwb
    heading = start.orientation + np.cumsum(np.vstack((zero, yaw[:, -1, :])), axis=0)
    sample_heading = heading[:-1, None, :] + yaw[:, :-1, :]
    sample_speed = speed[:-1, None, :] + h * nodes[None, :, None] * accel[:, None, :]
    def position(axis, component):
        step = h * np.sum(weights[None, :, None] * sample_speed * component(sample_heading), axis=1)
        return (start.position[axis] + np.cumsum(np.vstack((zero, step)), axis=0)
                + car.b * (component(heading) - component(start.orientation)))
    return position(0, np.cos), position(1, np.sin), heading, steering


def candidates(planner, pb, z, start, t0, sc, scorer, prefix):
    current = planner._rollout(pb, z, start, t0)
    if current is None:
        return
    yield "sqp", current
    if t0 or prefix:
        return
    n, h = pb.N, pb.dt
    matcher = LaneletRouteMatcher(sc, planner.vt)
    projected, route, _ = matcher.compute_curvilinear_coordinates(
        Trajectory(t0, current), required_properties=scorer.required_properties)
    if not route:
        return
    net = sc.lanelet_network
    merged = net.find_lanelet_by_id(route[0])
    for previous, lane_id in zip(route, route[1:]):
        if lane_id not in net.find_lanelet_by_id(previous).successor:
            return
        merged = Lanelet.merge_lanelets(merged, net.find_lanelet_by_id(lane_id))
    coord = create_cosy_from_lanelet(merged)
    def reference(centers):
        result = []
        for x, y in centers:
            s, _ = coord.convert_to_curvilinear_coords(x, y)
            tx, ty = coord.tangent(s)
            result.append(np.arctan2(ty, tx))
        return np.array(result)
    def wrapped(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))
    observed = wrapped(np.array([s.orientation for s in current]) -
                       reference([s.position for s in current]))
    if np.max(np.abs(wrapped(observed - [s.delta_orientation for s in projected.state_list]))) > 1e-8:
        return
    ws, wu = (tolopt.simpson_weights(size, h) for size in (n+1, n))
    sw, iw = np.sqrt(50 * ws), np.sqrt(50 * wu)
    free_accel = -h * np.cumsum(ws[:0:-1])[::-1] / (100 * wu)
    nodes, weights = np.polynomial.legendre.leggauss(6)
    nodes, weights = (nodes+1)/2, weights/2
    varied = 1e-20 * np.eye(2*n)
    def evaluate(u, with_jacobian):
        arg = u[:, None] + 1j * varied if with_jacobian else u[:, None]
        x, y, theta, delta = integrated_path(arg, pb, start, planner.car, nodes, weights)
        centers = np.column_stack((x[:,0].real, y[:,0].real))
        if not with_jacobian:
            phi = wrapped(theta[:,0] - reference(centers))
            return np.r_[iw*(u[:n]-free_accel), iw*u[n:], sw*delta[:,0], sw*phi]
        grad = []
        for axis in np.eye(2):
            shift = 0.00005 * axis
            grad.append(wrapped(reference(centers+shift)-reference(centers-shift)) / 0.0001)
        jphi = (theta.imag - grad[0][:,None]*x.imag - grad[1][:,None]*y.imag) / 1e-20
        return np.vstack((np.diag(np.tile(iw,2)), sw[:,None]*delta.imag/1e-20, sw[:,None]*jphi))
    _, _, _, speed, _, rate = tolopt.unpack(z,n)
    for name, seed in (("straight", np.r_[free_accel,np.zeros(n)]),
                       ("sqp", np.r_[np.diff(speed)/h,rate])):
        fit = least_squares(lambda u: evaluate(u,False), seed, jac=lambda u: evaluate(u,True),
                            gtol=1e-12, ftol=2e-14, xtol=2e-14, max_nfev=24)
        print("SmoothShooting",json.dumps(dict(seed=name,route=list(map(int,route)),
              evaluations=fit.nfev,gradient=float(fit.optimality),residual_sq=2*fit.cost)),flush=True)
        proposal = z.copy()
        _, _, _, v, _, w = tolopt.unpack(proposal,n)
        v[0] = start.velocity
        v[1:] = v[0]+h*np.cumsum(fit.x[:n])
        w[:] = fit.x[n:]
        states = planner._rollout(pb,proposal,start,t0)
        if states is not None:
            yield "smooth-"+name, states
