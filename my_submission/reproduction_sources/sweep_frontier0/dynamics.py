"""Vectorized quadrature and variational derivatives of one bicycle-model step.

Speed and steering are affine in time under constant controls. Integrate yaw
first and then position, using three-point Gauss-Legendre on each interval.
The input duration is the scenario time step. No observations are used here.
"""
import numpy as np


_nodes = np.array([0.5 - 0.5 * np.sqrt(0.6), 0.5, 0.5 + 0.5 * np.sqrt(0.6)])
_weights = np.array([5., 8., 5.]) / 18.
_outer = np.r_[_nodes, 1.]
_inner = _outer[:, None] * _nodes


def gauss_ks(v0, v1, d, w, th, dt, L, derivatives=False):
    # N x 4 x 3 arrays for inner integrals ending at each outer node and t=dt.
    t = dt * _inner
    speed = v0[:, None, None] * (1 - _inner) + v1[:, None, None] * _inner
    tangent = np.tan(d[:, None, None] + w[:, None, None] * t)
    integral = dt * _outer / L
    yaw = th[:, None] + integral * np.sum(speed * tangent * _weights, axis=-1)
    c, s = np.cos(yaw[:, :3]), np.sin(yaw[:, :3])
    vmid = (v0[:, None] * (1 - _nodes) + v1[:, None] * _nodes) * (dt * _weights)
    if not derivatives:
        return np.sum(c * vmid, axis=1), np.sum(s * vmid, axis=1), yaw[:, 3]
    J = np.zeros((len(th), 3, 7))
    J[:, 0, 0] = J[:, 1, 1] = J[:, 2, 4] = 1
    J[:, 0, 4] = -np.sum(s * vmid, axis=1)
    J[:, 1, 4] = np.sum(c * vmid, axis=1)
    steer = speed * (1 + tangent ** 2)
    for i, gyaw in ((2, steer), (3, tangent * (1 - _inner)), (5, steer * t), (6, tangent * _inner)):
        dy = integral * np.sum(gyaw * _weights, axis=-1)
        J[:, 2, i] = dy[:, 3]
        J[:, 0, i] = -np.sum(s * vmid * dy[:, :3], axis=1)
        J[:, 1, i] = np.sum(c * vmid * dy[:, :3], axis=1)
    for i, dspeed in ((3, 1 - _nodes), (6, _nodes)):
        weight = dt * _weights * dspeed
        J[:, 0, i] += np.sum(c * weight, axis=-1)
        J[:, 1, i] += np.sum(s * weight, axis=-1)
    return J


def _input(pb, z, fixed):
    states = z[:5 * (pb.N + 1)].reshape(-1, 5)
    x, y, th, v, d = states.T
    end_speed = v[:-1] if fixed else v[1:] - getattr(pb, 'ev', 0.0)
    rate = np.zeros(pb.N) if fixed else z[5 * (pb.N + 1):]
    args = v[:-1], end_speed, d[:-1], rate, th[:-1], pb.dt, pb.car.lwb
    return states, args


def _residual(pb, z, fixed):
    states, args = _input(pb, z, fixed)
    x, y, th, _, d = states.T
    dx, dy, yn = gauss_ks(*args)
    next_x, next_y = x[:-1] + dx, y[:-1] + dy
    out = np.column_stack((x[1:] - next_x, y[1:] - next_y, th[1:] - yn))
    if fixed:
        return out
    return out, np.column_stack((next_x, next_y, d[:-1] + pb.dt * args[3], args[1], yn))


def transition_residual(pb, z):
    return _residual(pb, z, False)


def transition_jacobian(pb, z, eps=1e-6):
    return gauss_ks(*_input(pb, z, False)[1], derivatives=True)


def u0_residual(pb, z):
    return _residual(pb, z, True)


def u0_jacobian(pb, z, eps=1e-6):
    J = gauss_ks(*_input(pb, z, True)[1], derivatives=True)
    J[:, :, 3] += J[:, :, 6]
    return J[:, :, :5]
