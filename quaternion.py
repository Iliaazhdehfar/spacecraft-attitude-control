"""Scalar-first unit quaternions q = [w, x, y, z] (body relative to inertial)."""
import numpy as np


def multiply(a, b):
    w1, v1 = a[0], a[1:]
    w2, v2 = b[0], b[1:]
    return np.hstack((w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)))


def conjugate(q):
    return np.hstack((q[0], -q[1:]))


def from_axis_angle(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.hstack((np.cos(angle / 2), np.sin(angle / 2) * axis))


def error(q, q_target):
    """Rotation from target to current attitude, taken the short way (w >= 0)."""
    qe = multiply(conjugate(q_target), q)
    return qe if qe[0] >= 0 else -qe


def angle(qe):
    """Rotation angle [rad] of an error quaternion."""
    return 2 * np.arctan2(np.linalg.norm(qe[1:]), abs(qe[0]))
