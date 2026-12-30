"""Rigid spacecraft with three orthogonal reaction wheels."""
from dataclasses import dataclass, field

import numpy as np

from . import quaternion as quat


@dataclass
class Spacecraft:
    # Illustrative small-satellite values, not taken from a real mission.
    J: np.ndarray = field(default_factory=lambda: np.diag([1.2, 1.0, 0.8]))  # kg m^2
    torque_max: float = 0.02      # N m, per wheel
    momentum_max: float = 0.15    # N m s, per wheel
    disturbance: np.ndarray = field(default_factory=lambda: np.array([2e-5, -1e-5, 1.5e-5]))  # N m

    def saturate(self, u, h):
        """Apply wheel limits. u is the torque on the body; wheel momentum obeys dh/dt = -u."""
        u = np.clip(u, -self.torque_max, self.torque_max)
        full = (np.abs(h) >= self.momentum_max) & (-u * h > 0)
        return np.where(full, 0.0, u)

    def derivative(self, x, u):
        q, w, h = x[:4], x[4:7], x[7:]
        q_dot = 0.5 * quat.multiply(q, np.hstack((0.0, w)))
        w_dot = np.linalg.solve(self.J, u + self.disturbance - np.cross(w, self.J @ w + h))
        return np.hstack((q_dot, w_dot, -u))

    def step(self, x, u, dt):
        """One RK4 step with the wheel torque held constant."""
        k1 = self.derivative(x, u)
        k2 = self.derivative(x + dt / 2 * k1, u)
        k3 = self.derivative(x + dt / 2 * k2, u)
        k4 = self.derivative(x + dt * k3, u)
        x_new = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x_new[:4] /= np.linalg.norm(x_new[:4])
        return x_new
