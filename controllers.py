"""PD and LQR attitude controllers. Both return the commanded torque on the body."""
import numpy as np
from scipy.linalg import solve_continuous_are


class PD:
    name = "PD"

    def __init__(self, J, wn=0.15, zeta=0.9):
        # Linearised per axis: J th'' + Kd th' + Kp th = 0
        self.Kp = J @ np.eye(3) * wn**2
        self.Kd = J @ np.eye(3) * 2 * zeta * wn

    def __call__(self, qe, w):
        theta = 2 * qe[1:]  # small-angle attitude error
        return -self.Kp @ theta - self.Kd @ w


class LQR:
    name = "LQR"

    def __init__(self, J, angle_max=0.5, rate_max=0.1, torque_max=0.02):
        # Model linearised about the target: x = [theta, w]
        A = np.zeros((6, 6))
        A[:3, 3:] = np.eye(3)
        B = np.vstack((np.zeros((3, 3)), np.linalg.inv(J)))
        # Bryson's rule: weight = 1 / (largest acceptable value)^2
        Q = np.diag([1 / angle_max**2] * 3 + [1 / rate_max**2] * 3)
        R = np.eye(3) / torque_max**2
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)

    def __call__(self, qe, w):
        return -self.K @ np.hstack((2 * qe[1:], w))
