import numpy as np

from adcs import quaternion as quat
from adcs.controllers import LQR, PD
from adcs.dynamics import Spacecraft
from adcs.simulate import run


def test_momentum_conserved_without_disturbance():
    sc = Spacecraft(disturbance=np.zeros(3))
    x = np.hstack(([1, 0, 0, 0], [0.05, -0.02, 0.03], [0.01, 0.02, -0.01]))
    norm = lambda s: np.linalg.norm(sc.J @ s[4:7] + s[7:])
    start = norm(x)
    for _ in range(2000):
        x = sc.step(x, np.array([0.005, -0.003, 0.002]), 0.05)
    assert abs(norm(x) - start) < 1e-8


def test_controllers_reach_target():
    sc = Spacecraft()
    q0 = quat.from_axis_angle([1, 0, 0], np.radians(60))
    for ctrl in (PD(sc.J), LQR(sc.J)):
        res = run(sc, ctrl, q0, np.array([1.0, 0, 0, 0]))
        assert res["err_deg"][-1] < 0.5


def test_full_wheel_cannot_be_pushed_further():
    sc = Spacecraft()
    u = sc.saturate(np.array([-0.01, 0.01, 0.0]), np.array([0.15, 0.15, 0.0]))
    assert u[0] == 0.0 and u[1] == 0.01
