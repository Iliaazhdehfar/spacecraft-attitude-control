"""Closed-loop simulation and performance metrics."""
import numpy as np

from . import quaternion as quat


def run(sc, controller, q0, q_target, w0=(0, 0, 0), h0=(0, 0, 0), t_end=200.0, dt=0.05):
    t = np.arange(0.0, t_end + dt / 2, dt)
    x = np.hstack((q0, w0, h0)).astype(float)
    log = {k: [] for k in ("x", "u", "u_cmd", "err_deg")}
    for _ in t:
        qe = quat.error(x[:4], q_target)
        u_cmd = controller(qe, x[4:7])
        u = sc.saturate(u_cmd, x[7:])
        log["x"].append(x)
        log["u"].append(u)
        log["u_cmd"].append(u_cmd)
        log["err_deg"].append(np.degrees(quat.angle(qe)))
        x = sc.step(x, u, dt)
    out = {k: np.array(v) for k, v in log.items()}
    out["t"] = t
    return out


def metrics(res, sc, tol_deg=0.5):
    t, err = res["t"], res["err_deg"]
    outside = np.nonzero(err > tol_deg)[0]
    if outside.size == 0:
        settle = 0.0
    elif outside[-1] == t.size - 1:
        settle = np.nan  # never settled
    else:
        settle = t[outside[-1] + 1]
    dt = t[1] - t[0]
    return {
        "settling_time_s": settle,
        "final_error_deg": err[-1],
        "peak_wheel_momentum_Nms": np.abs(res["x"][:, 7:]).max(),
        "torque_saturated_s": np.any(np.abs(res["u_cmd"]) > sc.torque_max, axis=1).sum() * dt,
        "control_effort_Nms": np.abs(res["u"]).sum() * dt,
    }
