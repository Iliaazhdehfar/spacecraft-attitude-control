"""Compare PD and LQR for a large-angle slew, with and without stored wheel momentum."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adcs import quaternion as quat
from adcs.controllers import LQR, PD
from adcs.dynamics import Spacecraft
from adcs.simulate import metrics, run

SCENARIOS = {
    "nominal_slew": dict(angle_deg=120, h0=(0, 0, 0)),
    "preloaded_wheels": dict(angle_deg=120, h0=(0.12, -0.12, 0.10)),
}


def plot(name, results, sc):
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for label, r in results.items():
        axes[0].plot(r["t"], r["err_deg"], label=label)
        axes[1].plot(r["t"], np.abs(r["u"]).max(axis=1) * 1000, label=label)
        axes[2].plot(r["t"], np.abs(r["x"][:, 7:]).max(axis=1), label=label)
    axes[1].axhline(sc.torque_max * 1000, color="k", ls="--", lw=0.8)
    axes[2].axhline(sc.momentum_max, color="k", ls="--", lw=0.8)
    for ax, ylabel in zip(axes, ["Attitude error [deg]", "Max wheel torque [mN m]", "Max wheel momentum [N m s]"]):
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend()
    axes[2].set_xlabel("Time [s]")
    axes[0].set_title(name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(f"results/{name}.png", dpi=150)
    plt.close(fig)


def main():
    sc = Spacecraft()
    q_target = np.array([1.0, 0, 0, 0])
    rows = []
    for name, s in SCENARIOS.items():
        q0 = quat.from_axis_angle([1, 1, 1], np.radians(s["angle_deg"]))
        results = {}
        for ctrl in (PD(sc.J), LQR(sc.J, torque_max=sc.torque_max)):
            res = run(sc, ctrl, q0, q_target, h0=s["h0"])
            results[ctrl.name] = res
            m = {k: round(float(v), 4) for k, v in metrics(res, sc).items()}
            rows.append({"scenario": name, "controller": ctrl.name, **m})
        plot(name, results, sc)
    with open("results/metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
