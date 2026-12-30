# Spacecraft Attitude Control with Reaction Wheels

Simulation of three-axis attitude control of a small spacecraft using three orthogonal reaction wheels, comparing PD and LQR controllers.

## Model
- Quaternion kinematics (scalar first) and Euler's equations with wheel momentum: `J w' = -w x (J w + h) + u + d`, `h' = -u`
- Per-wheel torque limit (20 mN m) and momentum limit (0.15 N m s)
- Constant disturbance torque, RK4 integration at 0.05 s

## Controllers
- **PD** on quaternion error (natural frequency 0.15 rad/s, damping 0.9)
- **LQR** designed on the double-integrator model linearised about the target, weights from Bryson's rule

## Run
```bash
pip install -r requirements.txt
python src/main.py   # writes plots and metrics to results/
python -m pytest
```

## Results
120 degree slew. Settling time is the time after which the error stays below 0.5 degrees.

| Scenario | Controller | Settling time [s] | Final error [deg] | Torque saturated [s] | Effort [N m s] |
|---|---|---|---|---|---|
| Nominal | PD | 40.3 | 0.069 | 1.3 | 0.39 |
| Nominal | LQR | 27.9 | 0.039 | 3.0 | 0.53 |
| Preloaded wheels | PD | 72.8 | 0.067 | 22.3 | 0.72 |
| Preloaded wheels | LQR | 50.7 | 0.039 | 22.1 | 0.77 |

![Nominal slew](results/nominal_slew.png)
![Preloaded wheels](results/preloaded_wheels.png)

LQR settles faster but uses more control effort. This reflects the chosen tuning (its gains give a higher bandwidth than the PD), so it is not a general claim that LQR is better than PD.

## Limitations
- Simulation only; parameters are illustrative, not from a real satellite
- Perfect state knowledge (no sensor noise or estimator)
- No integral action, so the disturbance leaves a small steady-state error
- No momentum dumping (magnetorquers or thrusters)
- Gyroscopic coupling is not cancelled by either controller

## Repository layout
| Path | Content |
|---|---|
| `src/` | Simulation and controller code |
| `tests/` | Automated tests (also run by GitHub Actions) |
| `results/` | Metrics and plots |
| `technical_report.pdf` | Method, results and discussion |
| `references.md` | Background literature |
