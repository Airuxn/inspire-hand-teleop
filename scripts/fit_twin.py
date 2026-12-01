"""Fit the actuator model of the digital twin to measured step responses (system identification).

For each actuator the nine `MotorParams` are fitted together on all its steps (three speeds,
closing and opening) by minimising the squared angle error at the measured sample times.

Usage:
    uv run --extra sim --with scipy python scripts/fit_twin.py \
        docs/data/step_response_2026-11-30.csv inspire_teleop/twin/params.json
"""

import sys
from dataclasses import astuple, fields
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from inspire_teleop.driver import FINGERS
from inspire_teleop.twin.motor import (
    MotorModel,
    MotorParams,
    Step,
    load_steps,
    run_steps,
    save_params,
)

BOUNDS = {
    "dead_time": (0.0, 0.15),
    "accel_tau": (0.002, 0.2),
    "stop_gain": (2.0, 200.0),
    "gain_close": (0.5, 10.0),
    "v_max_close": (300.0, 5000.0),
    "gain_open": (0.5, 10.0),
    "v_max_open": (300.0, 5000.0),
    "bias_close": (-40.0, 40.0),
    # all opening steps end at the 1000 stop, where a positive end offset is unobservable
    "bias_open": (-40.0, 0.0),
}


def predict(params: MotorParams, steps: list[Step]) -> list[np.ndarray]:
    motor = MotorModel([params] * len(steps), [a[0] for _, _, _, a in steps])
    motor.command(0.0, [target for _, target, _, _ in steps], [speed for speed, *_ in steps])
    return run_steps(motor, [t for _, _, t, _ in steps])


def rmse(params: MotorParams, steps: list[Step]) -> float:
    err = np.concatenate([p - a for p, (*_, a) in zip(predict(params, steps), steps, strict=True)])
    return float(np.sqrt(np.mean(err**2)))


def fit(steps: list[Step]) -> MotorParams:
    names = [f.name for f in fields(MotorParams)]
    lo = np.array([BOUNDS[n][0] for n in names])
    hi = np.array([BOUNDS[n][1] for n in names])

    def cost(x: np.ndarray) -> float:
        return rmse(MotorParams(*np.clip(x, lo, hi)), steps)

    best = minimize(
        cost,
        np.array(astuple(MotorParams())),
        method="Powell",
        bounds=list(zip(lo, hi, strict=True)),
        options={"xtol": 1e-3, "ftol": 1e-4},
    )
    best = minimize(
        cost, best.x, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 4000}
    )
    return MotorParams(*(float(v) for v in np.clip(best.x, lo, hi)))


def main(src: str, dst: str) -> None:
    steps = load_steps(Path(src))
    fitted, errors = [], {}
    for name in FINGERS:
        params = fit(steps[name])
        fitted.append(params)
        errors[name] = round(rmse(params, steps[name]), 2)
        print(f"{name:13s} rmse {errors[name]:6.2f}  {params}")
    save_params(fitted, Path(dst), source=Path(src).name, rmse_units=errors)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
