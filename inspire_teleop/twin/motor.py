"""Fitted actuator model of the RH56: dead time, speed-dependent rate limit and braking.

Angles are in hand units (0 = closed, 1000 = open). Each actuator:

- starts reacting `dead_time` seconds after a command is written,
- moves towards the target at `min(gain * speed, v_max)` units/s, with separate values for
  closing and opening,
- reaches that velocity with a first-order lag `accel_tau`,
- brakes proportionally (`stop_gain`) in the last units before the target,
- settles at `target + bias` (the measured end offset, per direction).

The parameters come from `scripts/fit_twin.py`, fitted to `docs/data/step_response_*.csv`.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..driver import FINGERS

PARAMS_FILE = Path(__file__).with_name("params.json")


@dataclass(frozen=True)
class MotorParams:
    dead_time: float = 0.06
    accel_tau: float = 0.02
    stop_gain: float = 40.0
    gain_close: float = 2.9
    v_max_close: float = 2300.0
    gain_open: float = 2.9
    v_max_open: float = 2300.0
    bias_close: float = 0.0
    bias_open: float = 0.0


Step = tuple[int, int, np.ndarray, np.ndarray]  # speed, target, seconds since command, angles


def load_steps(path: Path) -> dict[str, list[Step]]:
    """Step responses per actuator from a CSV written by `routines.write_step_csv`."""
    raw: dict[tuple[str, int, int], list[tuple[float, float]]] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["actuator"], int(r["speed"]), int(r["target"]))
            raw[key].append((float(r["t_since_command"]), float(r["angle"])))
    steps: dict[str, list[Step]] = defaultdict(list)
    for (name, speed, target), samples in sorted(raw.items()):
        t, a = (np.array(x) for x in zip(*samples, strict=True))
        steps[name].append((speed, target, t, a))
    return steps


def load_params(path: Path = PARAMS_FILE) -> list[MotorParams]:
    """Fitted parameters per actuator, in `FINGERS` order."""
    data = json.loads(path.read_text())["actuators"]
    return [MotorParams(**data[name]) for name in FINGERS]


def save_params(params: Sequence[MotorParams], path: Path, **meta: object) -> None:
    actuators = {
        name: {k: round(v, 4) for k, v in asdict(p).items()}
        for name, p in zip(FINGERS, params, strict=True)
    }
    body = {**meta, "actuators": actuators}
    path.write_text(json.dumps(body, indent=2) + "\n")


class MotorModel:
    """N actuators stepped together; one channel per entry in `params`."""

    def __init__(self, params: Sequence[MotorParams], angles: Sequence[float]) -> None:
        p = {f.name: np.array([getattr(x, f.name) for x in params]) for f in fields(MotorParams)}
        self.p = p
        self.angle = np.asarray(angles, dtype=float).copy()
        self.vel = np.zeros_like(self.angle)
        self.target = self.angle.copy()
        self.speed = np.full_like(self.angle, 1000.0)
        self.closing = np.zeros(len(self.angle), dtype=bool)
        self._pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def command(self, t: float, targets: npt.ArrayLike, speeds: npt.ArrayLike) -> None:
        """A command written at time `t`; it takes effect after each actuator's dead time."""
        apply_at = t + self.p["dead_time"]
        self._pending.append((apply_at, np.asarray(targets, float), np.asarray(speeds, float)))

    def step(self, t: float, dt: float) -> np.ndarray:
        # dead times differ per actuator, so one command reaches the actuators at different times
        for k, (apply_at, targets, speeds) in enumerate(self._pending):
            due = apply_at <= t
            if not due.any():
                break
            changed = due & (targets != self.target)
            self.closing = np.where(changed, targets < self.angle, self.closing)
            self.target = np.where(due, targets, self.target)
            self.speed = np.where(due, speeds, self.speed)
            self._pending[k] = (np.where(due, np.inf, apply_at), targets, speeds)
        while self._pending and np.isinf(self._pending[0][0]).all():
            self._pending.pop(0)
        p = self.p
        goal = np.clip(
            self.target + np.where(self.closing, p["bias_close"], p["bias_open"]), 0, 1000
        )
        err = goal - self.angle
        v_max = np.where(
            err < 0,
            np.minimum(p["gain_close"] * self.speed, p["v_max_close"]),
            np.minimum(p["gain_open"] * self.speed, p["v_max_open"]),
        )
        v_des = np.sign(err) * np.minimum(v_max, p["stop_gain"] * np.abs(err))
        self.vel += (v_des - self.vel) * np.minimum(1.0, dt / p["accel_tau"])
        self.angle = np.clip(self.angle + self.vel * dt, 0.0, 1000.0)
        return self.angle


def simulate_step(
    params: MotorParams, start: float, target: float, speed: float, times: np.ndarray, dt=1e-3
) -> np.ndarray:
    """Angle of one actuator at `times` after a command at t = 0."""
    motor = MotorModel([params], [start])
    motor.command(0.0, [target], [speed])
    return run_steps(motor, [times], dt)[0]


def run_steps(motor: MotorModel, times: Sequence[np.ndarray], dt=1e-3) -> list[np.ndarray]:
    """Step `motor` from t = 0 and sample channel i at `times[i]` (commands already queued)."""
    end = max(float(ts[-1]) for ts in times)
    grid = np.arange(1, int(np.ceil(end / dt)) + 2) * dt
    trace = np.empty((len(grid), len(motor.angle)))
    for k, t in enumerate(grid):
        trace[k] = motor.step(t, dt)
    return [np.interp(ts, grid, trace[:, i]) for i, ts in enumerate(times)]
