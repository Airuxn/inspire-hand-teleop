"""Shadow hand: predicts where each actuator should be from the commands sent to the hand.

The hand link feeds every command it writes into a `ShadowHand` and compares the prediction
with the measured angles. A finger that stays behind the prediction is blocked by something
the model does not know: an object, or another finger the model does not collide with.

The prediction runs on the MuJoCo twin when the `sim` extra is installed (thumb against index
and middle finger is part of the prediction), otherwise on the fitted actuator model alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .driver import NUM_DOF
from .sim_serial import FULL_STROKE_SECONDS
from .twin.motor import MotorModel, MotorParams, load_params

STEP_S = 1e-3


def constant_rate_params() -> list[MotorParams]:
    """The constant-rate model of `FakeInspireSerial`: no dead time, a full stroke in 0.8 s."""
    rate = 1000 / FULL_STROKE_SECONDS
    p = MotorParams(
        dead_time=0.0,
        accel_tau=1e-9,
        stop_gain=1e9,
        gain_close=rate / 1000,
        v_max_close=rate,
        gain_open=rate / 1000,
        v_max_open=rate,
    )
    return [p] * NUM_DOF


class ShadowHand:
    """Predicted angles (hand units) of a hand that receives the same commands.

    Times are `time.monotonic()` seconds. The shadow is idle until `reset`, which starts it
    from the measured angles.
    """

    TWIN, MOTOR, CONSTANT_RATE = "MuJoCo twin", "motor model", "constant-rate model"

    def __init__(self, use_twin: bool, params: Sequence[MotorParams] | None = None):
        self.use_twin = use_twin
        self.params = list(params) if params is not None else load_params()
        if use_twin:
            self.model = self.TWIN
        elif params is None:
            self.model = self.MOTOR
        else:
            self.model = self.CONSTANT_RATE
        self.target = np.full(NUM_DOF, np.nan)
        self._t0: float | None = None
        self._twin = None
        self._motor: MotorModel | None = None
        self._time = 0.0
        if use_twin:
            self._make_twin((1000.0,) * NUM_DOF)  # loads MuJoCo now, not in the hand link

    @classmethod
    def constant_rate(cls) -> ShadowHand:
        return cls(use_twin=False, params=constant_rate_params())

    @property
    def active(self) -> bool:
        return self._t0 is not None

    def _make_twin(self, angles: Sequence[float]) -> None:
        from .twin.mujoco_twin import DigitalTwin

        self._twin = DigitalTwin(self.params, angles)

    def reset(self, t: float, angles: npt.ArrayLike) -> None:
        start = np.clip(np.asarray(angles, float), 0, 1000)
        self.target = start.copy()
        self._t0, self._time = t, 0.0
        if self.use_twin:
            self._make_twin(start.tolist())
        else:
            self._motor = MotorModel(self.params, start.tolist())

    def stop(self) -> None:
        self._t0 = None
        self.target = np.full(NUM_DOF, np.nan)

    def command(self, t: float, targets: npt.ArrayLike, speed: float) -> None:
        if self._t0 is None:
            return
        self._advance(t)
        self.target = np.round(np.asarray(targets, float))
        speeds = np.full(NUM_DOF, float(speed))
        if self._twin is not None:
            self._twin.command(self.target, speeds)
        elif self._motor is not None:
            self._motor.command(self._time, self.target, speeds)

    def predict(self, t: float) -> np.ndarray:
        if self._t0 is None:
            return np.full(NUM_DOF, np.nan)
        self._advance(t)
        if self._twin is not None:
            # contact can push a joint past its range; the hand reports 0..1000
            return np.clip(self._twin.angles, 0, 1000)
        assert self._motor is not None
        return self._motor.angle.copy()

    def _advance(self, t: float) -> None:
        assert self._t0 is not None
        now = t - self._t0
        if self._twin is not None:
            self._twin.run_until(now)
            return
        assert self._motor is not None
        while self._time + STEP_S <= now:
            self._time += STEP_S
            self._motor.step(self._time, STEP_S)


@dataclass
class LagConfig:
    # Chosen on the recordings in docs/data (see docs/twin.md, "Shadow twin in the app"):
    # no finger flagged in 20 s of free teleoperation, all four flagged on a deodorant bottle.
    units: float = 150.0
    seconds: float = 0.3


class LagDetector:
    """Flags actuators that stay further from their target than the prediction does."""

    def __init__(self, config: LagConfig | None = None):
        self.config = config or LagConfig()
        self.lagging = np.zeros(NUM_DOF, dtype=bool)
        self.behind = np.zeros(NUM_DOF)
        self._since = np.full(NUM_DOF, np.nan)

    def reset(self) -> None:
        self.lagging[:] = False
        self.behind[:] = 0.0
        self._since[:] = np.nan

    def update(
        self, t: float, actual: np.ndarray, predicted: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        """Units each actuator is behind the prediction; returns the lagging flags."""
        if np.isnan(predicted).any() or np.isnan(actual).any():
            self.reset()
            return self.lagging
        cfg = self.config
        self.behind = np.abs(actual - target) - np.abs(predicted - target)
        over = self.behind > cfg.units
        clear = self.behind < cfg.units / 2
        # the timer keeps running while the lag dips below the trigger but not below half of it
        self._since = np.where(over & np.isnan(self._since), t, self._since)
        self._since = np.where(clear, np.nan, self._since)
        held = over & (t - self._since >= cfg.seconds)
        self.lagging = (self.lagging | held) & ~clear
        return self.lagging
