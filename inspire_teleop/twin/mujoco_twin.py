"""MuJoCo digital twin: the fitted actuator model drives position servos on the hand model.

Needs the optional `sim` extra (`uv sync --extra sim`).
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..driver import FINGERS, NUM_DOF
from .motor import MotorModel, MotorParams, load_params

MODEL_FILE = Path(__file__).with_name("model") / "rh56_right.xml"


def load_model(model_file: Path = MODEL_FILE) -> Any:
    mujoco: Any = importlib.import_module("mujoco")
    return mujoco.MjModel.from_xml_path(str(model_file))


def set_pose(model: Any, data: Any, angles: npt.ArrayLike) -> None:
    """Pose the hand kinematically from angles in hand units (NaN = open), without physics.

    Driven joints come from the angles, the coupled joints from the equality constraints.
    """
    mujoco: Any = importlib.import_module("mujoco")
    act = [model.actuator(name).id for name in FINGERS]
    joints = model.actuator_trnid[act, 0]
    closed = model.actuator_ctrlrange[act, 1]
    units = np.nan_to_num(np.asarray(angles, float), nan=1000.0)
    data.qpos[model.jnt_qposadr[joints]] = closed * (1000.0 - np.clip(units, 0, 1000)) / 1000.0
    # constraints are listed leader-first (thumb_3 before thumb_4, which follows thumb_3)
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        follower = model.jnt_qposadr[model.eq_obj1id[e]]
        leader = data.qpos[model.jnt_qposadr[model.eq_obj2id[e]]]
        data.qpos[follower] = np.polyval(model.eq_data[e, 4::-1], leader)
    mujoco.mj_kinematics(model, data)


class DigitalTwin:
    """Simulated right RH56. Commands and angles use hand units (0 = closed, 1000 = open)."""

    def __init__(
        self,
        params: Sequence[MotorParams] | None = None,
        angles: Sequence[float] = (1000.0,) * NUM_DOF,
        model_file: Path = MODEL_FILE,
        settle: float = 0.3,
    ) -> None:
        # imported here so the package works without the optional `sim` extra; the mujoco
        # stubs do not declare MjModel, MjData or mj_step
        mujoco: Any = importlib.import_module("mujoco")
        self._mujoco = mujoco
        self.model = load_model(model_file)
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.motor = MotorModel(params if params is not None else load_params(), angles)
        self._act = np.array([self.model.actuator(name).id for name in FINGERS])
        joints = self.model.actuator_trnid[self._act, 0]
        self._qpos = self.model.jnt_qposadr[joints]
        self._closed = self.model.actuator_ctrlrange[self._act, 1]
        self.data.qpos[self._qpos] = self.to_radians(self.motor.angle)
        self.data.ctrl[self._act] = self.to_radians(self.motor.angle)
        for _ in range(round(settle / self.dt)):
            mujoco.mj_step(self.model, self.data)
        self.time = 0.0

    def to_radians(self, units: np.ndarray) -> np.ndarray:
        return self._closed * (1000.0 - np.asarray(units, float)) / 1000.0

    def to_units(self, radians: np.ndarray) -> np.ndarray:
        return 1000.0 - 1000.0 * np.asarray(radians, float) / self._closed

    @property
    def angles(self) -> np.ndarray:
        """Joint angles of the six driven joints, in hand units."""
        return self.to_units(self.data.qpos[self._qpos])

    def command(self, targets: npt.ArrayLike, speeds: npt.ArrayLike = 1000) -> None:
        speeds = np.broadcast_to(np.asarray(speeds, float), (NUM_DOF,))
        self.motor.command(self.time, np.round(np.asarray(targets, float)), speeds)

    def step(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / self.dt))):
            self.time += self.dt
            ref = self.motor.step(self.time, self.dt)
            self.data.ctrl[self._act] = self.to_radians(ref)
            self._mujoco.mj_step(self.model, self.data)

    def run_until(self, t: float) -> None:
        if t > self.time:
            self.step(t - self.time)
