"""Handing an empty 250 ml can to the MuJoCo twin, and a reinforcement-learning task around it.

A hand-held can comes into the palm, lying across it as in the recorded demonstrations; the
hand closes and the holder lets go. The fingers stop at a force limit and then hold their
position, like the RH56's lead-screw actuators. Each actuator's force sensor reads the load of
the contacts on its finger, as on the real hand (free closing reads almost nothing).

Needs the optional `sim` extra (`uv sync --extra sim`). See docs/twin.md for the calibration.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..driver import FINGERS, NUM_DOF
from .motor import MotorModel, MotorParams, load_params
from .mujoco_twin import MODEL_FILE

# 250 ml slim can: 134.0 x 53.3 mm (can maker's spec sheet); empty 8.5-11.1 g
CAN_RADIUS = 0.02665
CAN_LENGTH = 0.134
CAN_MASS = 0.010
# Fitted to force_close_can_20261211_142945 (FORCE_SET 500, speed 300): the stall torque and
# can placement that best reproduce the measured stop angles, and the ratio of the measured
# force sum to the simulated contact load. One recording, so the task randomises both.
STALL_NM = 0.4
GRAMS_PER_NM = 2200.0
# The person handing the can over: a spring towards the target pose with a capped force, plus
# the can's weight. A rigid weld pinned the can while the thumb rotated into it (12 mm overlap).
HOLD_STIFFNESS = 300.0  # N/m
HOLD_FORCE = 3.0  # N
HOLD_TURN_STIFFNESS = 0.3  # N·m/rad
HOLD_TORQUE = 0.05  # N·m
BENDING = slice(0, 5)  # actuators whose force reading means contact (not thumb_rotate)


def build_model(model_file: Path = MODEL_FILE) -> Any:
    """The hand model plus a free can (held by `Handover`'s spring, not by a constraint)."""
    mujoco: Any = importlib.import_module("mujoco")
    spec = mujoco.MjSpec.from_file(str(model_file))
    # MuJoCo's defaults (pyramidal cone, impratio 1) let a light can slide out of a closed hand
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 5
    can = spec.worldbody.add_body(name="can", pos=[0.3, 0.0, 0.15])
    can.add_freejoint()
    can.add_geom(
        name="can",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CAN_RADIUS, CAN_LENGTH / 2, 0],
        quat=[0.7071068, 0.7071068, 0, 0],  # axis along y: across the palm
        mass=CAN_MASS,
        rgba=[0.9, 0.45, 0.1, 1],
        # stiffer than the default (0.02 s); with it the light can sank up to 8 mm into the thumb
        solref=[0.005, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )
    spec.worldbody.add_camera(name="side", pos=[0.04, -0.45, 0.16], xyaxes=[1, 0, 0, 0, 0, 1])
    spec.worldbody.add_camera(name="palm", pos=[0.45, 0, 0.16], xyaxes=[0, 1, 0, 0, 0, 1])
    return spec.compile()


def transmission(model: Any) -> np.ndarray:
    """Per actuator, how far each joint moves per unit of the driven joint (mimic chain)."""
    mujoco: Any = importlib.import_module("mujoco")
    weights = np.zeros((NUM_DOF, model.nv))
    for i, name in enumerate(FINGERS):
        joint_w = {int(model.actuator(name).trnid[0]): 1.0}
        # equality constraints are listed leader-first, so one pass follows the whole chain
        for e in range(model.neq):
            if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            follower, leader = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
            if leader in joint_w:
                joint_w[follower] = joint_w[leader] * float(model.eq_data[e, 1])
        for joint, w in joint_w.items():
            weights[i, model.jnt_dofadr[joint]] = w
    return weights


class Handover:
    """The twin with a can. Commands and angles in hand units, forces in grams."""

    def __init__(
        self,
        model: Any = None,
        params: Sequence[MotorParams] | None = None,
        stall_nm: float | npt.ArrayLike = STALL_NM,
        grams_per_nm: float = GRAMS_PER_NM,
        sensor_every: int = 5,
    ) -> None:
        mujoco: Any = importlib.import_module("mujoco")
        self._mujoco = mujoco
        self.model = model if model is not None else build_model()
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.params = list(params) if params is not None else load_params()
        self.stall_nm = np.broadcast_to(np.asarray(stall_nm, float), (NUM_DOF,)).copy()
        self.grams_per_nm = grams_per_nm
        self.sensor_every = sensor_every
        m = self.model
        self._act = np.array([m.actuator(name).id for name in FINGERS])
        self._qpos = m.jnt_qposadr[m.actuator_trnid[self._act, 0]]
        self._closed = m.actuator_ctrlrange[self._act, 1]
        self._can_geom = m.geom("can").id
        self._can_body = m.body("can").id
        self._can_q = m.jnt_qposadr[m.body("can").jntadr[0]]
        self._can_v = m.jnt_dofadr[m.body("can").jntadr[0]]
        self._can_mass = float(m.body_subtreemass[self._can_body])
        self._can_inertia = float(m.body_inertia[self._can_body].max())
        self._weights = transmission(m)
        self._jac = np.zeros((3, m.nv))
        self._f6 = np.zeros(6)
        self.reset((0.3, 0.0, 0.15))

    def reset(
        self,
        can_pos: npt.ArrayLike,
        can_quat: npt.ArrayLike = (1.0, 0.0, 0.0, 0.0),
        approach: npt.ArrayLike = (0.10, 0.0, 0.0),
        arrive: float = 0.0,
        approach_s: float = 0.3,
    ) -> None:
        """Open hand; the holder brings the can from `can_pos + approach` to `can_pos`, arriving
        at `arrive` seconds. With `arrive=0` the can starts in place."""
        self._mujoco.mj_resetData(self.model, self.data)
        self.goal = np.asarray(can_pos, float)
        self.start = self.goal + np.asarray(approach, float) if arrive > 0 else self.goal.copy()
        self.arrive, self.approach_s = arrive, approach_s
        quat = np.asarray(can_quat, float)
        self.goal_quat = quat / np.linalg.norm(quat)
        self.data.qpos[self._can_q : self._can_q + 3] = self.start
        self.data.qpos[self._can_q + 3 : self._can_q + 7] = quat
        self.motor = MotorModel(self.params, [1000.0] * NUM_DOF)
        self.stalled = np.zeros(NUM_DOF, dtype=bool)
        self._hold = np.zeros(NUM_DOF)
        self.load = np.zeros(NUM_DOF)
        self.released_at: np.ndarray | None = None
        self.time = 0.0
        self._steps = 0
        self._mujoco.mj_forward(self.model, self.data)

    def command(self, targets: npt.ArrayLike, speeds: npt.ArrayLike = 1000) -> None:
        speeds = np.broadcast_to(np.asarray(speeds, float), (NUM_DOF,))
        self.motor.command(self.time, np.round(np.asarray(targets, float)), speeds)

    def release(self) -> None:
        """The holder lets go of the can."""
        self.data.xfrc_applied[self._can_body] = 0
        self.released_at = self.can_pos.copy()

    @property
    def holder_target(self) -> np.ndarray:
        if self.arrive <= 0:
            return self.goal
        frac = np.clip((self.time - self.arrive + self.approach_s) / self.approach_s, 0, 1)
        return self.start + (self.goal - self.start) * frac

    def _hold_can(self) -> None:
        mujoco, d = self._mujoco, self.data
        m, inertia = self._can_mass, self._can_inertia
        vel = d.qvel[self._can_v : self._can_v + 6]  # linear (world), angular (body)
        kd = 2 * np.sqrt(HOLD_STIFFNESS * m)
        force = HOLD_STIFFNESS * (self.holder_target - self.can_pos) - kd * vel[:3]
        norm = np.linalg.norm(force)
        if norm > HOLD_FORCE:
            force *= HOLD_FORCE / norm
        quat = d.qpos[self._can_q + 3 : self._can_q + 7]
        turn = np.zeros(3)
        mujoco.mju_subQuat(turn, self.goal_quat, quat)  # body frame
        kd_turn = 2 * np.sqrt(HOLD_TURN_STIFFNESS * inertia)
        torque = HOLD_TURN_STIFFNESS * turn - kd_turn * vel[3:]
        norm = np.linalg.norm(torque)
        if norm > HOLD_TORQUE:
            torque *= HOLD_TORQUE / norm
        d.xfrc_applied[self._can_body, :3] = force - m * self.model.opt.gravity
        d.xfrc_applied[self._can_body, 3:] = d.xmat[self._can_body].reshape(3, 3) @ torque

    def step(self, seconds: float) -> None:
        mujoco, m, d = self._mujoco, self.model, self.data
        for _ in range(max(1, round(seconds / self.dt))):
            self.time += self.dt
            if self.released_at is None:
                self._hold_can()
            ref = self.motor.step(self.time, self.dt)
            # an opening command frees a stalled actuator, like a new target on the real hand
            self.stalled &= ~(self.motor.target > self._hold + 1)
            ref = np.where(self.stalled, np.maximum(ref, self._hold), ref)
            self.motor.angle[:] = ref
            d.ctrl[self._act] = self._closed * (1000.0 - ref) / 1000.0
            mujoco.mj_step(m, d)
            self._steps += 1
            if self._steps % self.sensor_every == 0:
                self.load = self.contact_load()
                new = (~self.stalled) & (self.load > self.stall_nm)
                new &= self.motor.target < self.motor.angle
                self._hold[new] = self.motor.angle[new]
                self.stalled |= new

    def contact_load(self) -> np.ndarray:
        """Torque on each actuator from the can's contacts, N·m; positive resists closing."""
        mujoco, m, d = self._mujoco, self.model, self.data
        tau = np.zeros(m.nv)
        for i in range(d.ncon):
            c = d.contact[i]
            if self._can_geom not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(m, d, i, self._f6)
            force = c.frame.reshape(3, 3).T @ self._f6[:3]  # on geom2, world frame
            hand = c.geom1 if c.geom2 == self._can_geom else c.geom2
            if hand == c.geom1:
                force = -force
            mujoco.mj_jac(m, d, self._jac, None, c.pos, m.geom_bodyid[hand])
            tau += self._jac.T @ force
        return -(self._weights @ tau)

    @property
    def angles(self) -> np.ndarray:
        return 1000.0 - 1000.0 * self.data.qpos[self._qpos] / self._closed

    @property
    def forces(self) -> np.ndarray:
        """What the force sensors would read, in grams."""
        return self.load * self.grams_per_nm

    @property
    def can_pos(self) -> np.ndarray:
        return self.data.qpos[self._can_q : self._can_q + 3].copy()

    @property
    def drop(self) -> float:
        """How far the can has moved since the holder let go, in metres (0 before)."""
        if self.released_at is None:
            return 0.0
        return float(np.linalg.norm(self.can_pos - self.released_at))

    def render(self, camera: str = "side", size: tuple[int, int] = (400, 400)) -> np.ndarray:
        with self._mujoco.Renderer(self.model, size[1], size[0]) as r:
            r.update_scene(self.data, camera)
            return r.render()


def _quat(axis: Sequence[float], degrees: float) -> np.ndarray:
    half = np.radians(degrees) / 2
    return np.array([np.cos(half), *(np.sin(half) * np.asarray(axis, float))])


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


@dataclass
class TaskConfig:
    """Ranges sampled per episode. Positions in metres, angles in degrees, times in seconds."""

    seconds: float = 3.0
    control_hz: float = 30.0
    speed: int = 1000  # the app's teleoperation speed
    # Below z 176 mm the straight thumb's sweep crosses the can, so the thumb must rotate in
    # before the can is pressed into the palm; here all five bending actuators reach it.
    x: tuple[float, float] = (0.034, 0.042)
    y: tuple[float, float] = (-0.035, -0.005)
    z: tuple[float, float] = (0.166, 0.178)
    tilt: float = 10.0  # about x (one end higher) and about z (one end further out)
    # the can comes from the front, a little from above and from either side
    approach_x: tuple[float, float] = (0.06, 0.10)
    approach_y: tuple[float, float] = (-0.03, 0.03)
    approach_z: tuple[float, float] = (0.0, 0.04)
    arrive: tuple[float, float] = (0.3, 0.6)
    release: tuple[float, float] = (1.2, 1.8)
    stall_scale: tuple[float, float] = (0.7, 1.3)
    grams_scale: tuple[float, float] = (0.7, 1.3)
    friction: tuple[float, float] = (0.5, 1.0)  # can against rubber, not measured
    drop_limit: float = 0.03
    # a held can counts only in a grasp like the demonstrations': all four fingers and a bent
    # thumb above the app's contact threshold (grasp.py). A straight thumb also reads force
    # when the can presses on it, hence the angle limit (the demonstrations stop near 640).
    grasp_g: float = 150.0
    grasp_fingers: int = 4
    thumb_bent: float = 900.0
    # per step from arrival, per grasp part in contact (four fingers, bent thumb); without it
    # the full grasp is never found and the policy settles on one finger
    contact_reward: float = 0.1
    drop_penalty: float = 50.0  # more than a hard grip costs over an episode
    force_penalty: float = 0.2  # per step, per 1000 g summed over the bending actuators
    smooth_penalty: float = 0.5  # per step, sum of squared target changes / 1000


class HandoverTask:
    """Episode: the can is handed over, the holder lets go, the hand must keep it gently.

    Observation (18): angles / 1000, forces / 1000 g, previous targets / 1000; the same
    readings the physical hand gives. Action (6): targets in [-1, 1], mapped to 0..1000.
    Reward per step: +1 while the released can stays within `drop_limit` in a grasp (thumb
    bend below `thumb_bent` and `grasp_fingers` fingers above `grasp_g`), minus
    `force_penalty` per 1000 g of bending-actuator force and `smooth_penalty` times the
    squared target change, plus `contact_reward` per grasp part in contact once the can has
    arrived. A dropped can costs `drop_penalty` and ends the episode.
    """

    OBS_SIZE = 3 * NUM_DOF
    ACTION_SIZE = NUM_DOF

    def __init__(self, config: TaskConfig | None = None, seed: int | None = None) -> None:
        self.config = config or TaskConfig()
        self.sim = Handover()
        self.rng = np.random.default_rng(seed)
        self._targets = np.full(NUM_DOF, 1000.0)
        self._release_t = np.inf

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, r = self.config, self.rng
        pos = [r.uniform(*c.x), r.uniform(*c.y), r.uniform(*c.z)]
        quat = _mul(
            _quat((1, 0, 0), r.uniform(-c.tilt, c.tilt)),
            _quat((0, 0, 1), r.uniform(-c.tilt, c.tilt)),
        )
        approach = [r.uniform(*c.approach_x), r.uniform(*c.approach_y), r.uniform(*c.approach_z)]
        self.sim.stall_nm[:] = STALL_NM * r.uniform(*c.stall_scale)
        self.sim.grams_per_nm = GRAMS_PER_NM * r.uniform(*c.grams_scale)
        self.sim.model.geom_friction[self.sim._can_geom, 0] = r.uniform(*c.friction)
        self.sim.reset(pos, quat, approach=approach, arrive=r.uniform(*c.arrive))
        self._release_t = r.uniform(*c.release)
        self._targets = np.full(NUM_DOF, 1000.0)
        self.peak = 0.0
        return self._obs(), {"can_pos": np.array(pos), "release_at": self._release_t}

    def _obs(self) -> np.ndarray:
        s = self.sim
        return np.concatenate([s.angles, s.forces, self._targets]).astype(np.float32) / 1000.0

    def step(self, action: npt.ArrayLike) -> tuple[np.ndarray, float, bool, bool, dict]:
        c, s = self.config, self.sim
        previous = self._targets
        self._targets = (np.clip(np.asarray(action, float), -1, 1) + 1) * 500.0
        s.command(self._targets, c.speed)
        s.step(1.0 / c.control_hz)
        if s.released_at is None and s.time >= self._release_t:
            s.release()
        forces = s.forces
        grip = float(np.clip(forces[BENDING], 0, None).sum())
        self.peak = max(self.peak, grip)
        touching = forces > c.grasp_g
        thumb = bool(touching[4]) and s.angles[4] < c.thumb_bent
        grasp = thumb and int(touching[:4].sum()) >= c.grasp_fingers
        dropped = s.drop > c.drop_limit
        reward = -c.force_penalty * grip / 1000.0
        reward -= c.smooth_penalty * float((((self._targets - previous) / 1000.0) ** 2).sum())
        held = s.released_at is not None and not dropped and grasp
        if s.time >= s.arrive and not dropped:
            reward += c.contact_reward * (int(touching[:4].sum()) + int(thumb))
        if dropped:
            reward -= c.drop_penalty
        elif held:
            reward += 1.0
        truncated = s.time >= c.seconds - 1e-9
        info = {"held": held, "grasp": grasp, "grip_g": grip, "peak_g": self.peak}
        if dropped or truncated:
            info["success"] = held
        return self._obs(), reward, dropped, truncated and not dropped, info
