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
# Critically damped about every axis at this rate. Scaling stiffness and damping by the largest
# inertia alone made the spin about the can's own axis unstable at 2 ms (k_d·dt/I = 2.6).
HOLD_TURN_RATE = 133.0  # rad/s, sqrt(0.3 N·m/rad / the largest inertia)
HOLD_TORQUE = 0.05  # N·m
BENDING = slice(0, 5)  # actuators whose force reading means contact (not thumb_rotate)
PADS = ("little_pad", "ring_pad", "middle_pad", "index_pad", "thumb_pad")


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


def can_inertia(model: Any) -> np.ndarray:
    """The can's inertia matrix in its body frame (the frame of the free joint's rotation)."""
    mujoco: Any = importlib.import_module("mujoco")
    body = model.body("can").id
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[body])
    rot = rot.reshape(3, 3)
    return rot @ np.diag(model.body_inertia[body]) @ rot.T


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
        self._pads = np.array([m.geom(name).id for name in PADS])
        self._can_body = m.body("can").id
        self._can_q = m.jnt_qposadr[m.body("can").jntadr[0]]
        self._can_v = m.jnt_dofadr[m.body("can").jntadr[0]]
        self._can_mass = float(m.body_subtreemass[self._can_body])
        self._can_inertia = can_inertia(m)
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
        torque = inertia @ (HOLD_TURN_RATE**2 * turn - 2 * HOLD_TURN_RATE * vel[3:])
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
    def can_axis(self) -> np.ndarray:
        axis = self.data.geom_xmat[self._can_geom].reshape(3, 3)[:, 2]
        return axis if axis[1] >= 0 else -axis  # the can is symmetric end to end

    @property
    def can_velocity(self) -> np.ndarray:
        return self.data.qvel[self._can_v : self._can_v + 3].copy()

    def pad_distances(self) -> np.ndarray:
        """Distance from each finger pad (little … thumb) to the can's surface, metres."""
        offset = self.data.geom_xpos[self._pads] - self.can_pos
        axis = self.can_axis
        along = offset @ axis
        radial = np.linalg.norm(offset - np.outer(along, axis), axis=1)
        outside_r = np.maximum(radial - CAN_RADIUS, 0.0)
        outside_a = np.maximum(np.abs(along) - CAN_LENGTH / 2, 0.0)
        return np.hypot(outside_r, outside_a)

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
    """Ranges sampled per episode. Positions in metres, angles in degrees, times in seconds.

    Not every sample can be grasped by this hand; `feasible` tells which seeds can, and
    training draws from those.
    """

    seconds: float = 3.0
    control_hz: float = 30.0
    speed: int = 1000  # the app's teleoperation speed
    x: tuple[float, float] = (0.030, 0.050)
    y: tuple[float, float] = (-0.045, 0.005)
    z: tuple[float, float] = (0.160, 0.196)
    # degrees about x (positive: the index end higher) and about z (one end further out)
    tilt_x: tuple[float, float] = (-15.0, 15.0)
    tilt_z: tuple[float, float] = (-20.0, 20.0)
    # where the can comes from, relative to where it ends up
    approach_x: tuple[float, float] = (0.05, 0.12)
    approach_y: tuple[float, float] = (-0.05, 0.05)
    approach_z: tuple[float, float] = (-0.02, 0.06)
    arrive: tuple[float, float] = (0.3, 0.6)
    release: tuple[float, float] = (1.2, 1.8)
    stall_scale: tuple[float, float] = (0.7, 1.3)
    grams_scale: tuple[float, float] = (0.7, 1.3)
    friction: tuple[float, float] = (0.5, 1.0)  # can against rubber, not measured
    drop_limit: float = 0.03
    # a held can counts only in a grasp like the demonstrations': all four fingers and the
    # thumb, bent and rotated in (demonstrations: 638 and 36), above the app's contact
    # threshold (grasp.py). A straight thumb also reads force when the can presses on it.
    grasp_g: float = 150.0
    grasp_fingers: int = 4
    thumb_bent: float = 900.0
    thumb_in: float = 400.0
    # dense terms, so the policy is not left to find a full grasp by chance
    reach_reward: float = 0.2  # per step, scaled by how close the five pads are to the can
    reach_scale: float = 0.02  # metres; a pad this far away earns about a quarter
    # per step once the can has arrived, times the share of the seven grasp parts met (four
    # fingers; thumb force, bent, rotated in). With 0.1 per contact the policy settled on a
    # straight thumb under the can as a shelf, with nothing closed.
    grasp_reward: float = 0.6
    drop_penalty: float = 50.0
    force_penalty: float = 0.2  # per step, per 1000 g summed over the bending actuators
    smooth_penalty: float = 0.5  # per step, sum of squared target changes / 1000


@dataclass(frozen=True)
class Episode:
    """One sampled handover: where the can ends up, how it comes, and the randomised physics."""

    pos: np.ndarray
    quat: np.ndarray
    approach: np.ndarray
    stall_scale: float
    grams_scale: float
    friction: float
    arrive: float
    release: float


def sample_episode(config: TaskConfig, rng: np.random.Generator) -> Episode:
    c, r = config, rng
    pos = np.array([r.uniform(*c.x), r.uniform(*c.y), r.uniform(*c.z)])
    quat = _mul(
        _quat((1, 0, 0), r.uniform(*c.tilt_x)),
        _quat((0, 0, 1), r.uniform(*c.tilt_z)),
    )
    approach = np.array(
        [r.uniform(*c.approach_x), r.uniform(*c.approach_y), r.uniform(*c.approach_z)]
    )
    stall_scale, grams_scale, friction = (
        r.uniform(*c.stall_scale),
        r.uniform(*c.grams_scale),
        r.uniform(*c.friction),
    )
    return Episode(
        pos,
        quat,
        approach,
        stall_scale,
        grams_scale,
        friction,
        r.uniform(*c.arrive),
        r.uniform(*c.release),
    )


# (thumb rotate while the can comes, closing speed): grips tried to decide whether a sampled
# handover can be grasped at all. Thumb fully in 0.2 s after arrival, then everything closes.
FEASIBILITY_GRIPS = ((500, 1000), (300, 1000), (700, 1000), (500, 300), (1000, 1000), (300, 300))


def scripted_targets(task: HandoverTask, pre_rotate: float) -> list[float]:
    s = task.sim
    if s.time < s.arrive:
        return [1000.0] * 5 + [pre_rotate]
    if s.time < s.arrive + 0.2:
        return [1000.0] * 5 + [36.0]
    return [0.0] * 5 + [36.0]


def feasible(task: HandoverTask, seed: int) -> bool:
    """Whether one of `FEASIBILITY_GRIPS` holds the can of episode `seed` (uses the arrival
    time, which the policy does not see)."""
    speed = task.config.speed
    try:
        for pre_rotate, task.config.speed in FEASIBILITY_GRIPS:
            task.reset(seed=seed)
            done, info = False, {}
            while not done:
                action = np.asarray(scripted_targets(task, pre_rotate)) / 500.0 - 1.0
                _, _, terminated, truncated, info = task.step(action)
                done = terminated or truncated
            if info["success"]:
                return True
        return False
    finally:
        task.config.speed = speed


class HandoverTask:
    """Episode: the can is handed over, the holder lets go, the hand must keep it gently.

    Observation (34): angles / 1000, forces / 1000 g, previous targets / 1000 (what the
    physical hand reports), then what the simulation knows about the can: its position
    relative to the palm (dm), its axis, its velocity (m/s), each pad's distance to it
    (/ 5 cm), whether the holder has let go, and the time / `seconds`. Action (6): targets in
    [-1, 1], mapped to 0..1000. Reward per step: `reach_reward` × the pads' mean closeness,
    `grasp_reward` × the share of grasp parts met after arrival, +1 while the released can
    stays within `drop_limit` in a grasp, minus `force_penalty` per 1000 g and
    `smooth_penalty` × the squared target change; a drop costs `drop_penalty` and ends the
    episode.
    """

    OBS_SIZE = 3 * NUM_DOF + 3 + 3 + 3 + 5 + 2
    ACTION_SIZE = NUM_DOF

    def __init__(self, config: TaskConfig | None = None, seed: int | None = None) -> None:
        self.config = config or TaskConfig()
        self.sim = Handover()
        self.rng = np.random.default_rng(seed)
        self._targets = np.full(NUM_DOF, 1000.0)
        self._release_t = np.inf
        self._palm = self.sim.model.body("palm").id

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        e = sample_episode(self.config, self.rng)
        self.sim.stall_nm[:] = STALL_NM * e.stall_scale
        self.sim.grams_per_nm = GRAMS_PER_NM * e.grams_scale
        self.sim.model.geom_friction[self.sim._can_geom, 0] = e.friction
        self.sim.reset(e.pos, e.quat, approach=e.approach, arrive=e.arrive)
        self._release_t = e.release
        self._targets = np.full(NUM_DOF, 1000.0)
        self.peak = 0.0
        return self._obs(), {"can_pos": e.pos, "release_at": e.release}

    def _obs(self) -> np.ndarray:
        s = self.sim
        hand = np.concatenate([s.angles, s.forces, self._targets]) / 1000.0
        can = np.concatenate(
            [
                (s.can_pos - s.data.xpos[self._palm]) * 10.0,
                s.can_axis,
                s.can_velocity,
                s.pad_distances() / 0.05,
                [float(s.released_at is not None), s.time / self.config.seconds],
            ]
        )
        return np.concatenate([hand, can]).astype(np.float32)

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
        thumb = bool(touching[4]) and s.angles[4] < c.thumb_bent and s.angles[5] < c.thumb_in
        grasp = thumb and int(touching[:4].sum()) >= c.grasp_fingers
        dropped = s.drop > c.drop_limit
        closeness = float(np.mean(1.0 - np.tanh(s.pad_distances() / c.reach_scale)))
        reward = c.reach_reward * closeness
        parts = [*touching[:4], touching[4], s.angles[4] < c.thumb_bent, s.angles[5] < c.thumb_in]
        if s.time >= s.arrive:
            reward += c.grasp_reward * float(np.mean(parts))
        reward -= c.force_penalty * grip / 1000.0
        reward -= c.smooth_penalty * float((((self._targets - previous) / 1000.0) ** 2).sum())
        held = s.released_at is not None and not dropped and grasp
        if dropped:
            reward -= c.drop_penalty
        elif held:
            reward += 1.0
        truncated = s.time >= c.seconds - 1e-9
        info = {"held": held, "grasp": grasp, "grip_g": grip, "peak_g": self.peak}
        if dropped or truncated:
            info["success"] = held
        return self._obs(), reward, dropped, truncated and not dropped, info
