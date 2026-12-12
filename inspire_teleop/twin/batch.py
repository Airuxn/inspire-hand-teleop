"""`Handover` for thousands of worlds at once on the GPU (MuJoCo Warp, state in torch).

Same model, motor model, holder, stall latch and contact load as `handover.Handover`, stepped
in parallel. The timestep is 2 ms instead of 1 ms: on the CPU twin that changes the can-close
stop angles by at most 6 units (thumb rotate 33) and keeps the scripted grip's success, while
4 ms moves the stop angles by up to 150 units (docs/twin.md). Noslip stays on: without it the
scripted grip holds 35 of 400 feasible handovers instead of 253.

Needs `mujoco-warp`, `warp-lang` and `torch` with CUDA (see inspire_teleop/learning/train_grasp.py).
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import fields
from typing import Any

import numpy as np

from ..driver import FINGERS, NUM_DOF
from .handover import (
    CAN_LENGTH,
    CAN_RADIUS,
    GRAMS_PER_NM,
    HOLD_FORCE,
    HOLD_STIFFNESS,
    HOLD_TORQUE,
    HOLD_TURN_RATE,
    OPEN,
    PADS,
    SIDE_NORMAL,
    STALL_NM,
    THUMB_SIDE_SHARE,
    build_model,
    can_inertia,
    geom_fingers,
    hand_qpos,
    transmission,
)
from .motor import MotorParams, load_params

TIMESTEP = 0.002
SENSOR_EVERY = 2  # physics steps between force readings (4 ms; the CPU twin: 5 ms)
QUEUE = 3  # commands in flight: dead times are at most 50 ms, commands come every 34 ms


def _quat_mul(a: Any, b: Any) -> Any:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return importlib.import_module("torch").stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        -1,
    )


def _rotate(q: Any, v: Any) -> Any:
    """Rotate `v` by the unit quaternion `q` (w, x, y, z)."""
    torch = importlib.import_module("torch")
    w, u = q[..., :1], q[..., 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def _sub_quat(qa: Any, qb: Any) -> Any:
    """`mju_subQuat`: the rotation vector from qb to qa, in qb's frame."""
    torch = importlib.import_module("torch")
    conj = qb * torch.tensor([1.0, -1.0, -1.0, -1.0], device=qb.device)
    q = _quat_mul(conj, qa)
    q = torch.where(q[..., :1] < 0, -q, q)
    sin = q[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sin, q[..., :1])
    return torch.where(sin > 1e-9, q[..., 1:] * angle / sin.clamp_min(1e-9), 2 * q[..., 1:])


class BatchHandover:
    """`nworld` handovers on `device`. Commands and angles in hand units, forces in grams."""

    def __init__(
        self,
        nworld: int,
        device: str = "cuda:0",
        params: Sequence[MotorParams] | None = None,
        nconmax: int = 48,
        njmax: int = 256,
    ) -> None:
        mujoco: Any = importlib.import_module("mujoco")
        torch: Any = importlib.import_module("torch")
        wp: Any = importlib.import_module("warp")
        mjw: Any = importlib.import_module("mujoco_warp")
        self._torch, self._wp, self._mjw = torch, wp, mjw
        wp.init()
        self.n, self.device = nworld, device
        m = build_model()
        m.opt.timestep = TIMESTEP
        self.mjm = m
        self.dt = TIMESTEP
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(m)
            self.d = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
            friction = np.tile(m.geom_friction[None], (nworld, 1, 1)).astype(np.float32)
            self.m.geom_friction = wp.array(friction, dtype=wp.vec3)
        t = wp.to_torch
        self.qpos, self.qvel, self.ctrl = t(self.d.qpos), t(self.d.qvel), t(self.d.ctrl)
        self.xfrc = t(self.d.xfrc_applied)
        self.xpos, self.xquat = t(self.d.xpos), t(self.d.xquat)
        self.geom_xpos, self.geom_xquat = t(self.d.geom_xpos), t(self.d.geom_xquat)
        self.xanchor, self.xaxis = t(self.d.xanchor), t(self.d.xaxis)
        self.friction = t(self.m.geom_friction)
        self._efc = {
            "geom": t(self.d.contact.geom),
            "pos": t(self.d.contact.pos),
            "frame": t(self.d.contact.frame),
            "world": t(self.d.contact.worldid),
            "nacon": t(self.d.nacon),
        }
        naconmax = self._efc["geom"].shape[0]
        with wp.ScopedDevice(device):
            self._ids = wp.array(np.arange(naconmax, dtype=np.int32))
            self._force_wp = wp.zeros(naconmax, dtype=wp.spatial_vector)
        self._force = t(self._force_wp)

        f32 = {"device": device, "dtype": torch.float32}
        self._act = torch.tensor([m.actuator(name).id for name in FINGERS], device=device)
        self._qadr = torch.tensor(
            m.jnt_qposadr[m.actuator_trnid[self._act.cpu().numpy(), 0]], device=device
        )
        self._closed = torch.tensor(m.actuator_ctrlrange[self._act.cpu().numpy(), 1], **f32)
        self.can_geom = m.geom("can").id
        self.can_body = m.body("can").id
        self._can_q = int(m.jnt_qposadr[m.body("can").jntadr[0]])
        self._can_v = int(m.jnt_dofadr[m.body("can").jntadr[0]])
        self._can_mass = float(m.body_subtreemass[self.can_body])
        self._can_inertia = torch.tensor(can_inertia(m), **f32)
        self._pads = torch.tensor([m.geom(name).id for name in PADS], device=device)
        self.palm = m.body("palm").id
        self._gravity = torch.tensor(m.opt.gravity, **f32)
        self._weights = torch.tensor(transmission(m), **f32)  # (actuator, dof)
        # hinge joints of the hand and, per body, which of them move it
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self._jnt = torch.tensor(hinges, device=device)
        self._jnt_dof = torch.tensor(m.jnt_dofadr[hinges], device=device)
        moves = np.zeros((m.nbody, len(hinges)), np.float32)
        for b in range(m.nbody):
            body = b
            while body > 0:
                for k, j in enumerate(hinges):
                    if m.jnt_bodyid[j] == body:
                        moves[b, k] = 1.0
                body = m.body_parentid[body]
        self._moves = torch.tensor(moves, device=device)
        self._geom_body = torch.tensor(m.geom_bodyid, device=device)
        self._finger = torch.tensor(geom_fingers(m), device=device)

        p = params if params is not None else load_params()
        self._p = {
            f.name: torch.tensor([getattr(x, f.name) for x in p], **f32)
            for f in fields(MotorParams)
        }
        n, k = nworld, NUM_DOF
        self.time = torch.zeros(n, device=device, dtype=torch.float64)
        self.angle = torch.full((n, k), 1000.0, **f32)
        self.vel = torch.zeros((n, k), **f32)
        self.target = torch.full((n, k), 1000.0, **f32)
        self.speed = torch.full((n, k), 1000.0, **f32)
        self.closing = torch.zeros((n, k), device=device, dtype=torch.bool)
        self._apply_at = torch.full((n, QUEUE, k), np.inf, device=device, dtype=torch.float64)
        self._q_target = torch.zeros((n, QUEUE, k), **f32)
        self._q_speed = torch.zeros((n, QUEUE, k), **f32)
        self.stalled = torch.zeros((n, k), device=device, dtype=torch.bool)
        self.hold = torch.zeros((n, k), **f32)
        self.load = torch.zeros((n, k), **f32)
        self.stall_nm = torch.full((n, 1), STALL_NM, **f32)
        self.grams_per_nm = torch.full((n, 1), GRAMS_PER_NM, **f32)
        self.released = torch.zeros(n, device=device, dtype=torch.bool)
        self.released_at = torch.zeros((n, 3), **f32)
        self.goal = torch.zeros((n, 3), **f32)
        self.start = torch.zeros((n, 3), **f32)
        self.goal_quat = torch.zeros((n, 4), **f32)
        self.arrive = torch.zeros(n, **f32)
        self.approach_s = 0.3
        # share of the holder's pull left after release (a training curriculum; 0 = real)
        self.support = torch.zeros(n, **f32)
        self._steps = torch.zeros(n, device=device, dtype=torch.int64)
        self._reset_wp = wp.zeros(n, dtype=bool, device=device)
        self._reset_mask = t(self._reset_wp)

    def reset(
        self,
        mask: Any,
        can_pos: Any,
        can_quat: Any,
        approach: Any,
        arrive: Any,
        stall_scale: Any,
        grams_scale: Any,
        friction: Any,
        start: Sequence[float] = OPEN,
    ) -> None:
        """Reset the worlds in `mask` (bool, nworld); the other arguments have one row per world
        in `mask`. The hand in `start` (hand units); the holder brings the can from
        `can_pos + approach` to `can_pos`, arriving at `arrive` seconds."""
        torch = self._torch
        self._reset_mask.copy_(mask)
        self._mjw.reset_data(self.m, self.d, reset=self._reset_wp)
        idx = mask.nonzero().squeeze(1)
        start_t = torch.tensor(start, device=self.device, dtype=torch.float32)
        self.qpos[idx] += torch.tensor(
            hand_qpos(self.mjm, start), device=self.device, dtype=self.qpos.dtype
        )
        quat = can_quat / can_quat.norm(dim=-1, keepdim=True)
        self.goal[idx] = can_pos
        self.start[idx] = can_pos + approach
        self.goal_quat[idx] = quat
        self.arrive[idx] = arrive
        self.qpos[idx, self._can_q : self._can_q + 3] = self.start[idx]
        self.qpos[idx, self._can_q + 3 : self._can_q + 7] = quat
        self.friction[idx, self.can_geom, 0] = friction
        self.stall_nm[idx, 0] = STALL_NM * stall_scale
        self.grams_per_nm[idx, 0] = GRAMS_PER_NM * grams_scale
        self.angle[idx] = start_t
        self.target[idx] = start_t
        self.speed[idx] = 1000.0
        for name in ("vel", "hold", "load"):
            getattr(self, name)[idx] = 0.0
        self.closing[idx] = False
        self.stalled[idx] = False
        self.released[idx] = False
        self._apply_at[idx] = torch.inf
        self.time[idx] = 0.0
        self._steps[idx] = 0
        self._mjw.kinematics(self.m, self.d)

    def command(self, targets: Any, speeds: Any) -> None:
        """Targets and speeds (nworld, 6), written now; each actuator reacts after its dead time."""
        torch = self._torch
        self._apply_at = torch.roll(self._apply_at, -1, 1)
        self._q_target = torch.roll(self._q_target, -1, 1)
        self._q_speed = torch.roll(self._q_speed, -1, 1)
        self._apply_at[:, -1] = self.time[:, None] + self._p["dead_time"].double()
        self._q_target[:, -1] = torch.round(targets)
        self._q_speed[:, -1] = speeds

    def release(self, mask: Any) -> None:
        """The holder lets go of the can in the worlds in `mask`."""
        new = mask & ~self.released
        self.released_at[new] = self.can_pos[new]
        self.released |= new

    def _motor_step(self) -> Any:
        torch, p = self._torch, self._p
        for k in range(QUEUE):
            due = self._apply_at[:, k] <= self.time[:, None]
            changed = due & (self._q_target[:, k] != self.target)
            self.closing = torch.where(changed, self._q_target[:, k] < self.angle, self.closing)
            self.target = torch.where(due, self._q_target[:, k], self.target)
            self.speed = torch.where(due, self._q_speed[:, k], self.speed)
            self._apply_at[:, k] = torch.where(due, torch.inf, self._apply_at[:, k])
        goal = torch.clamp(
            self.target + torch.where(self.closing, p["bias_close"], p["bias_open"]), 0, 1000
        )
        err = goal - self.angle
        v_max = torch.where(
            err < 0,
            torch.minimum(p["gain_close"] * self.speed, p["v_max_close"]),
            torch.minimum(p["gain_open"] * self.speed, p["v_max_open"]),
        )
        v_des = torch.sign(err) * torch.minimum(v_max, p["stop_gain"] * err.abs())
        self.vel = self.vel + (v_des - self.vel) * torch.clamp(self.dt / p["accel_tau"], max=1.0)
        return torch.clamp(self.angle + self.vel * self.dt, 0.0, 1000.0)

    def holder_target(self) -> Any:
        frac = ((self.time.float() - self.arrive + self.approach_s) / self.approach_s).clamp(0, 1)
        return self.start + (self.goal - self.start) * frac[:, None]

    def _hold_can(self) -> None:
        torch = self._torch
        m, rate = self._can_mass, HOLD_TURN_RATE
        vel = self.qvel[:, self._can_v : self._can_v + 6]
        kd = 2 * np.sqrt(HOLD_STIFFNESS * m)
        force = HOLD_STIFFNESS * (self.holder_target() - self.can_pos) - kd * vel[:, :3]
        force = force * (HOLD_FORCE / force.norm(dim=-1, keepdim=True).clamp_min(HOLD_FORCE))
        quat = self.qpos[:, self._can_q + 3 : self._can_q + 7]
        turn = _sub_quat(self.goal_quat, quat)
        torque = (rate**2 * turn - 2 * rate * vel[:, 3:]) @ self._can_inertia.T
        torque = torque * (HOLD_TORQUE / torque.norm(dim=-1, keepdim=True).clamp_min(HOLD_TORQUE))
        world_torque = _rotate(self.xquat[:, self.can_body], torque)
        wrench = torch.cat([force - m * self._gravity, world_torque], -1)
        share = torch.where(self.released, self.support, 1.0)[:, None]
        self.xfrc[:, self.can_body] = wrench * share

    def step(self, seconds: float) -> None:
        torch = self._torch
        for _ in range(max(1, round(seconds / self.dt))):
            self.time += self.dt
            self._hold_can()
            ref = self._motor_step()
            self.stalled &= ~(self.target > self.hold + 1)
            ref = torch.where(self.stalled, torch.maximum(ref, self.hold), ref)
            self.angle = ref
            self.ctrl[:, self._act] = self._closed * (1000.0 - ref) / 1000.0
            self._mjw.step(self.m, self.d)
            self._steps += 1
            reading = (self._steps % SENSOR_EVERY == 0)[:, None]
            self.load = torch.where(reading, self.contact_load(), self.load)
            new = reading & ~self.stalled & (self.load > self.stall_nm)
            new &= self.target < self.angle
            self.hold = torch.where(new, self.angle, self.hold)
            self.stalled |= new

    def contact_load(self) -> Any:
        """Torque on each actuator from the can's contacts, N·m; positive resists closing."""
        torch, e = self._torch, self._efc
        self._mjw.contact_force(self.m, self.d, self._ids, True, self._force_wp)
        geom = e["geom"]
        valid = torch.arange(geom.shape[0], device=self.device) < e["nacon"][0]
        on_can = valid & ((geom[:, 0] == self.can_geom) | (geom[:, 1] == self.can_geom))
        hand_first = geom[:, 1] == self.can_geom
        hand = torch.where(hand_first, geom[:, 0], geom[:, 1]).clamp_min(0)
        force = self._force[:, :3]  # on geom[1], world frame
        force = torch.where(hand_first[:, None], -force, force) * on_can[:, None]
        world = e["world"].long().clamp(0, self.n - 1)
        anchor = self.xanchor[world][:, self._jnt]  # (contact, hinge, 3)
        axis = self.xaxis[world][:, self._jnt]
        arm = e["pos"][:, None, :] - anchor
        jt = (torch.linalg.cross(axis, arm) * force[:, None, :]).sum(-1)
        jt = jt * self._moves[self._geom_body[hand]]
        tau_hinge = torch.zeros((self.n, len(self._jnt)), device=self.device)
        tau_hinge.index_add_(0, world, jt)
        tau = torch.zeros((self.n, self._weights.shape[1]), device=self.device)
        tau[:, self._jnt_dof] = tau_hinge
        return -(tau @ self._weights.T)

    def thumb_under(self) -> Any:
        """`Handover.thumb_under` for every world (bool, nworld)."""
        torch, e = self._torch, self._efc
        self._mjw.contact_force(self.m, self.d, self._ids, True, self._force_wp)
        geom = e["geom"]
        valid = torch.arange(geom.shape[0], device=self.device) < e["nacon"][0]
        on_can = valid & ((geom[:, 0] == self.can_geom) | (geom[:, 1] == self.can_geom))
        hand = torch.where(geom[:, 1] == self.can_geom, geom[:, 0], geom[:, 1]).clamp_min(0)
        finger = torch.where(on_can, self._finger[hand], -1)
        world = e["world"].long().clamp(0, self.n - 1)
        weight = self._force[:, :3].norm(dim=-1) * on_can
        axis, offset = self.can_axis[world], e["pos"] - self.can_pos[world]
        radial = offset - (offset * axis).sum(-1, keepdim=True) * axis
        normal_along = (e["frame"][:, 0] * axis).sum(-1).abs()
        thumb, index = finger == 4, finger == 3

        def per_world(x: Any) -> Any:
            out = torch.zeros((self.n, *x.shape[1:]), device=self.device)
            return out.index_add_(0, world, x.float())

        total = per_world(weight * thumb)
        side = per_world(weight * (thumb & (normal_along < SIDE_NORMAL)))
        thumb_dir = per_world((weight * thumb)[:, None] * radial)
        index_dir = per_world((weight * index)[:, None] * radial)
        opposed = (thumb_dir * index_dir).sum(-1) < 0
        has_index = per_world(index) > 0
        return (total > 0) & has_index & (side >= THUMB_SIDE_SHARE * total) & opposed

    @property
    def angles(self) -> Any:
        return 1000.0 - 1000.0 * self.qpos[:, self._qadr] / self._closed

    @property
    def forces(self) -> Any:
        return self.load * self.grams_per_nm

    @property
    def can_pos(self) -> Any:
        return self.qpos[:, self._can_q : self._can_q + 3]

    @property
    def can_axis(self) -> Any:
        z = self._torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.n, 3)
        axis = _rotate(self.geom_xquat[:, self.can_geom], z)
        return self._torch.where(axis[:, 1:2] >= 0, axis, -axis)

    @property
    def can_velocity(self) -> Any:
        return self.qvel[:, self._can_v : self._can_v + 3]

    def pad_distances(self) -> Any:
        torch = self._torch
        offset = self.geom_xpos[:, self._pads] - self.can_pos[:, None]
        axis = self.can_axis[:, None]
        along = (offset * axis).sum(-1)
        radial = (offset - along[..., None] * axis).norm(dim=-1)
        outside_r = (radial - CAN_RADIUS).clamp_min(0.0)
        outside_a = (along.abs() - CAN_LENGTH / 2).clamp_min(0.0)
        return torch.hypot(outside_r, outside_a)

    @property
    def drop(self) -> Any:
        d = (self.can_pos - self.released_at).norm(dim=-1)
        return self._torch.where(self.released, d, 0.0)
