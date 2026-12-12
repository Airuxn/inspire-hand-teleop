"""The handover task on `BatchHandover`: one synchronised episode in every world.

The policy sees the same 34 values as `HandoverTask` (so a policy trained here also runs on
the CPU twin and its observation layout stays the same); the critic also sees what the
simulation knows and the hand does not (`PRIVILEGED_SIZE` more values).

On top of `HandoverTask`'s reward, each episode has a target grasp: the finger angles in
which one of the scripted grips held this handover's can (`scripted_outcomes`). After the
can arrives, the policy earns `mimic_reward` × how close its angles are to that pose; how and
when it gets there is up to the policy. Two curriculum knobs, set per episode by the trainer:
`support`, the share of the holder's pull (spring and weight) left after release, and
`drop_scale`, the share of the drop penalty that applies.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..driver import NUM_DOF
from .batch import BatchHandover
from .handover import BENDING, FEASIBILITY_GRIPS, HandoverTask, TaskConfig, sample_episode


@dataclass
class GraspConfig:
    # per step after arrival, times the mean closeness to the target angle over the five
    # bending actuators, each counted only while it presses on the can: the target angles are
    # where the fingers meet the can, and without the gate a policy earned them by stopping
    # there without force
    mimic_reward: float = 0.4
    mimic_scale: float = 150.0  # hand units; an angle this far off earns about a third
    # `TaskConfig.force_penalty` applies only to force above this, per actuator: on the whole
    # grip it cost the scripted grip 48 per episode against 34 for holding the can
    force_budget: float = 1000.0  # g


class BatchTask:
    OBS_SIZE = HandoverTask.OBS_SIZE
    PRIVILEGED_SIZE = 5 + NUM_DOF + 1 + 1 + 3 + 3

    def __init__(
        self,
        nworld: int,
        config: TaskConfig | None = None,
        grasp: GraspConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self._torch = importlib.import_module("torch")
        self.config = config or TaskConfig()
        self.grasp = grasp or GraspConfig()
        self.sim = BatchHandover(nworld, device)
        self.n, self.device = nworld, device
        self._substeps = max(1, round(1.0 / self.config.control_hz / self.sim.dt))
        # as HandoverTask: the episode ends at the first control step at or past `seconds`
        self.steps = int(np.ceil((self.config.seconds - 1e-9) / (self._substeps * self.sim.dt)))
        torch, n = self._torch, nworld
        f32 = {"device": device, "dtype": torch.float32}
        self.targets = torch.full((n, NUM_DOF), 1000.0, **f32)
        self.pose = torch.zeros((n, NUM_DOF), **f32)
        self.release_t = torch.zeros(n, **f32)
        self.scales = torch.zeros((n, 3), **f32)
        self.dropped = torch.zeros(n, dtype=torch.bool, device=device)
        self.touched_early = torch.zeros(n, dtype=torch.bool, device=device)
        self.pinched = torch.zeros(n, dtype=torch.bool, device=device)
        self.peak = torch.zeros(n, **f32)
        self.drop_scale = 1.0

    def _tensor(self, rows: Sequence[Any]) -> Any:
        return self._torch.tensor(np.array(rows), device=self.device, dtype=self._torch.float32)

    def reset(
        self,
        seeds: Sequence[int],
        poses: Any | None = None,
        support: float = 0.0,
        drop_scale: float = 1.0,
    ) -> tuple[Any, Any]:
        """Start an episode in every world, `seeds[i]` in world i (as `HandoverTask.reset`).
        `poses` (nworld, 6): each episode's target grasp, or None for no mimic reward."""
        assert len(seeds) == self.n
        torch, c = self._torch, self.config
        eps = [sample_episode(c, np.random.default_rng(int(s))) for s in seeds]
        t = self._tensor
        scales = t([[e.stall_scale, e.grams_scale, e.friction] for e in eps])
        self.sim.reset(
            torch.ones(self.n, dtype=torch.bool, device=self.device),
            t([e.pos for e in eps]),
            t([e.quat for e in eps]),
            t([e.approach for e in eps]),
            t([e.arrive for e in eps]),
            scales[:, 0],
            scales[:, 1],
            scales[:, 2],
            start=c.ready,
        )
        self.scales = scales
        self.release_t = t([e.release for e in eps])
        self.targets[:] = torch.tensor(c.ready, device=self.device)
        self.touched_early.zero_()
        self.pinched.zero_()
        self.pose = poses if poses is not None else torch.full_like(self.targets, np.nan)
        self.dropped.zero_()
        self.peak.zero_()
        self.sim.support.fill_(support)
        self.drop_scale = drop_scale
        return self.observe()

    def observe(self) -> tuple[Any, Any]:
        """(policy observation (n, 34) as `HandoverTask._obs`, privileged extras (n, 19))."""
        torch, s, c = self._torch, self.sim, self.config
        palm = s.xpos[:, s.palm]
        t = s.time.float()
        obs = torch.cat(
            [
                s.angles / 1000.0,
                s.forces / 1000.0,
                self.targets / 1000.0,
                (s.can_pos - palm) * 10.0,
                s.can_axis,
                s.can_velocity,
                s.pad_distances() / 0.05,
                s.released.float()[:, None],
                (t / c.seconds)[:, None],
            ],
            -1,
        )
        pose = torch.nan_to_num(self.pose, nan=1000.0)
        priv = torch.cat(
            [
                ((s.arrive - t) / c.seconds)[:, None],
                ((self.release_t - t) / c.seconds)[:, None],
                self.scales,
                pose / 1000.0,
                (s.drop * 10.0)[:, None],
                s.support[:, None],
                (s.holder_target() - palm) * 10.0,
                s.qvel[:, s._can_v + 3 : s._can_v + 6] * 0.1,
            ],
            -1,
        )
        return obs, priv

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Action (n, 6) in [-1, 1]. Returns obs, privileged, reward, done (dropped or the
        episode's end; worlds keep stepping after a drop and the trainer masks them), info."""
        torch, c, g, s = self._torch, self.config, self.grasp, self.sim
        previous = self.targets
        self.targets = (action.clamp(-1, 1) + 1) * 500.0
        if c.lock_rotate:
            self.targets[:, 5] = c.ready[5]
        if c.open_until_arrival:
            coming = (s.time.float() < s.arrive)[:, None]
            ready = torch.tensor(c.ready[:5], device=self.device)
            self.targets[:, :5] = torch.where(coming, ready, self.targets[:, :5])
        if c.others_after_pinch:
            ready = torch.tensor(c.ready[:3], device=self.device)
            waiting = ~self.pinched[:, None]
            self.targets[:, :3] = torch.where(waiting, ready, self.targets[:, :3])
        s.command(self.targets, torch.full_like(self.targets, float(c.speed)))
        s.step(self._substeps * s.dt)
        s.release(s.time.float() >= self.release_t)
        forces, angles = s.forces, s.angles
        grip = forces[:, BENDING].clamp_min(0).sum(1)
        self.peak = torch.maximum(self.peak, grip)
        touching = forces > c.grasp_g
        early = s.time.float() < s.arrive
        self.touched_early |= early & touching[:, BENDING].any(1)
        bent = angles[:, 4] < c.thumb_bent
        rotated = angles[:, 5] < c.thumb_in
        under = s.thumb_under()
        self.pinched |= touching[:, 3] & touching[:, 4] & under
        thumb = touching[:, 4] & bent & rotated & under
        grasp = thumb & touching[:, 3] & (touching[:, :4].sum(1) >= c.grasp_fingers)
        dropped = s.drop > c.drop_limit
        closeness = (1.0 - torch.tanh(s.pad_distances() / c.reach_scale)).mean(1)
        after = (s.time.float() >= s.arrive).float()
        parts = torch.cat(
            [touching[:, BENDING], bent[:, None], rotated[:, None], under[:, None]], 1
        )
        reward = after * (c.reach_reward * closeness + c.grasp_reward * parts.float().mean(1))
        if not torch.isnan(self.pose).any():
            close = torch.exp(-(angles - self.pose).abs() / g.mimic_scale)[:, BENDING]
            reward += after * g.mimic_reward * (close * touching[:, BENDING]).mean(1)
        excess = (forces[:, BENDING] - g.force_budget).clamp_min(0).sum(1)
        reward -= c.force_penalty * excess / 1000.0
        reward -= c.smooth_penalty * (((self.targets - previous) / 1000.0) ** 2).sum(1)
        held = s.released & ~dropped & grasp
        reward = torch.where(dropped, reward - c.drop_penalty * self.drop_scale, reward)
        reward = torch.where(held & ~dropped, reward + 1.0, reward)
        newly = dropped & ~self.dropped
        self.dropped |= dropped
        end = bool(s.time[0] >= c.seconds - 1e-9)
        done = self.dropped | end
        obs, priv = self.observe()
        info = {
            "held": held,
            "grasp": grasp,
            "under": under,
            "fits": ~self.touched_early,
            "pinched": self.pinched.clone(),
            "newly_dropped": newly,
            "end": end,
            "success": held & ~self.dropped,
        }
        return obs, priv, reward, done, info


def scripted_actions(task: BatchTask, pre_rotate: float) -> Any:
    """`handover.scripted_targets` for every world, as actions in [-1, 1]."""
    torch, s = task._torch, task.sim
    waiting = (s.time.float() < s.arrive + 0.2)[:, None]
    ready = torch.tensor([*task.config.ready[:5], pre_rotate], device=task.device)
    pinch = torch.tensor([1000.0] * 3 + [0.0, 0.0, pre_rotate], device=task.device)
    closed = torch.tensor([0.0] * 5 + [pre_rotate], device=task.device)
    targets = torch.where(task.pinched[:, None], closed, pinch)
    targets = torch.where(waiting, ready, targets)
    return targets / 500.0 - 1.0


def scripted_outcomes(task: BatchTask, seeds: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """For each seed: whether one of `FEASIBILITY_GRIPS` holds the can, and the final angles of
    the first one that does (the episode's target grasp; NaN if none). Runs on `task`'s worlds
    in chunks of `task.n`."""
    seeds = list(seeds)
    ok = np.zeros(len(seeds), bool)
    poses = np.full((len(seeds), NUM_DOF), np.nan)
    speed = task.config.speed
    try:
        for pre_rotate, task.config.speed in FEASIBILITY_GRIPS:
            todo = np.nonzero(~ok)[0]
            for start in range(0, len(todo), task.n):
                idx = todo[start : start + task.n]
                chunk = [seeds[i] for i in idx] + [seeds[idx[0]]] * (task.n - len(idx))
                task.reset(chunk)
                info: dict[str, Any] = {}
                for _ in range(task.steps):
                    *_, info = task.step(scripted_actions(task, pre_rotate))
                held = (info["success"] & info["fits"])[: len(idx)].cpu().numpy()
                angles = task.sim.angles[: len(idx)].cpu().numpy()
                ok[idx[held]] = True
                poses[idx[held]] = angles[held]
    finally:
        task.config.speed = speed
    return ok, poses
