# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0",
#     "mujoco==4.1.0",
#     "mujoco-warp==4.1.0",
#     "warp-lang==1.20.0",
#     "numpy>=1.24",
# ]
# ///
"""Reinforcement learning of the can handover on the GPU: thousands of twins in parallel.

    uv run inspire_teleop/learning/train_grasp.py --steps 100000000
    uv run inspire_teleop/learning/train_grasp.py --evaluate <run>/policy.pt  # GPU and CPU twin
    uv run inspire_teleop/learning/train_grasp.py --watch <run>/policy.pt     # MuJoCo viewer

The app's step 9 runs it the same way.

Handovers come from the same seeds as train_handover.py. A GPU pass with the scripted grips
(`scripted_outcomes`) decides which can be held and in which finger pose (the episode's target
grasp); it is cached in grasp_targets.json while the task stays the same.

PPO with an asymmetric critic (it also sees the arrival and release times, the randomised
physics and the target grasp; the policy sees only HandoverTask's 34 values), running
normalisation of both observations and of the reward, and a curriculum: for the first
`--curriculum` share of training the holder lets go gradually (its pull after release goes
from full to none) and the drop penalty is phased in. Evaluation always runs the real task
(no support, full penalty) on held-out seeds, without action noise, every `--eval-every`
iterations, and at the end also on the CPU twin (1 ms, HandoverTask). `--watch` plays a
policy on the CPU twin in real time, one evaluation handover after the other.

Writes ~/.local/share/inspire-hand-teleop/rl/grasp_<time>/ (or under $XDG_DATA_HOME) with
policy.pt, best.pt, progress.json and evaluation.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if "--watch" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# pyright: reportMissingImports=false
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from inspire_teleop.twin import batch, handover  # noqa: E402
from inspire_teleop.twin.batch_task import BatchTask, GraspConfig, scripted_outcomes  # noqa: E402
from inspire_teleop.twin.handover import FEASIBILITY_GRIPS, HandoverTask, TaskConfig  # noqa: E402

RUNS = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
RUNS = RUNS / "inspire-hand-teleop" / "rl"
TARGETS_FILE = RUNS / "grasp_targets.json"
TRAIN_FROM, EVAL_FROM = 1_000_000, 2_000_000
DEVICE = "cuda:0"


def task_key(train: int, evaluation: int) -> dict:
    """What decides which handovers a grip can hold: the task ranges, the grips, the twin."""
    config = dataclasses.asdict(TaskConfig())
    sources = [Path(str(m.__file__)).read_bytes() for m in (batch, handover)]
    return {
        "config": {
            k: v
            for k, v in config.items()
            if not k.endswith(("_reward", "_penalty")) and k != "reach_scale"
        },
        "grips": [list(g) for g in FEASIBILITY_GRIPS],
        "twin": hashlib.sha256(b"".join(sources)).hexdigest()[:16],
        "train_tested": train,
        "eval_tested": evaluation,
    }


def grasp_targets(train: int, evaluation: int, worlds: int) -> dict:
    key = task_key(train, evaluation)
    if TARGETS_FILE.exists():
        cached = json.loads(TARGETS_FILE.read_text())
        if cached["key"] == json.loads(json.dumps(key)):
            return cached
    start = time.monotonic()
    task = BatchTask(worlds)
    out: dict = {"key": key}
    for name, first, count in (("train", TRAIN_FROM, train), ("eval", EVAL_FROM, evaluation)):
        seeds = list(range(first, first + count))
        ok, poses = scripted_outcomes(task, seeds)
        out[name] = {
            "seeds": [s for s, k in zip(seeds, ok, strict=True) if k],
            "poses": np.round(poses[ok], 1).tolist(),
        }
        print(f"{name}: {int(ok.sum())} of {count} handovers can be held", flush=True)
    del task
    RUNS.mkdir(parents=True, exist_ok=True)
    TARGETS_FILE.write_text(json.dumps(out) + "\n")
    print(f"grasp targets in {time.monotonic() - start:.0f} s", flush=True)
    return out


class Normalizer(nn.Module):
    """Running mean and variance (parallel update), applied as (x - mean) / std, clipped."""

    def __init__(self, size: int, clip: float = 5.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.shape[0] == 0:
            return
        mean, var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        total = self.count + n
        delta = mean - self.mean
        self.mean += delta * n / total
        self.var = (self.var * self.count + var * n + delta**2 * self.count * n / total) / total
        self.count = total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def mlp(inputs: int, outputs: int, hidden=(256, 256, 128)) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(inputs, h), nn.ELU()]
        inputs = h
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class Policy(nn.Module):
    """What runs on the hand: normalised HandoverTask observation -> mean action."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = Normalizer(HandoverTask.OBS_SIZE)
        self.net = mlp(HandoverTask.OBS_SIZE, HandoverTask.ACTION_SIZE)
        self.log_std = nn.Parameter(torch.full((HandoverTask.ACTION_SIZE,), -1.0))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(obs))


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        size = HandoverTask.OBS_SIZE + BatchTask.PRIVILEGED_SIZE
        self.norm = Normalizer(size)
        self.net = mlp(size, 1)

    def forward(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(torch.cat([obs, priv], -1))).squeeze(-1)


class ReturnScale:
    """Divides rewards by the running std of the discounted return (as VecNormalize)."""

    def __init__(self, n: int, gamma: float) -> None:
        self.ret = torch.zeros(n, device=DEVICE)
        self.gamma = gamma
        self.stats = Normalizer(1).to(DEVICE)

    def __call__(self, reward: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        self.ret = self.ret * self.gamma + reward * valid
        self.stats.update(self.ret[valid.bool()][:, None])
        return reward / torch.sqrt(self.stats.var[0] + 1e-8)

    def reset(self) -> None:
        self.ret.zero_()


def curriculum(progress: float, share: float) -> tuple[float, float]:
    """(share of the holder's pull left after release, share of the drop penalty)."""
    if share <= 0:
        return 0.0, 1.0
    f = min(1.0, progress / share)
    return 1.0 - f, f


@torch.no_grad()
def evaluate_gpu(policy: Policy, task: BatchTask, seeds: list[int]) -> dict:
    held, dropped, rotate = [], [], []
    for start in range(0, len(seeds), task.n):
        part = seeds[start : start + task.n]
        chunk = part + [part[0]] * (task.n - len(part))
        obs, _ = task.reset(chunk)
        info: dict = {}
        for _ in range(task.steps):
            obs, _, _, _, info = task.step(policy(obs))
        k = len(part)
        held += info["success"][:k].tolist()
        dropped += task.dropped[:k].tolist()
        rotate += task.sim.angles[:k, 5].tolist()
    return {
        "episodes": len(seeds),
        "success_rate": float(np.mean(held)),
        "drop_rate": float(np.mean(dropped)),
        "median_thumb_rotate": float(np.median(rotate)),
    }


@torch.no_grad()
def evaluate_cpu(policy: Policy, seeds: list[int]) -> dict:
    """The same policy on the CPU twin (1 ms, float64, HandoverTask)."""
    cpu = Policy()
    cpu.load_state_dict(policy.state_dict())
    task = HandoverTask()
    held, dropped = [], []
    for seed in seeds:
        obs, _ = task.reset(seed=seed)
        done, info, terminated = False, {}, False
        while not done:
            action = cpu(torch.as_tensor(obs)[None]).numpy()[0]
            obs, _, terminated, truncated, info = task.step(action)
            done = terminated or truncated
        held.append(bool(info["success"]))
        dropped.append(bool(terminated))
    return {
        "episodes": len(seeds),
        "success_rate": float(np.mean(held)),
        "drop_rate": float(np.mean(dropped)),
    }


def train(args: argparse.Namespace) -> None:
    targets = grasp_targets(args.handovers, args.eval_handovers, args.worlds)
    train_seeds = targets["train"]["seeds"]
    train_poses = torch.tensor(targets["train"]["poses"], device=DEVICE, dtype=torch.float32)
    eval_seeds = targets["eval"]["seeds"]
    run = RUNS / time.strftime("grasp_%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    grasp = GraspConfig()
    (run / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "task": dataclasses.asdict(TaskConfig()),
                "grasp": dataclasses.asdict(grasp),
                "targets_key": targets["key"],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"run {run}; {len(train_seeds)} training and {len(eval_seeds)} evaluation handovers")

    n = args.worlds
    task = BatchTask(n, grasp=grasp)
    eval_task = BatchTask(min(len(eval_seeds), 256), grasp=grasp)
    policy, critic = Policy().to(DEVICE), Critic().to(DEVICE)
    params = [*policy.net.parameters(), policy.log_std, *critic.net.parameters()]
    optim = torch.optim.Adam(params, lr=args.lr)
    lr = args.lr
    scale = ReturnScale(n, args.gamma)
    T = task.steps
    rng = np.random.default_rng(0)
    iterations = int(np.ceil(args.steps / (n * T)))
    progress: list[dict] = []
    best = -1.0
    start = time.monotonic()
    done_steps = 0
    for it in range(iterations):
        support, drop_scale = curriculum(done_steps / args.steps, args.curriculum)
        pick = rng.integers(0, len(train_seeds), n)
        obs, priv = task.reset(
            [train_seeds[i] for i in pick],
            train_poses[pick],
            support=support,
            drop_scale=drop_scale,
        )
        buf = {k: [] for k in ("obs", "priv", "act", "logp", "val", "rew", "valid", "done")}
        alive = torch.ones(n, device=DEVICE)
        scale.reset()
        success = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        with torch.no_grad():
            for _ in range(T):
                policy.norm.update(obs[alive.bool()])
                critic.norm.update(torch.cat([obs, priv], -1)[alive.bool()])
                mean = policy(obs)
                std = policy.log_std.exp()
                act = mean + std * torch.randn_like(mean)
                logp = torch.distributions.Normal(mean, std).log_prob(act).sum(-1)
                val = critic(obs, priv)
                nobs, npriv, rew, done, info = task.step(act)
                for k, v in (
                    ("obs", obs),
                    ("priv", priv),
                    ("act", act),
                    ("logp", logp),
                    ("val", val),
                    ("valid", alive.clone()),
                    ("rew", scale(rew, alive) * alive),
                    ("done", done.float()),
                ):
                    buf[k].append(v)
                alive = alive * (~done).float()
                obs, priv = nobs, npriv
                success = info["success"]
        b = {k: torch.stack(v) for k, v in buf.items()}  # (T, n, ...)
        adv = torch.zeros((T, n), device=DEVICE)
        last = torch.zeros(n, device=DEVICE)
        for t in reversed(range(T)):
            nxt = b["val"][t + 1] if t + 1 < T else torch.zeros(n, device=DEVICE)
            nonterm = 1.0 - b["done"][t]
            delta = b["rew"][t] + args.gamma * nxt * nonterm - b["val"][t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        ret = adv + b["val"]
        mask = b["valid"].reshape(-1).bool()
        flat = {k: v.reshape(T * n, *v.shape[2:])[mask] for k, v in b.items()}
        flat_adv, flat_ret = adv.reshape(-1)[mask], ret.reshape(-1)[mask]
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        count = flat_adv.shape[0]
        kls = []
        for _ in range(args.epochs):
            order = torch.randperm(count, device=DEVICE)
            for mb in order.split(int(np.ceil(count / args.minibatches))):
                mean = policy(flat["obs"][mb])
                std = policy.log_std.exp()
                dist = torch.distributions.Normal(mean, std)
                logp = dist.log_prob(flat["act"][mb]).sum(-1)
                ratio = torch.exp(logp - flat["logp"][mb])
                a = flat_adv[mb]
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                v = critic(flat["obs"][mb], flat["priv"][mb])
                vloss = (v - flat_ret[mb]).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = pg + args.vf_coef * vloss - args.ent_coef * entropy
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                with torch.no_grad():
                    kl = (flat["logp"][mb] - logp).mean().item()
                kls.append(kl)
                # adaptive step size on the KL divergence
                if kl > 2 * args.kl:
                    lr = max(1e-5, lr / 1.5)
                elif kl < args.kl / 2:
                    lr = min(1e-3, lr * 1.5)
                for g in optim.param_groups:
                    g["lr"] = lr
        done_steps += int(mask.sum().item())
        elapsed = time.monotonic() - start
        row = {
            "iteration": it + 1,
            "steps": done_steps,
            "minutes": round(elapsed / 60, 1),
            "support": round(support, 3),
            "drop_scale": round(drop_scale, 3),
            "train_success": float(success.float().mean()),
            "train_drop": float(task.dropped.float().mean()),
            "kl": float(np.mean(kls)),
            "lr": lr,
            "std": [round(x, 3) for x in policy.log_std.exp().tolist()],
        }
        if (it + 1) % args.eval_every == 0 or it + 1 == iterations:
            row["eval"] = evaluate_gpu(policy, eval_task, eval_seeds)
            if row["eval"]["success_rate"] >= best and drop_scale >= 1.0:
                best = row["eval"]["success_rate"]
                torch.save({"policy": policy.state_dict()}, run / "best.pt")
            torch.save(
                {"policy": policy.state_dict(), "critic": critic.state_dict()}, run / "policy.pt"
            )
        progress.append(row)
        (run / "progress.json").write_text(json.dumps(progress, indent=1) + "\n")
        ev = row.get("eval", {})
        print(
            f"it {it + 1}/{iterations} steps {done_steps / 1e6:.1f}M "
            f"{done_steps / elapsed:,.0f}/s support {support:.2f} train ok "
            f"{row['train_success']:.2f} drop {row['train_drop']:.2f}"
            + (
                f" | eval ok {ev['success_rate']:.2f} drop {ev['drop_rate']:.2f} "
                f"rot {ev['median_thumb_rotate']:.0f}"
                if ev
                else ""
            ),
            flush=True,
        )
    final = {"gpu": evaluate_gpu(policy, eval_task, eval_seeds)}
    final["cpu"] = evaluate_cpu(policy.cpu(), eval_seeds)
    (run / "evaluation.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))


def watch(path: Path) -> None:
    """Play the policy on the CPU twin in the MuJoCo viewer, in real time, until it is closed."""
    import mujoco.viewer

    policy = Policy()
    policy.load_state_dict(torch.load(path, map_location="cpu")["policy"])
    seeds = list(range(EVAL_FROM, EVAL_FROM + 130))
    if TARGETS_FILE.exists():
        seeds = json.loads(TARGETS_FILE.read_text())["eval"]["seeds"]
    task = HandoverTask()
    period = 1.0 / task.config.control_hz
    with mujoco.viewer.launch_passive(task.sim.model, task.sim.data) as viewer:
        for seed in seeds:
            obs, _ = task.reset(seed=seed)
            done, terminated, info = False, False, {}
            while not done and viewer.is_running():
                start = time.monotonic()
                with torch.no_grad():
                    action = policy(torch.as_tensor(obs)[None]).numpy()[0]
                obs, _, terminated, truncated, info = task.step(action)
                done = terminated or truncated
                viewer.sync()
                time.sleep(max(0.0, period - (time.monotonic() - start)))
            if not viewer.is_running():
                return
            outcome = "held" if info.get("success") else "dropped" if terminated else "not held"
            print(f"handover {seed}: {outcome}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--handovers", type=int, default=4000)
    p.add_argument("--eval-handovers", type=int, default=130)
    p.add_argument("--curriculum", type=float, default=0.3)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--kl", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--evaluate", type=Path)
    p.add_argument("--watch", type=Path)
    args = p.parse_args()
    if args.watch:
        watch(args.watch)
        return
    if args.evaluate:
        policy = Policy().to(DEVICE)
        policy.load_state_dict(torch.load(args.evaluate, map_location=DEVICE)["policy"])
        targets = grasp_targets(args.handovers, args.eval_handovers, args.worlds)
        seeds = targets["eval"]["seeds"]
        result = {"gpu": evaluate_gpu(policy, BatchTask(min(len(seeds), 256)), seeds)}
        result["cpu"] = evaluate_cpu(policy.cpu(), seeds)
        print(json.dumps(result, indent=2))
        return
    train(args)


if __name__ == "__main__":
    main()
