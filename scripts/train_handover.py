# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0",
#     "stable-baselines3>=2.4",
#     "gymnasium>=1.0",
#     "mujoco>=3.3",
#     "numpy>=1.24",
#     "opencv-python-headless>=4.8",
#     "pillow>=10",
# ]
# ///
"""Train a PPO policy on the can handover in the MuJoCo twin (inspire_teleop.twin.handover).

    uv run scripts/train_handover.py --steps 5000000
    uv run scripts/train_handover.py --evaluate <run>/model.zip
    uv run scripts/train_handover.py --watch <run>/model.zip      # MuJoCo window, real time
    uv run scripts/train_handover.py --watch scripted --video grip.gif

The can is handed over in many poses; only those that one of a set of scripted grips can hold
are used (`feasible`), listed once in feasible_seeds.json and reused while the task stays the
same. Evaluation uses separate feasible seeds the policy never trained on. `--watch scripted`
plays a scripted grip that knows when the can arrives (a reference, not a target).
Python 3.12 and torch 2.15.0 match LeRobot's environment, so uv reuses the downloaded wheels.
Runs on the CPU. Writes ~/.local/share/inspire-hand-teleop/rl/handover_<time>/ with model.zip,
evaluation.json, progress.json (evaluation without noise at every checkpoint) and
checkpoints/steps_<n>_steps.zip.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

if "--watch" not in sys.argv or "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen; the viewer window needs GLFW
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# pyright: reportMissingImports=false
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from inspire_teleop.twin.handover import (  # noqa: E402
    FEASIBILITY_GRIPS,
    HandoverTask,
    TaskConfig,
    feasible,
    scripted_targets,
)

RUNS = Path.home() / ".local" / "share" / "inspire-hand-teleop" / "rl"
SEEDS_FILE = RUNS / "feasible_seeds.json"
TRAIN_FROM, EVAL_FROM = 1_000_000, 2_000_000


def _check(seeds: range) -> list[int]:
    task = HandoverTask()
    return [s for s in seeds if feasible(task, s)]


def feasible_seeds(train: int, evaluation: int) -> tuple[list[int], list[int]]:
    """Seeds of episodes some scripted grip can hold, cached while the task is unchanged."""
    config = dataclasses.asdict(TaskConfig())
    key = {
        # the reward does not change which handovers a grip can hold
        "config": {
            k: v
            for k, v in config.items()
            if not k.endswith(("_reward", "_penalty")) and k != "reach_scale"
        },
        "grips": [list(g) for g in FEASIBILITY_GRIPS],
        "train_tested": train,
        "eval_tested": evaluation,
    }
    if SEEDS_FILE.exists():
        cached = json.loads(SEEDS_FILE.read_text())
        if cached["key"] == json.loads(json.dumps(key)):
            return cached["train"], cached["eval"]
    from multiprocessing import Pool

    start = time.monotonic()
    chunks = []
    for first, count in ((TRAIN_FROM, train), (EVAL_FROM, evaluation)):
        for a in range(first, first + count, 25):
            chunks.append(range(a, min(a + 25, first + count)))
    with Pool(os.cpu_count()) as pool:
        found = [s for part in pool.map(_check, chunks) for s in part]
    train_ok = [s for s in found if s < EVAL_FROM]
    eval_ok = [s for s in found if s >= EVAL_FROM]
    RUNS.mkdir(parents=True, exist_ok=True)
    SEEDS_FILE.write_text(json.dumps({"key": key, "train": train_ok, "eval": eval_ok}) + "\n")
    print(
        f"feasible handovers: {len(train_ok)} of {train} for training, {len(eval_ok)} of "
        f"{evaluation} for evaluation ({time.monotonic() - start:.0f} s)"
    )
    return train_ok, eval_ok


class HandoverEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seeds: list[int], config: TaskConfig | None = None) -> None:
        self.task = HandoverTask(config)
        self.seeds = seeds
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (HandoverTask.OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (HandoverTask.ACTION_SIZE,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.task.reset(seed=int(self.np_random.choice(self.seeds)))

    def step(self, action):
        return self.task.step(action)


def scripted_grip(task: HandoverTask) -> np.ndarray:
    """Reference: thumb half in while the can comes, fully in on arrival, then close."""
    return np.asarray(scripted_targets(task, 500.0)) / 500.0 - 1.0


def evaluate(act, seeds: list[int]) -> dict:
    task = HandoverTask()
    held, dropped, peaks, rewards, rotate = [], [], [], [], []
    for seed in seeds:
        obs, _ = task.reset(seed=seed)
        total, done, info, terminated = 0.0, False, {}, False
        while not done:
            obs, reward, terminated, truncated, info = task.step(act(obs, task))
            total += reward
            done = terminated or truncated
        held.append(bool(info["success"]))
        dropped.append(bool(terminated))
        peaks.append(info["peak_g"])
        rewards.append(total)
        rotate.append(task.sim.angles[5])
    ok = [p for p, h in zip(peaks, held, strict=True) if h]
    return {
        "episodes": len(seeds),
        "success_rate": float(np.mean(held)),
        "drop_rate": float(np.mean(dropped)),
        "median_peak_g_when_held": float(np.median(ok)) if ok else None,
        "median_thumb_rotate": float(np.median(rotate)),
        "mean_reward": float(np.mean(rewards)),
    }


def outcome(info: dict) -> str:
    if info["success"]:
        return "held"
    return "no grasp" if info.get("grip_g", 0) > 0 and not info.get("grasp") else "dropped"


def play(task: HandoverTask, act, seed: int, on_step) -> dict:
    obs, _ = task.reset(seed=seed)
    done, info = False, {}
    while not done:
        obs, _, terminated, truncated, info = task.step(act(obs, task))
        done = terminated or truncated
        if on_step(task, info) is False:
            break
    return info


def caption(frame, task: HandoverTask, info: dict, episode: int):
    import cv2

    s = task.sim
    if s.released_at is None:
        state = "hand brings the can" if s.time < s.arrive else "holder still holds the can"
    elif info.get("held"):
        state = "released: can held"
    elif s.drop > task.config.drop_limit:
        state = "released: can dropped"
    else:
        state = "released: no grasp (thumb in and bent, 4 fingers)"
    lines = [
        f"try {episode + 1}   t = {s.time:4.2f} s   {state}",
        "force g  " + " ".join(f"{f:5.0f}" for f in s.forces[:5]),
        "angle    " + " ".join(f"{a:5.0f}" for a in s.angles),
    ]
    for k, text in enumerate(lines):
        cv2.putText(
            frame, text, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1
        )
    return frame


def record(act, seeds: list[int], path: Path) -> None:
    import cv2
    import mujoco
    from PIL import Image

    task = HandoverTask()
    frames = []
    with mujoco.Renderer(task.sim.model, 400, 400) as r:

        def grab(task, info):
            views = []
            for camera in ("side", "palm"):
                r.update_scene(task.sim.data, camera)
                views.append(r.render())
            frame = np.ascontiguousarray(np.hstack(views))
            frames.append(caption(frame, task, info, len(results)))

        results = []
        for seed in seeds:
            results.append(play(task, act, seed, grab))
            frames.extend([frames[-1]] * 15)  # pause on the outcome
    if path.suffix == ".gif":
        images = [Image.fromarray(f) for f in frames]
        images[0].save(path, save_all=True, append_images=images[1:], duration=33, loop=0)
    else:
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for f in frames:
            out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        out.release()
    for ep, info in enumerate(results):
        print(f"try {ep + 1}: {outcome(info)}, peak {info['peak_g']:.0f} g")
    print(path)


def view(act, seeds: list[int]) -> None:
    import mujoco.viewer

    task = HandoverTask()
    with mujoco.viewer.launch_passive(task.sim.model, task.sim.data) as v:

        def show(task, info):
            v.sync()
            time.sleep(1.0 / task.config.control_hz)
            return v.is_running()

        for ep, seed in enumerate(seeds):
            if not v.is_running():
                break
            info = play(task, act, seed, show)
            if "success" in info:
                print(f"try {ep + 1}: {outcome(info)}, peak {info['peak_g']:.0f} g")
            time.sleep(1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=int, default=250_000, help="save every N steps")
    parser.add_argument(
        "--handovers", type=int, default=4000, help="handovers to test for training"
    )
    parser.add_argument("--eval-handovers", type=int, default=130, help="held-out, tested")
    parser.add_argument("--evaluate", type=Path, help="only evaluate this model.zip")
    parser.add_argument("--watch", help="play a model.zip, or 'scripted', in the MuJoCo viewer")
    parser.add_argument("--video", type=Path, help="with --watch: write .gif or .mp4 instead")
    parser.add_argument("--tries", type=int, default=5, help="with --watch: number of tries")
    parser.add_argument(
        "--noise", action="store_true", help="with --watch: sample actions as in training"
    )
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    train_seeds, eval_seeds = feasible_seeds(args.handovers, args.eval_handovers)

    def policy_act(model, noise=False):
        return lambda obs, task: model.predict(obs, deterministic=not noise)[0]

    if args.watch:
        if args.watch == "scripted":
            act = lambda obs, task: scripted_grip(task)  # noqa: E731
        else:
            act = policy_act(PPO.load(args.watch, device="cpu"), args.noise)
        seeds = eval_seeds[: args.tries]
        if args.video:
            record(act, seeds, args.video)
        else:
            view(act, seeds)
        return 0

    if args.evaluate:
        model = PPO.load(args.evaluate, device="cpu")
        print(json.dumps(evaluate(policy_act(model), eval_seeds), indent=2))
        return 0

    run = RUNS / time.strftime("handover_%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        HandoverEnv,
        n_envs=args.envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
        env_kwargs={"seeds": train_seeds},
    )
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=256,
        batch_size=1024,
        learning_rate=3e-4,
        gamma=0.99,
        # PPO starts with std 1 on a [-1, 1] action; the policy then leans on the noise and
        # fails without it, so start narrower
        policy_kwargs={"log_std_init": -1.0, "net_arch": [256, 256]},
        verbose=1,
        seed=args.seed,
        device="cpu",
    )

    class Progress(BaseCallback):
        """Evaluate without noise at every checkpoint; written to progress.json."""

        def __init__(self, every: int) -> None:
            super().__init__()
            self.every, self.rows = every, []

        def _on_step(self) -> bool:
            if self.n_calls % self.every == 0:
                row = {
                    "steps": self.num_timesteps,
                    **evaluate(policy_act(self.model), eval_seeds[:40]),
                }
                self.rows.append(row)
                (run / "progress.json").write_text(json.dumps(self.rows, indent=2) + "\n")
                print(
                    f"steps {row['steps']}: success without noise {row['success_rate']:.0%}, "
                    f"dropped {row['drop_rate']:.0%}, thumb rotate {row['median_thumb_rotate']:.0f}"
                )
            return True

    # checkpoints/steps_<n>.zip, to watch the policy improve: --watch <run>/checkpoints/...
    every = max(args.checkpoint // args.envs, 1)
    checkpoints = CheckpointCallback(every, str(run / "checkpoints"), name_prefix="steps")
    start = time.monotonic()
    model.learn(total_timesteps=args.steps, callback=CallbackList([checkpoints, Progress(every)]))
    minutes = (time.monotonic() - start) / 60
    model.save(run / "model.zip")
    env.close()

    result = {
        "steps": args.steps,
        "minutes": round(minutes, 1),
        "policy": evaluate(policy_act(model), eval_seeds),
        "scripted_grip_knowing_arrival": evaluate(
            lambda obs, task: scripted_grip(task), eval_seeds
        ),
    }
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
