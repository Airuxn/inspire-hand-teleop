"""Compare the MuJoCo digital twin with the real hand.

1. Step responses (the data the actuator model was fitted on).
2. Teleoperation recordings from the latency benchmark (not used for fitting): every command
   the app wrote is replayed in the twin and compared with the measured angles. Two simpler
   models are scored as reference: the old constant-rate simulator (`sim_serial`) and an
   instant follower (angle = last command).

Usage:
    uv run --extra sim --with matplotlib python scripts/twin_vs_real.py docs/images
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from inspire_teleop.driver import FINGERS, NUM_DOF  # noqa: E402
from inspire_teleop.latency import LatencyRecorder  # noqa: E402
from inspire_teleop.sim_serial import FULL_STROKE_SECONDS  # noqa: E402
from inspire_teleop.twin.motor import MotorModel, MotorParams, load_steps, run_steps  # noqa: E402
from inspire_teleop.twin.mujoco_twin import DigitalTwin  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "docs" / "data"
STEPS = DATA / "step_response_2026-11-30.csv"
TELEOP = [DATA / "latency_2026-11-30_15fps.csv", DATA / "latency_2026-11-30_30fps.csv"]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def replay_steps(out: Path) -> dict[str, float]:
    steps = load_steps(STEPS)
    errors: dict[str, list[np.ndarray]] = {f: [] for f in FINGERS}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    colors = {300: "#4c9be8", 600: "#f0a830", 1000: "#50dc64"}
    for i, (ax, f) in enumerate(zip(axes.flat, FINGERS, strict=True)):
        for speed, target, t, a in steps[f]:
            # as in `routines.step_response`: one actuator moves, the others stay open
            start, goal = [1000.0] * NUM_DOF, [1000] * NUM_DOF
            start[i], goal[i] = a[0], target
            twin = DigitalTwin(angles=start)
            twin.command(goal, speed)
            s = np.empty(len(t))
            for k, sample in enumerate(t):
                twin.run_until(sample)
                s[k] = twin.angles[i]
            errors[f].append(s - a)
            label = f"speed {speed}" if target != 1000 else None
            ax.plot(t, a, color=colors[speed], lw=1.4, label=label)
            twin_label = "twin" if label and speed == 1000 else None
            ax.plot(t, s, color="black", lw=0.9, ls="--", label=twin_label)
        ax.set_title(f)
        ax.grid(alpha=0.3)
    result = {f: float(np.sqrt(np.mean(np.concatenate(e) ** 2))) for f, e in errors.items()}
    for ax, f in zip(axes.flat, FINGERS, strict=True):
        ax.text(0.98, 0.5, f"RMSE {result[f]:.0f}", transform=ax.transAxes, ha="right")
    for ax in axes[1]:
        ax.set_xlabel("seconds since command")
    for ax in axes[:, 0]:
        ax.set_ylabel("angle (0 closed, 1000 open)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Step response: real hand (colour) vs MuJoCo twin (dashed)")
    fig.tight_layout()
    fig.savefig(out / "twin_steps.png", dpi=110)
    return result


def old_sim(times: np.ndarray, t_cmd: np.ndarray, cmd: np.ndarray, start: np.ndarray):
    """The constant-rate model of `sim_serial` at speed 1000: no delay, 1250 units/s."""
    rate = 1000 / FULL_STROKE_SECONDS
    params = MotorParams(
        dead_time=0.0,
        accel_tau=1e-9,
        stop_gain=1e9,
        gain_close=rate / 1000,
        v_max_close=rate,
        gain_open=rate / 1000,
        v_max_open=rate,
    )
    return replay_motor(MotorModel([params] * NUM_DOF, start), times, t_cmd, cmd)


def replay_motor(motor: MotorModel, times, t_cmd, cmd, dt=1e-3) -> np.ndarray:
    for t, c in zip(t_cmd, cmd, strict=True):
        motor.command(t, np.round(c), np.full(NUM_DOF, 1000.0))
    return np.stack(run_steps(motor, [times] * NUM_DOF, dt), axis=1)


def replay_teleop(path: Path) -> tuple[dict[str, dict[str, float]], tuple]:
    rec = LatencyRecorder.load(path)
    t_act, actual = rec.series("actual")
    t_cmd, cmd = rec.series("command")
    t0 = t_act[0]
    t_act, t_cmd = t_act - t0, t_cmd - t0
    twin = DigitalTwin(angles=actual[0])
    sim = np.empty_like(actual)
    k = 0
    for i, t in enumerate(t_act):
        while k < len(t_cmd) and t_cmd[k] <= t:
            twin.run_until(t_cmd[k])
            twin.command(cmd[k], 1000)
            k += 1
        twin.run_until(t)
        sim[i] = twin.angles
    simple = old_sim(t_act, t_cmd, cmd, actual[0])
    idx = np.clip(np.searchsorted(t_cmd, t_act, side="right") - 1, 0, None)
    instant = np.where((t_act >= t_cmd[0])[:, None], np.round(cmd[idx]), actual[0])
    scores = {
        name: {f: rmse(model[:, i], actual[:, i]) for i, f in enumerate(FINGERS)}
        for name, model in (("twin", sim), ("constant-rate sim", simple), ("instant", instant))
    }
    return scores, (t_act, actual, sim, simple, t_cmd, cmd)


def plot_teleop(trace: tuple, out: Path) -> None:
    t_act, actual, sim, simple, t_cmd, cmd = trace
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, f in zip(axes, ("index", "thumb_bend"), strict=True):
        i = FINGERS.index(f)
        ax.step(t_cmd, cmd[:, i], where="post", color="#f0a830", lw=1, label="command")
        ax.plot(t_act, actual[:, i], color="#50dc64", lw=1.8, label="real hand")
        ax.plot(t_act, sim[:, i], color="black", ls="--", lw=1, label="MuJoCo twin")
        ax.plot(t_act, simple[:, i], color="#e85c5c", ls=":", lw=1, label="constant-rate sim")
        ax.set_ylabel(f"{f} angle")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8, ncol=4)
    axes[1].set_xlabel("seconds")
    fig.suptitle("Teleoperation replay (not used for fitting): real hand vs twin")
    fig.tight_layout()
    fig.savefig(out / "twin_teleop.png", dpi=110)


def main(out: Path) -> None:
    steps = replay_steps(out)
    print("step responses (fitted data), RMSE in hand units")
    print("  " + "  ".join(f"{f} {e:.1f}" for f, e in steps.items()))
    for path in TELEOP:
        scores, trace = replay_teleop(path)
        print(f"{path.name} (validation), RMSE in hand units")
        for name, per in scores.items():
            mean = np.mean(list(per.values()))
            print(
                f"  {name:18s} mean {mean:5.1f}  "
                + "  ".join(f"{f} {e:.1f}" for f, e in per.items())
            )
        if "30fps" in path.name:
            plot_teleop(trace, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
