"""Plot a step-response CSV from the app or `inspire-teleop step`: one panel per actuator.

Usage: uv run python scripts/plot_step_response.py docs/data/step_response_2026-11-30.csv out.png
"""

import csv
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from inspire_teleop.driver import FINGERS  # noqa: E402


def main(src: str, dst: str) -> None:
    traces: dict[tuple[str, int, int], list[tuple[float, int]]] = defaultdict(list)
    with open(src, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["actuator"], int(r["speed"]), int(r["target"]))
            traces[key].append((float(r["t_since_command"]), int(r["angle"])))
    speeds = sorted({s for _, s, _ in traces})
    colors = dict(zip(speeds, ("#4c9be8", "#f0a830", "#50dc64", "#e85c5c"), strict=False))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, finger in zip(axes.flat, FINGERS, strict=True):
        for (name, speed, target), samples in traces.items():
            if name != finger:
                continue
            t, a = zip(*samples, strict=True)
            label = f"speed {speed}" if target != 1000 else None
            ax.step(t, a, where="post", color=colors[speed], lw=1.2, label=label)
        ax.set_title(finger)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("seconds since command")
    for ax in axes[:, 0]:
        ax.set_ylabel("measured angle")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Inspire RH56 step response: 1000 → 200 (falling) and 200 → 1000 (rising)")
    fig.tight_layout()
    fig.savefig(dst, dpi=110)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
