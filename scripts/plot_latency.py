"""Plot a latency recording from the app: camera angle, command and measured angle over time.

Usage: uv run python scripts/plot_latency.py docs/data/latency_2026-11-30.csv out.png [actuator]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from inspire_teleop.driver import FINGERS  # noqa: E402
from inspire_teleop.latency import LatencyRecorder, analyze  # noqa: E402

STYLE = {
    "raw": ("camera (your hand)", "#f0a830", "o"),
    "command": ("command sent", "#4c9be8", None),
    "actual": ("measured robot finger", "#50dc64", None),
}


def main(src: str, dst: str, actuator: str = "index") -> None:
    rec = LatencyRecorder.load(Path(src))
    i = FINGERS.index(actuator)
    t0 = rec.series("raw")[0][0]
    fig, ax = plt.subplots(figsize=(11, 4))
    for kind, (label, color, marker) in STYLE.items():
        t, v = rec.series(kind)
        keep = t >= t0
        if kind == "raw":
            ax.plot(t[keep] - t0, v[keep, i], color=color, marker=marker, ms=3, lw=1, label=label)
        else:
            ax.step(t[keep] - t0, v[keep, i], where="post", color=color, lw=1.4, label=label)
    total = analyze(rec).lags_ms["total"]
    ax.set_title(
        f"{actuator} shown; camera to robot finger over all actuators: median "
        f"{sorted(total)[len(total) // 2]:.0f} ms (at half-way crossings)"
    )
    ax.set_xlabel("seconds")
    ax.set_ylabel("angle (0 closed, 1000 open)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(dst, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
