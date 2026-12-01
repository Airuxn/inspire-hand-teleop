"""Show the digital twin: replay a teleoperation recording in the MuJoCo viewer, or render poses.

Usage:
    uv run --extra sim python scripts/view_twin.py [docs/data/latency_2026-11-30_30fps.csv]
    uv run --extra sim --with matplotlib python scripts/view_twin.py --png docs/images/twin.png

The viewer replays every command of the recording in real time, then holds the last pose.
"""

import importlib
import sys
import time
from pathlib import Path
from typing import Any

from inspire_teleop.latency import LatencyRecorder
from inspire_teleop.twin.mujoco_twin import DigitalTwin

DEFAULT = Path(__file__).resolve().parent.parent / "docs/data/latency_2026-11-30_30fps.csv"
POSES = {
    "open": [1000] * 6,
    "pinch": [1000, 1000, 1000, 380, 450, 150],
    "fist": [96, 116, 144, 45, 42, 24],
}


def replay(path: Path) -> None:
    viewer: Any = importlib.import_module("mujoco.viewer")
    t_cmd, cmd = LatencyRecorder.load(path).series("command")
    t_cmd = t_cmd - t_cmd[0]
    twin = DigitalTwin()
    with viewer.launch_passive(twin.model, twin.data) as v:
        start, k = time.monotonic(), 0
        while v.is_running():
            now = time.monotonic() - start
            while k < len(t_cmd) and t_cmd[k] <= now:
                twin.run_until(t_cmd[k])
                twin.command(cmd[k])
                k += 1
            twin.run_until(now)
            v.sync()
            time.sleep(0.01)


def render(dst: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mujoco: Any = importlib.import_module("mujoco")
    fig, axes = plt.subplots(1, len(POSES), figsize=(4 * len(POSES), 4.4))
    for ax, (name, pose) in zip(axes, POSES.items(), strict=True):
        twin = DigitalTwin()
        twin.command(pose)
        twin.step(1.5)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.01, 0.0, 0.15]
        cam.distance, cam.azimuth, cam.elevation = 0.3, 150, -15
        with mujoco.Renderer(twin.model, 480, 480) as r:
            r.update_scene(twin.data, cam)
            ax.imshow(r.render())
        ax.set_title(f"{name}: " + " ".join(str(int(round(a))) for a in twin.angles), fontsize=9)
        ax.axis("off")
    fig.suptitle("MuJoCo twin of the right RH56 (angles: little ring middle index bend rotate)")
    fig.tight_layout()
    fig.savefig(dst, dpi=100)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--png"]:
        render(Path(sys.argv[2]))
    else:
        replay(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
