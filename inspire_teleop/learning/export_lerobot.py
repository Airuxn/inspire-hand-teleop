# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["lerobot[training]==0.7.0"]
# ///
"""Convert recorded demonstrations to a LeRobot dataset (format v3.0).

LeRobot needs numpy < 2.3, which has no Python 3.14 build, so this script runs in its own
environment, which `uv run` creates from the block above. `inspire-teleop export` and the
app's Train step run it that way:

    uv run inspire-teleop export                           # successful episodes only
    uv run inspire-teleop export --include-failed --root ~/datasets/rh56_cans
    uv run inspire-teleop export --task "hold red bull can"

Features per frame:
    observation.images.scene  scene camera (video)
    observation.state         6 measured angles (0 closed .. 1000 open) + 6 forces (g)
    action                    6 targets sent to the hand (0 .. 1000)
"""

from __future__ import annotations

import argparse
import csv

# pyright: reportMissingImports=false
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

SETTINGS = Path.home() / ".config" / "inspire-hand-teleop" / "settings.json"
FPS_TOLERANCE = 0.1


def demo_dir() -> Path:
    """The folder chosen in the app (inspire_teleop.demos.load_demo_dir), else the default."""
    try:
        return Path(json.loads(SETTINGS.read_text())["demo_dir"])
    except (OSError, ValueError, KeyError, TypeError):
        data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
        return Path(data) / "inspire-hand-teleop" / "demos"


def load_episode(folder: Path) -> tuple[dict, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Frames as (RGB image, state, action); leading frames before the first command are
    dropped, since they have no action yet."""
    meta = json.loads((folder / "meta.json").read_text())
    with (folder / "frames.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    video = cv2.VideoCapture(str(folder / "scene.avi"))
    frames = []
    try:
        for i, row in enumerate(rows):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"{folder}: video ends at frame {i}, frames.csv has {len(rows)}")
            state = np.array([float(row[n]) for n in meta["state_names"]], dtype=np.float32)
            action = np.array([float(row[n]) for n in meta["action_names"]], dtype=np.float32)
            if np.isnan(state).any() or np.isnan(action).any():
                if frames:
                    raise ValueError(f"{folder}: missing values at frame {i}")
                continue
            frames.append((cv2.cvtColor(image, cv2.COLOR_BGR2RGB), state, action))
    finally:
        video.release()
    return meta, frames


def features(meta: dict) -> dict:
    return {
        "observation.images.scene": {
            "dtype": "video",
            "shape": (meta["height"], meta["width"], 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (len(meta["state_names"]),),
            "names": meta["state_names"],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(meta["action_names"]),),
            "names": meta["action_names"],
        },
    }


def select(demos: Path, include_failed: bool, task: str | None = None) -> list[Path]:
    folders = []
    for meta_file in sorted(demos.glob("episode_*/meta.json")):
        meta = json.loads(meta_file.read_text())
        if (meta["success"] or include_failed) and task in (None, meta["task"]):
            folders.append(meta_file.parent)
    return folders


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert demonstrations to a LeRobot dataset.")
    default = demo_dir()
    parser.add_argument("--demos", type=Path, default=default, help=f"default {default}")
    parser.add_argument("--repo-id", default="local/inspire_rh56_demos")
    parser.add_argument(
        "--root", type=Path, help="output folder (default: LeRobot's cache for --repo-id)"
    )
    parser.add_argument("--include-failed", action="store_true", help="also failed episodes")
    parser.add_argument("--task", help="only episodes with exactly this task")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    folders = select(args.demos, args.include_failed, args.task)
    if not folders:
        print(f"No episodes to export in {args.demos}", file=sys.stderr)
        return 1
    first = json.loads((folders[0] / "meta.json").read_text())
    fps = first["fps"]
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        features=features(first),
        root=args.root,
        robot_type="inspire_rh56",
        use_videos=True,
    )
    for folder in folders:
        meta, frames = load_episode(folder)
        if features(meta) != features(first) or meta["fps"] != fps:
            raise ValueError(f"{folder}: camera size, columns or fps differ from {folders[0]}")
        measured = meta.get("measured_fps") or fps
        if not math.isclose(measured, fps, rel_tol=FPS_TOLERANCE):
            print(
                f"warning: {folder.name} was captured at {measured} fps; the dataset assumes "
                f"{fps} fps, so its timing is off by {abs(measured / fps - 1):.0%}",
                file=sys.stderr,
            )
        for image, state, action in frames:
            dataset.add_frame(
                {
                    "observation.images.scene": image,
                    "observation.state": state,
                    "action": action,
                    "task": meta["task"],
                }
            )
        dataset.save_episode()
        outcome = "success" if meta["success"] else "failed"
        print(f"{folder.name}: {len(frames)} frames, {outcome}, task {meta['task']!r}")
    dataset.finalize()
    print(f"Wrote {len(folders)} episodes to {dataset.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
