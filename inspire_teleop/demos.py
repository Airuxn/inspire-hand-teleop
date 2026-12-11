"""Record teleoperated demonstrations: scene camera frames with the hand's state and commands.

Each episode is a folder with

- `scene.avi`: the scene camera (the robot hand and the object, not the operator), MJPG, so
  every frame is stored on its own,
- `frames.csv`: per frame its capture time, the measured angles and forces (the state) and
  the last target sent to the hand (the action),
- `meta.json`: task, outcome, frame rate, camera and the column names.

Episodes go to `$XDG_DATA_HOME/inspire-hand-teleop/demos` (`~/.local/share/...`) unless
another folder is chosen; the choice is kept in `settings.json` next to the calibration.
`inspire-teleop export` converts episodes to a LeRobot dataset.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .driver import FINGERS

FPS = 30
STATE_NAMES = [f"angle_{f}" for f in FINGERS] + [f"force_{f}" for f in FINGERS]
ACTION_NAMES = [f"target_{f}" for f in FINGERS]
FORMAT_VERSION = 1
SETTINGS_FILE = "settings.json"

# measured angles, forces and the last sent target, each with one value per actuator
Sample = tuple[np.ndarray, np.ndarray, np.ndarray]


class FrameSource(Protocol):
    def read(self, last_seq: int = 0, timeout: float = 1.0) -> tuple[np.ndarray, float, int]: ...


def default_demo_dir() -> Path:
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data) / "inspire-hand-teleop" / "demos"


def load_settings(config_dir: Path) -> dict:
    """The app's choices kept in `settings.json`; empty when missing or damaged."""
    try:
        settings = json.loads((config_dir / SETTINGS_FILE).read_text())
    except OSError, ValueError:
        return {}
    return settings if isinstance(settings, dict) else {}


def save_setting(config_dir: Path, key: str, value: object) -> None:
    """Keep one choice, leaving the others in the file as they are."""
    settings = load_settings(config_dir)
    settings[key] = value
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / SETTINGS_FILE).write_text(json.dumps(settings, indent=2) + "\n")


def load_demo_dir(config_dir: Path) -> Path:
    """The demonstration folder chosen in the app, else the default."""
    try:
        return Path(load_settings(config_dir)["demo_dir"])
    except KeyError, TypeError:
        return default_demo_dir()


def save_demo_dir(config_dir: Path, folder: Path) -> None:
    save_setting(config_dir, "demo_dir", str(folder))


def new_episode_folder(root: Path) -> Path:
    stem = f"episode_{time.strftime('%Y%m%d_%H%M%S')}"
    folder, n = root / stem, 1
    while folder.exists():
        n += 1
        folder = root / f"{stem}_{n}"
    return folder


class EpisodeRecorder(threading.Thread):
    """Writes every new scene camera frame together with `sample()` taken at that moment."""

    def __init__(
        self,
        camera: FrameSource,
        sample: Callable[[], Sample],
        folder: Path,
        task: str,
        camera_name: str = "",
    ):
        super().__init__(daemon=True)
        self.camera, self.sample = camera, sample
        self.folder, self.task, self.camera_name = folder, task, camera_name
        self.frames = 0
        self.started = time.monotonic()
        self.error = ""
        self._first_t: float | None = None
        self._last_t = 0.0
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self._stop = threading.Event()
        folder.mkdir(parents=True)
        self._csv_file = (folder / "frames.csv").open("w", buffering=1, newline="")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(["frame_index", "t", *STATE_NAMES, *ACTION_NAMES])

    @property
    def seconds(self) -> float:
        return 0.0 if self._first_t is None else self._last_t - self._first_t

    def run(self) -> None:
        seq = 0
        try:
            while not self._stop.is_set():
                try:
                    frame, t, seq = self.camera.read(seq, timeout=0.2)
                except TimeoutError:
                    continue
                self._write(frame, t)
        except Exception as exc:  # reported to the UI, not raised on a daemon thread
            self.error = str(exc) or type(exc).__name__

    def _write(self, frame: np.ndarray, t: float) -> None:
        angles, forces, target = self.sample()
        if self._writer is None:
            h, w = frame.shape[:2]
            self._size = (w, h)
            path = str(self.folder / "scene.avi")
            self._writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"MJPG"), FPS, (w, h))
            if not self._writer.isOpened():
                raise RuntimeError(f"cannot write {path}")
            self._first_t = t
        self._writer.write(frame)
        values = [*angles, *forces, *target]
        self._csv.writerow([self.frames, f"{t:.4f}", *(f"{v:.0f}" for v in values)])
        self.frames += 1
        self._last_t = t

    def finish(self, success: bool | None, note: str = "") -> Path | None:
        """Stop recording; keep the episode with its outcome, or delete it when `success` is
        None. Returns the episode folder if it was kept."""
        self._stop.set()
        self.join(timeout=2.0)
        if self._writer is not None:
            self._writer.release()
        self._csv_file.close()
        if success is None or self.frames == 0:
            shutil.rmtree(self.folder, ignore_errors=True)
            return None
        w, h = self._size or (0, 0)
        meta = {
            "format_version": FORMAT_VERSION,
            "task": self.task,
            "success": success,
            "note": note,
            "fps": FPS,
            "frames": self.frames,
            "seconds": round(self.seconds, 3),
            "measured_fps": round((self.frames - 1) / self.seconds, 2) if self.seconds else 0.0,
            "camera": self.camera_name,
            "width": w,
            "height": h,
            "recorded": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "state_names": STATE_NAMES,
            "action_names": ACTION_NAMES,
            "units": "angles and targets 0 (closed) .. 1000 (open); forces in grams",
        }
        (self.folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return self.folder


GRASP_GRAMS = 150.0
SPLIT_ORIGINALS = "split_originals"


def find_grasps(
    forces: np.ndarray,
    fps: float = FPS,
    grams: float = GRASP_GRAMS,
    min_fingers: int = 2,
    bridge_s: float = 0.5,
    min_s: float = 0.5,
) -> list[tuple[int, int]]:
    """Frame ranges [start, end) where at least `min_fingers` of the four fingers press with
    more than `grams`; gaps shorter than `bridge_s` are bridged, holds shorter than `min_s`
    dropped. `forces` has one row per frame and the six actuators as columns."""
    pressing = (forces[:, :4] > grams).sum(axis=1) >= min_fingers
    edges = np.flatnonzero(np.diff(np.r_[0, pressing.astype(int), 0]))
    holds: list[list[int]] = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if holds and start - holds[-1][1] < bridge_s * fps:
            holds[-1][1] = int(end)
        else:
            holds.append([int(start), int(end)])
    return [(a, b) for a, b in holds if b - a >= min_s * fps]


def grasp_episodes(grasps: list[tuple[int, int]], frames: int) -> list[tuple[int, int]]:
    """One frame range per grasp, cut halfway between consecutive grasps."""
    middles = [(b + a2) // 2 for (_, b), (a2, _) in itertools.pairwise(grasps)]
    cuts = [0, *middles, frames]
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def split_episode(folder: Path) -> list[Path]:
    """Split an episode that holds many grasps into one episode per grasp, next to it.

    The original moves to `split_originals/`, where the app and the export skip it. Returns
    the new episode folders; an episode with fewer than two grasps is left as it is.
    """
    meta = json.loads((folder / "meta.json").read_text())
    with (folder / "frames.csv").open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    force_cols = [header.index(f"force_{f}") for f in FINGERS]
    forces = np.array([[float(r[i]) for i in force_cols] for r in rows])
    grasps = find_grasps(forces, meta["fps"])
    if len(grasps) < 2:
        return []
    ranges = grasp_episodes(grasps, len(rows))
    video = cv2.VideoCapture(str(folder / "scene.avi"))
    fourcc = cv2.VideoWriter.fourcc(*"MJPG")
    size = (meta["width"], meta["height"])
    t_col = header.index("t")
    created = []
    try:
        for k, (a, b) in enumerate(ranges, start=1):
            out = folder.with_name(f"{folder.name}_g{k:03d}")
            out.mkdir()
            created.append(out)
            writer = cv2.VideoWriter(str(out / "scene.avi"), fourcc, meta["fps"], size)
            with (out / "frames.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                for i in range(a, b):
                    ok, image = video.read()
                    if not ok:
                        raise ValueError(f"{folder}: video ends at frame {i}")
                    writer.write(image)
                    w.writerow([str(i - a), *rows[i][1:]])
            writer.release()
            seconds = float(rows[b - 1][t_col]) - float(rows[a][t_col])
            part = dict(meta)
            part.update(
                frames=b - a,
                seconds=round(seconds, 3),
                measured_fps=round((b - a - 1) / seconds, 2) if seconds else 0.0,
                source=folder.name,
                source_frames=[a, b],
            )
            (out / "meta.json").write_text(json.dumps(part, indent=2) + "\n")
    except Exception:
        for out in created:
            shutil.rmtree(out, ignore_errors=True)
        raise
    finally:
        video.release()
    originals = folder.parent / SPLIT_ORIGINALS
    originals.mkdir(exist_ok=True)
    folder.rename(originals / folder.name)
    return created


def list_episodes(root: Path) -> list[dict]:
    """Metadata of the kept episodes under `root`, oldest first, with their folder."""
    episodes = []
    for meta_file in sorted(root.glob("episode_*/meta.json")):
        meta = json.loads(meta_file.read_text())
        meta["folder"] = str(meta_file.parent)
        episodes.append(meta)
    return episodes
