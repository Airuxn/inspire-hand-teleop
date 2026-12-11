"""Run a trained policy on the hand and count how often it succeeds.

The policy runs in LeRobot's environment (`learning/run_policy.py`, started with `uv run`).
`PolicyRunner` sends it every new scene camera frame with the measured state, in the same
form the export wrote them, and submits the action it answers to the hand.
"""

from __future__ import annotations

import collections
import csv
import json
import os
import struct
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .demos import FrameSource
from .driver import NUM_DOF
from .training import LEARNING, data_dir

POLICY_SCRIPT = LEARNING / "run_policy.py"
DEFAULT_ACTION_STEPS = 10  # a third of a second at 30 fps
READY, STEP, RESET = b"R", b"S", b"N"
STEP_HEADER = struct.Struct("<HH12f")  # image height, width, state
REPLY = struct.Struct("<6ff")  # action, inference time in ms
EVALUATION_FILE = "evaluation.csv"
EVALUATION_HEADER = [
    "time", "model", "result", "seconds", "peak_force_g", "action_steps", "gentle_grip_g",
]  # fmt: skip


@dataclass
class Model:
    path: Path  # the pretrained_model folder
    run: str  # the training run's folder name
    steps: int  # training steps, 0 when unknown

    @property
    def label(self) -> str:
        return f"{self.run} ({self.steps:,} steps)" if self.steps else self.run

    @property
    def evaluation(self) -> Path:
        return self.path.parents[2] / EVALUATION_FILE


def find_models(root: Path | None = None) -> list[Model]:
    """Trained policies in the data folder, newest run first."""
    root = root or data_dir() / "policies"
    models = []
    for config in root.glob("*/checkpoints/last/pretrained_model/config.json"):
        path = config.parent
        try:
            state = path.parent / "training_state" / "training_step.json"
            steps = int(json.loads(state.read_text())["step"])
        except OSError, ValueError, KeyError, TypeError:
            steps = 0
        models.append(Model(path, path.parents[2].name, steps))
    return sorted(models, key=lambda m: m.run, reverse=True)


def policy_command(uv: str, model: Path, action_steps: int) -> list[str]:
    return [
        uv, "run", str(POLICY_SCRIPT),
        "--model", str(model),
        "--action-steps", str(action_steps),
    ]  # fmt: skip


def record_trial(model: Model, result: str, seconds: float, peak: float, **settings) -> Path:
    """Append one trial to the evaluation file next to the model's training run."""
    path = model.evaluation
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(EVALUATION_HEADER)
        writer.writerow(
            [
                time.strftime("%Y-%m-%d %H:%M:%S"),
                str(model.path),
                result,
                f"{seconds:.1f}",
                f"{peak:.0f}",
                settings.get("action_steps", ""),
                settings.get("gentle_grip_g", ""),
            ]
        )
    return path


def trial_counts(model: Model) -> tuple[int, int]:
    """Successful and failed trials recorded for `model`."""
    try:
        with model.evaluation.open(newline="") as f:
            results = [
                row["result"] for row in csv.DictReader(f) if row["model"] == str(model.path)
            ]
    except OSError:
        return 0, 0
    return results.count("success"), results.count("failed")


class PolicyRunner(threading.Thread):
    """Feeds the policy process the scene camera and the state; submits its actions."""

    def __init__(
        self,
        command: list[str],
        camera: FrameSource,
        state: Callable[[], np.ndarray],
        submit: Callable[[np.ndarray], None],
    ):
        super().__init__(daemon=True)
        self.command, self.camera, self.state, self.submit = command, camera, state, submit
        self.ready = False
        self.error = ""
        self.steps = 0
        self.inference_ms = float("nan")  # slowest reply of the last second
        self.tail: collections.deque[str] = collections.deque(maxlen=12)
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._recent: collections.deque[tuple[float, float]] = collections.deque()
        self._proc: subprocess.Popen | None = None

    def new_trial(self) -> None:
        """Forget the actions planned for the last trial."""
        self._reset.set()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()
        self.join(timeout=5.0)

    def run(self) -> None:
        try:
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            self._proc = proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            self.error = f"could not start the policy: {exc}"
            return
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        threading.Thread(target=self._read_log, args=(proc.stderr,), daemon=True).start()
        try:
            if proc.stdout.read(1) != READY:
                raise EOFError
            self.ready = True
            self._loop(proc.stdin, proc.stdout)
        except EOFError, OSError, struct.error:
            if not self._stop.is_set():
                proc.wait(timeout=5.0)
                self.error = f"the policy stopped (exit code {proc.returncode})"
        except Exception as exc:  # reported to the UI, not raised on a daemon thread
            self.error = str(exc) or type(exc).__name__
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:  # unsent bytes for a process that is gone
                    pass

    def _loop(self, requests, replies) -> None:
        seq = 0
        while not self._stop.is_set():
            try:
                frame, _, seq = self.camera.read(seq, timeout=0.5)
            except TimeoutError:
                continue
            state = self.state()
            if np.isnan(state).any():
                continue
            if self._reset.is_set():
                self._reset.clear()
                requests.write(RESET)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            requests.write(STEP + STEP_HEADER.pack(height, width, *state) + rgb.tobytes())
            requests.flush()
            *action, ms = REPLY.unpack(_read_exact(replies, REPLY.size))
            if self._stop.is_set():
                return
            self.submit(np.clip(np.array(action[:NUM_DOF]), 0, 1000))
            self.steps += 1
            self._note_time(ms)

    def _note_time(self, ms: float) -> None:
        now = time.monotonic()
        self._recent.append((now, ms))
        while now - self._recent[0][0] > 1.0:
            self._recent.popleft()
        self.inference_ms = max(m for _, m in self._recent)

    def _read_log(self, stream) -> None:
        for line in iter(stream.readline, b""):
            text = line.decode(errors="replace").rstrip()
            if text:
                self.tail.append(text)


def _read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) < n:
        raise EOFError
    return data
