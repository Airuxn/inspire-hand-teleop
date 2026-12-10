"""Background thread that streams the newest target to the hand at a fixed rate."""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import numpy as np

from .driver import FINGERS, NUM_DOF, InspireHand, ModbusError
from .grasp import GraspDetector, GripLimiter
from .latency import LatencyRecorder
from .shadow import LagDetector, ShadowHand

LOG_HEADER = (
    ["t", "capture_t", "write_ms"]
    + [f"target_{f}" for f in FINGERS]
    + [f"actual_{f}" for f in FINGERS]
    + [f"force_{f}" for f in FINGERS]
    + [f"contact_{f}" for f in FINGERS]
    + ["grasping"]
    + [f"predicted_{f}" for f in FINGERS]
    + [f"lagging_{f}" for f in FINGERS]
)


class HandLink(threading.Thread):
    def __init__(
        self,
        hand: InspireHand,
        rate_hz: float = 60.0,
        deadband: int = 4,
        read_every: int = 3,
        grip: GripLimiter | None = None,
        shadow: ShadowHand | None = None,
    ):
        super().__init__(daemon=True)
        self.hand = hand
        self.period = 1.0 / rate_hz
        self.deadband = deadband
        self.read_every = read_every
        self.read_always = False  # demonstrations record the state at the camera rate
        self.enabled = True
        self.recorder: LatencyRecorder | None = None

        self.actual = np.full(NUM_DOF, np.nan)
        self.forces = np.full(NUM_DOF, np.nan)
        self.grasp = GraspDetector()
        self.grip = grip or GripLimiter()
        self.shadow = shadow
        self.lag = LagDetector()
        self.speed = 1000.0  # speed register value, for the shadow's prediction
        self.predicted = np.full(NUM_DOF, np.nan)
        self.write_ms = float("nan")
        self.pipeline_ms = float("nan")
        self.errors = 0
        self.last_error = ""
        self.lost = ""  # why the serial port stopped working (unplugged, no power); "" = fine

        self._lock = threading.Lock()
        self._target: np.ndarray | None = None
        self._target_capture_t = 0.0
        self._sent: np.ndarray | None = None
        self._stop_requested = threading.Event()
        self._log_file = None
        self._log = None

    @property
    def sent(self) -> np.ndarray:
        """The last target written to the hand (NaN before the first write)."""
        sent = self._sent
        return np.full(NUM_DOF, np.nan) if sent is None else sent.copy()

    def submit(self, target: np.ndarray, capture_t: float) -> None:
        with self._lock:
            self._target = np.asarray(target, dtype=float).copy()
            self._target_capture_t = capture_t

    def log_to(self, path: Path | None) -> None:
        """Start logging to `path` (CSV), or stop logging when `path` is None."""
        with self._lock:
            if self._log_file:
                self._log_file.close()
            self._log_file = self._log = None
            if path is not None:
                # line-buffered: rows reach the file as they are logged, not in 128 KB blocks
                self._log_file = open(path, "w", buffering=1, newline="")  # noqa: SIM115
                self._log = csv.writer(self._log_file)
                self._log.writerow(LOG_HEADER)

    def stop(self) -> None:
        self._stop_requested.set()
        self.join(timeout=1.0)
        self.log_to(None)

    def run(self) -> None:
        cycle = 0
        next_t = time.monotonic()
        while not self._stop_requested.is_set():
            with self._lock:
                target, capture_t = self._target, self._target_capture_t
            try:
                sent_now = False
                recorder = self.recorder
                self._sync_shadow()
                if target is not None:
                    target = self.grip.apply(target, self.actual, self.forces)
                if self.enabled and target is not None and self._should_send(target):
                    t0 = time.monotonic()
                    self.hand.set_angles(target)
                    t1 = time.monotonic()
                    self.write_ms = (t1 - t0) * 1000
                    self.pipeline_ms = (t1 - capture_t) * 1000
                    self._sent = target
                    sent_now = True
                    if self.shadow is not None:
                        self.shadow.command(t1, target, self.speed)
                    if recorder is not None:
                        recorder.add("command", t1, target)
                # Gentle grip reacts to force, so it reads every cycle (write + 2 reads ~14 ms).
                slow_cycle = cycle % self.read_every == 0 or self.grip.enabled or self.read_always
                if slow_cycle or recorder is not None:
                    t0 = time.monotonic()
                    self.actual = np.array(self.hand.get_angles(), dtype=float)
                    t_read = (t0 + time.monotonic()) / 2
                    if recorder is not None:
                        recorder.add("actual", t_read, self.actual)
                    self._compare(t_read)
                if slow_cycle:
                    self.forces = np.array(self.hand.get_forces(), dtype=float)
                    self.grasp.update(self.forces)
                if sent_now or slow_cycle:
                    self._write_log(capture_t)
            except ModbusError as exc:
                self.errors += 1
                self.last_error = str(exc)
            except OSError as exc:  # serial.SerialException: the port itself is gone
                self.errors += 1
                self.last_error = self.lost = str(exc) or type(exc).__name__
                break
            cycle += 1
            next_t += self.period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()

    def _sync_shadow(self) -> None:
        """The shadow only knows the commands sent while teleoperating; restart it from the
        measured pose whenever teleoperation starts."""
        shadow = self.shadow
        if shadow is None:
            return
        if self.enabled and not shadow.active and not np.isnan(self.actual).any():
            shadow.reset(time.monotonic(), self.actual)
            self.lag.reset()
        elif not self.enabled and shadow.active:
            shadow.stop()
            self.lag.reset()
            self.predicted = np.full(NUM_DOF, np.nan)

    def _compare(self, t: float) -> None:
        if self.shadow is None or not self.shadow.active:
            return
        self.predicted = self.shadow.predict(t)
        self.lag.update(t, self.actual, self.predicted, self.shadow.target)

    def _write_log(self, capture_t: float) -> None:
        with self._lock:
            if self._log is None:
                return
            tgt = self._sent if self._sent is not None else np.full(NUM_DOF, np.nan)
            self._log.writerow(
                [f"{time.monotonic():.4f}", f"{capture_t:.4f}", f"{self.write_ms:.2f}"]
                + [f"{v:.0f}" for v in tgt]
                + [f"{v:.0f}" for v in self.actual]
                + [f"{v:.0f}" for v in self.forces]
                + [int(c) for c in self.grasp.contact]
                + [int(self.grasp.grasping)]
                + [f"{v:.0f}" for v in self.predicted]
                + [int(v) for v in self.lag.lagging]
            )

    def _should_send(self, target: np.ndarray) -> bool:
        if self._sent is None:
            return True
        return bool(np.max(np.abs(np.round(target) - np.round(self._sent))) >= self.deadband)
