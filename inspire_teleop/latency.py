"""Camera-to-motion latency benchmark: record each stage of the teleop chain and time it.

While you open and close your hand, four signals are recorded per actuator:

- ``raw``: angle from the camera frame, before smoothing (stamped with the frame's capture time)
- ``smoothed``: the same after the One Euro filter (capture time)
- ``command``: the target written to the hand (time the Modbus write finished)
- ``actual``: the angle the hand reports (time of the Modbus read)

Each full open/close movement makes every signal cross the middle of its range. The time
between those crossings is the latency of each stage. Camera exposure and USB transfer happen
before a frame is stamped and are not included.
"""

from __future__ import annotations

import csv
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .driver import FINGERS, NUM_DOF

KINDS = ("raw", "smoothed", "command", "actual")
STAGES = (
    ("filter", "raw", "smoothed"),
    ("processing + bus", "smoothed", "command"),
    ("hand motion", "command", "actual"),
    ("total", "raw", "actual"),
)
MIN_RANGE = 300  # the raw angle must swing at least this far for a transition to count
MAX_LAG = 1.0  # seconds; a stage that takes longer is treated as a missed transition


class LatencyRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: list[tuple[str, float, np.ndarray]] = []

    def add(self, kind: str, t: float, values: np.ndarray) -> None:
        with self._lock:
            self.rows.append((kind, t, np.asarray(values, dtype=float).copy()))

    def series(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            rows = sorted((t, v) for k, t, v in self.rows if k == kind)
        if not rows:
            return np.empty(0), np.empty((0, NUM_DOF))
        return np.array([t for t, _ in rows]), np.array([v for _, v in rows])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "t", *FINGERS])
            w.writerows([k, f"{t:.5f}", *(f"{x:.1f}" for x in v)] for k, t, v in self.rows)

    @classmethod
    def load(cls, path: Path) -> LatencyRecorder:
        rec = cls()
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                rec.add(r["kind"], float(r["t"]), np.array([float(r[n]) for n in FINGERS]))
        return rec


def crossings(
    t: np.ndarray, v: np.ndarray, level: float, hysteresis: float, hold: bool = False
) -> list[tuple[float, int]]:
    """Times at which `v` crosses `level` (+1 rising, -1 falling), ignoring wiggles < hysteresis.

    `hold` treats the signal as piecewise constant (commands): the crossing is the first sample
    on the new side instead of a linear interpolation between samples.
    """
    out: list[tuple[float, int]] = []
    state = 0
    for k in range(len(v)):
        if v[k] >= level + hysteresis:
            side = 1
        elif v[k] <= level - hysteresis:
            side = -1
        else:
            continue
        if state and side != state:
            j = k
            while j > 0 and (v[j - 1] - level) * side > 0:
                j -= 1
            if hold or j == 0 or v[j] == v[j - 1]:
                out.append((float(t[j]), side))
            else:
                frac = (level - v[j - 1]) / (v[j] - v[j - 1])
                out.append((float(t[j - 1] + frac * (t[j] - t[j - 1])), side))
        state = side
    return out


@dataclass
class LatencyReport:
    lags_ms: dict[str, list[float]] = field(default_factory=lambda: {s[0]: [] for s in STAGES})
    transitions: dict[str, int] = field(default_factory=dict)
    frame_interval_ms: float = float("nan")
    software_ms: float = float("nan")  # frame capture -> command written, median per frame

    @property
    def count(self) -> int:
        return sum(self.transitions.values())

    def lines(self) -> list[str]:
        if not self.count:
            return [
                "No full open/close movements found. Open and close your whole hand fully, "
                "about once per second, with teleoperation running."
            ]
        used = ", ".join(f"{name} {n}" for name, n in self.transitions.items() if n)
        out = [f"{self.count} transitions ({used})", "stage               median    p90    min"]
        for stage, _, _ in STAGES:
            lags = np.array(self.lags_ms[stage])
            out.append(
                f"{stage:18s} {np.median(lags):6.0f} {np.percentile(lags, 90):6.0f} "
                f"{lags.min():6.0f} ms"
            )
        if not np.isnan(self.frame_interval_ms):
            out.append(
                f"camera frames {self.frame_interval_ms:.0f} ms apart "
                f"({1000 / self.frame_interval_ms:.1f} fps); software per frame "
                f"{self.software_ms:.0f} ms (capture -> command written)"
            )
        out.append("Not included: camera exposure and USB transfer before the frame arrives.")
        return out


def analyze(rec: LatencyRecorder) -> LatencyReport:
    series = {kind: rec.series(kind) for kind in KINDS}
    report = LatencyReport()
    t_frames, t_commands = series["raw"][0], series["command"][0]
    if len(t_frames) > 1 and len(t_commands):
        report.frame_interval_ms = float(np.median(np.diff(t_frames)) * 1000)
        # each command comes from the newest frame captured before it was written
        source = np.searchsorted(t_frames, t_commands) - 1
        ok = source >= 0
        report.software_ms = float(np.median(t_commands[ok] - t_frames[source[ok]]) * 1000)
    for i, name in enumerate(FINGERS):
        raw = series["raw"][1][:, i]
        report.transitions[name] = 0
        if len(raw) < 10:
            continue
        lo, hi = np.percentile(raw, [10, 90])
        if hi - lo < MIN_RANGE:
            continue
        level, hyst = (lo + hi) / 2, 0.25 * (hi - lo)
        found = {
            kind: crossings(series[kind][0], series[kind][1][:, i], level, hyst, kind == "command")
            for kind in KINDS
        }
        for t0, side in found["raw"]:
            times = {"raw": t0}
            for prev, kind in zip(KINDS, KINDS[1:], strict=False):
                times[kind] = next(
                    (
                        tc
                        for tc, s in found[kind]
                        if s == side and times[prev] - 0.05 <= tc <= times[prev] + MAX_LAG
                    ),
                    float("nan"),
                )
                if np.isnan(times[kind]):
                    break
            if any(np.isnan(times.get(k, np.nan)) for k in KINDS):
                continue
            report.transitions[name] += 1
            for stage, a, b in STAGES:
                report.lags_ms[stage].append((times[b] - times[a]) * 1000)
    return report
