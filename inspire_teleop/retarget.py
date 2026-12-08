"""Map MediaPipe hand landmarks to the 6 actuators of the Inspire hand.

Each actuator gets one scalar feature (in radians) computed from 3D world
landmarks, then a per-user calibration maps it linearly onto 0..1000.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .driver import ANGLE_MAX, FINGERS, NUM_DOF

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGER_CHAINS = {
    "little": (17, 18, 19, 20),
    "ring": (13, 14, 15, 16),
    "middle": (9, 10, 11, 12),
    "index": (5, 6, 7, 8),
}
INDEX_MCP, MIDDLE_MCP, LITTLE_MCP = 5, 9, 17

# Robot thumb actuator values at the optional pinch calibration pose.
DEFAULT_PINCH_THUMB_ANGLES = (450.0, 550.0)


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-9 else v


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.arccos(np.clip(np.dot(_unit(u), _unit(v)), -1.0, 1.0)))


def _palm_axes(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors along the palm (wrist -> middle MCP) and across it (little -> index MCP)."""
    up = _unit(lm[MIDDLE_MCP] - lm[WRIST])
    across = lm[INDEX_MCP] - lm[LITTLE_MCP]
    return up, _unit(across - np.dot(across, up) * up)


def finger_curl(lm: np.ndarray, chain: tuple[int, int, int, int]) -> float:
    """MCP flexion (spread removed) + PIP flexion."""
    mcp, pip, dip, _ = chain
    up, across = _palm_axes(lm)
    proximal = lm[pip] - lm[mcp]
    flexion_plane_proximal = proximal - np.dot(proximal, across) * across
    bend_mcp = _angle(up, flexion_plane_proximal)
    bend_pip = _angle(proximal, lm[dip] - lm[pip])
    return bend_mcp + bend_pip


def thumb_bend(lm: np.ndarray) -> float:
    cmc, mcp, ip, tip = THUMB
    return _angle(lm[mcp] - lm[cmc], lm[ip] - lm[mcp]) + _angle(lm[ip] - lm[mcp], lm[tip] - lm[ip])


def palm_normal(lm: np.ndarray, handedness: str) -> np.ndarray:
    n = _unit(np.cross(lm[INDEX_MCP] - lm[WRIST], lm[LITTLE_MCP] - lm[WRIST]))
    return -n if handedness == "Left" else n


def thumb_swing(lm: np.ndarray, handedness: str) -> float:
    """Signed in-plane swing of the thumb metacarpal (outward vs toward the palm)."""
    n = palm_normal(lm, handedness)
    _, across = _palm_axes(lm)
    across = _unit(across - np.dot(across, n) * n)
    thumb = lm[THUMB[1]] - lm[THUMB[0]]
    thumb = thumb - np.dot(thumb, n) * n
    thumb = _unit(thumb)
    x = float(np.dot(thumb, across))
    y = float(np.dot(thumb, np.cross(n, across)))
    swing = math.atan2(y, x)
    return -swing if handedness == "Left" else swing


def features(world_landmarks: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Raw per-actuator features in `FINGERS` order."""
    lm = np.asarray(world_landmarks, dtype=float)
    if lm.shape != (21, 3):
        raise ValueError(f"expected (21, 3) landmarks, got {lm.shape}")
    return np.array(
        [finger_curl(lm, FINGER_CHAINS[name]) for name in FINGERS[:4]]
        + [thumb_bend(lm), thumb_swing(lm, handedness)]
    )


def _linear_angle(feat: float, lo: float, hi: float) -> float:
    span = hi - lo if abs(hi - lo) > 1e-6 else 1e-6
    closure = np.clip((feat - lo) / span, 0.0, 1.0)
    return ANGLE_MAX * (1.0 - closure)


def _three_point_angle(feat: float, lo: float, mid: float, hi: float, mid_angle: float) -> float:
    """Map open (lo)->1000, pinch (mid)->mid_angle, closed (hi)->0 along the feature axis."""
    pts = sorted([(lo, float(ANGLE_MAX)), (mid, mid_angle), (hi, 0.0)], key=lambda p: p[0])
    xs, ys = zip(*pts, strict=True)
    return float(np.clip(np.interp(feat, xs, ys), 0.0, float(ANGLE_MAX)))


@dataclass
class Calibration:
    """Feature values for an open hand and a fist; mapped to 1000 and 0 respectively."""

    open: list[float] = field(default_factory=lambda: [0.15] * 4 + [0.25, -0.85])
    closed: list[float] = field(default_factory=lambda: [2.6] * 4 + [1.1, -1.45])
    pinch: list[float] | None = None
    pinch_angles: list[float] = field(default_factory=lambda: list(DEFAULT_PINCH_THUMB_ANGLES))
    pinch_robot_angles: list[float] | None = None  # full 6-DOF hand pose at the camera pinch

    def to_angles(self, feats: np.ndarray) -> np.ndarray:
        feats = np.asarray(feats, dtype=float)
        return np.array([self._actuator_angle(feats[i], i) for i in range(NUM_DOF)])

    def _pinch_mid_angle(self, i: int) -> float | None:
        if self.pinch_robot_angles is not None and len(self.pinch_robot_angles) == NUM_DOF:
            return self.pinch_robot_angles[i]
        if i == 4:
            return self.pinch_angles[0] if self.pinch_angles else 450.0
        if i == 5 and len(self.pinch_angles) > 1:
            return self.pinch_angles[1]
        return None

    def _actuator_angle(self, feat: float, i: int) -> float:
        lo, hi = self.open[i], self.closed[i]
        if self.pinch is not None:
            mid = self.pinch[i]
            pinch_angle = self._pinch_mid_angle(i)
            if pinch_angle is not None and min(lo, hi) < mid < max(lo, hi):
                return _three_point_angle(feat, lo, mid, hi, pinch_angle)
        return _linear_angle(feat, lo, hi)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        if data["pinch"] is None:
            del data["pinch"]
        if data["pinch_robot_angles"] is None:
            del data["pinch_robot_angles"]
        # write a temporary file and swap it in, so a crash never leaves a half-written file
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"calibration in {path} must be a JSON object")
        pinch = data.get("pinch")
        pinch_angles = data.get("pinch_angles", list(DEFAULT_PINCH_THUMB_ANGLES))
        proa = data.get("pinch_robot_angles")
        calib = cls(
            open=list(data["open"]),
            closed=list(data["closed"]),
            pinch=list(pinch) if pinch is not None else None,
            pinch_angles=list(pinch_angles),
            pinch_robot_angles=list(proa) if proa is not None else None,
        )
        if len(calib.open) != NUM_DOF or len(calib.closed) != NUM_DOF:
            raise ValueError(f"calibration in {path} must have {NUM_DOF} values per pose")
        if calib.pinch is not None and len(calib.pinch) != NUM_DOF:
            raise ValueError(f"pinch in {path} must have {NUM_DOF} values")
        if len(calib.pinch_angles) != 2:
            raise ValueError("pinch_angles must have 2 values (thumb_bend, thumb_rotate)")
        if calib.pinch_robot_angles is not None and len(calib.pinch_robot_angles) != NUM_DOF:
            raise ValueError(f"pinch_robot_angles must have {NUM_DOF} values")
        return calib

    @classmethod
    def load_or_default(cls, path: str | Path | None) -> tuple[Calibration, bool]:
        if path is not None and Path(path).exists():
            return cls.load(path), True
        return cls(), False
