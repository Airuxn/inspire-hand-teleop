"""Pinch assist: detect a thumb-index pinch and drive the hand through a fixed grasp sequence.

Continuous retargeting cannot place the thumb precisely enough for the robot fingertips to
meet, so once a pinch is detected the thumb goes to fixed angles first (index held open),
and only when the thumb has arrived does the index close onto it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .driver import FINGERS

INDEX = FINGERS.index("index")
THUMB_BEND = FINGERS.index("thumb_bend")
THUMB_ROTATE = FINGERS.index("thumb_rotate")

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9


@dataclass
class PinchConfig:
    thumb_bend: int = 540
    thumb_rotate: int = 104
    index_min: int = 500  # index never closes further than this before the thumb is in place
    index_final: int = 460
    # The thumb stops at about 546 / 94 for a 540 / 104 command (measured), never exactly on it.
    tolerance: int = 25  # thumb counts as arrived within this many units of its target
    settle_frames: int = 3  # consecutive frames the thumb must stay arrived before the index closes
    # Only without angle feedback (e.g. reads failing): close the index after this long.
    settle_timeout_s: float = 1.5
    # Thumb tip - index tip in the camera image, relative to the hand's size in the image. The
    # 3D world landmarks were tried first: touching tips read anywhere from 0.3 to 0.8 palm
    # lengths depending on how the hand is turned, so no threshold separated pinch from not.
    enter_gap: float = 0.20
    exit_gap: float = 0.30
    min_index_reach: float = 0.45  # index tip - index MCP in 3D, palm lengths; a fist is ~0.27
    frames: int = 3  # consecutive frames needed to enter or leave the pinch

    def robot_pose(self) -> list[float]:
        """The full hand pose at the end of the pinch: other fingers open."""
        return [1000.0, 1000.0, 1000.0, self.index_final, self.thumb_bend, self.thumb_rotate]


@dataclass
class PinchMeasure:
    gap: float  # thumb tip to index tip in the image / largest wrist-to-landmark distance
    index_reach: float  # index tip to index MCP in 3D, palm lengths


def measure(world: np.ndarray, image: np.ndarray, aspect: float = 4 / 3) -> PinchMeasure:
    """`image` holds normalised image coordinates; `aspect` is frame width / height."""
    lm = np.asarray(world, dtype=float)
    palm = max(float(np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])), 1e-6)
    px = np.asarray(image, dtype=float)[:, :2] * (aspect, 1.0)
    size = max(float(np.max(np.linalg.norm(px - px[WRIST], axis=1))), 1e-6)
    return PinchMeasure(
        gap=float(np.linalg.norm(px[THUMB_TIP] - px[INDEX_TIP])) / size,
        index_reach=float(np.linalg.norm(lm[INDEX_TIP] - lm[INDEX_MCP])) / palm,
    )


def is_pinch(m: PinchMeasure, cfg: PinchConfig, active: bool) -> bool:
    """Tips together in the image and the index not curled into the palm."""
    limit = cfg.exit_gap if active else cfg.enter_gap
    return m.gap < limit and m.index_reach > cfg.min_index_reach


class PinchAssist:
    IDLE, THUMB, CLOSE = "", "thumb", "close"

    def __init__(self, config: PinchConfig | None = None):
        self.config = config or PinchConfig()
        self.enabled = True
        self.phase = self.IDLE
        self._hits = self._misses = self._settled = 0
        self._phase_t = 0.0

    def reset(self) -> None:
        self.phase = self.IDLE
        self._hits = self._misses = 0

    def update(
        self, pinching: bool, target: np.ndarray, actual: np.ndarray, now: float
    ) -> np.ndarray:
        """Return `target` with the pinch sequence applied while a pinch is held."""
        cfg = self.config
        if not self.enabled:
            self.reset()
            return target
        if pinching:
            self._hits, self._misses = self._hits + 1, 0
        else:
            self._hits, self._misses = 0, self._misses + 1
        if self.phase == self.IDLE and self._hits >= cfg.frames:
            self.phase, self._phase_t, self._settled = self.THUMB, now, 0
        elif self.phase != self.IDLE and self._misses >= cfg.frames:
            self.phase = self.IDLE
        if self.phase == self.IDLE:
            return target

        out = np.array(target, dtype=float)
        out[THUMB_BEND], out[THUMB_ROTATE] = cfg.thumb_bend, cfg.thumb_rotate
        if self.phase == self.THUMB:
            out[INDEX] = max(out[INDEX], cfg.index_min)
            no_feedback = np.isnan(actual[THUMB_BEND]) or np.isnan(actual[THUMB_ROTATE])
            timed_out = no_feedback and now - self._phase_t >= cfg.settle_timeout_s
            self._settled = self._settled + 1 if self._thumb_arrived(actual) else 0
            if self._settled >= cfg.settle_frames or timed_out:
                self.phase = self.CLOSE
        if self.phase == self.CLOSE:
            out[INDEX] = cfg.index_final
        return out

    def hand_lost(self) -> None:
        """A frame without a hand counts as a miss rather than ending the pinch at once."""
        self._hits, self._misses = 0, self._misses + 1
        if self._misses >= self.config.frames:
            self.phase = self.IDLE

    def _thumb_arrived(self, actual: np.ndarray) -> bool:
        cfg = self.config
        bend, rotate = actual[THUMB_BEND], actual[THUMB_ROTATE]
        if np.isnan(bend) or np.isnan(rotate):
            return False
        return abs(bend - cfg.thumb_bend) <= cfg.tolerance and (
            abs(rotate - cfg.thumb_rotate) <= cfg.tolerance
        )
