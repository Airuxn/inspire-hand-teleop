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

WRIST, THUMB_TIP, INDEX_MCP, INDEX_DIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 7, 8, 9


@dataclass
class PinchConfig:
    thumb_bend: int = 540
    thumb_rotate: int = 104
    index_min: int = 500  # index never closes further than this before the thumb is in place
    index_final: int = 560
    tolerance: int = 25  # thumb counts as arrived within this many units of its target
    settle_timeout_s: float = 1.5  # close the index anyway if the thumb never reports arrival
    enter_gap: float = 0.30  # thumb tip - index tip distance, in palm lengths
    exit_gap: float = 0.45
    min_index_reach: float = 0.45  # index tip - index MCP; a fist is about 0.26
    frames: int = 3  # consecutive frames needed to enter or leave the pinch


@dataclass
class PinchMeasure:
    gap: float  # thumb tip to index tip
    index_reach: float  # index tip to index MCP
    gap_to_dip: float  # thumb tip to index DIP


def measure(world_landmarks: np.ndarray) -> PinchMeasure:
    lm = np.asarray(world_landmarks, dtype=float)
    palm = max(float(np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])), 1e-6)

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(lm[a] - lm[b])) / palm

    return PinchMeasure(
        gap=dist(THUMB_TIP, INDEX_TIP),
        index_reach=dist(INDEX_TIP, INDEX_MCP),
        gap_to_dip=dist(THUMB_TIP, INDEX_DIP),
    )


def is_pinch(m: PinchMeasure, cfg: PinchConfig, active: bool) -> bool:
    """Tips together, index not curled into the palm, thumb on the tip rather than its side."""
    limit = cfg.exit_gap if active else cfg.enter_gap
    return m.gap < limit and m.index_reach > cfg.min_index_reach and m.gap <= m.gap_to_dip


class PinchAssist:
    IDLE, THUMB, CLOSE = "", "thumb", "close"

    def __init__(self, config: PinchConfig | None = None):
        self.config = config or PinchConfig()
        self.enabled = True
        self.phase = self.IDLE
        self._hits = self._misses = 0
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
            self.phase, self._phase_t = self.THUMB, now
        elif self.phase != self.IDLE and self._misses >= cfg.frames:
            self.phase = self.IDLE
        if self.phase == self.IDLE:
            return target

        out = np.array(target, dtype=float)
        out[THUMB_BEND], out[THUMB_ROTATE] = cfg.thumb_bend, cfg.thumb_rotate
        if self.phase == self.THUMB:
            out[INDEX] = max(out[INDEX], cfg.index_min)
            if self._thumb_arrived(actual) or now - self._phase_t >= cfg.settle_timeout_s:
                self.phase = self.CLOSE
        if self.phase == self.CLOSE:
            out[INDEX] = cfg.index_final
        return out

    def _thumb_arrived(self, actual: np.ndarray) -> bool:
        cfg = self.config
        bend, rotate = actual[THUMB_BEND], actual[THUMB_ROTATE]
        if np.isnan(bend) or np.isnan(rotate):
            return False
        return abs(bend - cfg.thumb_bend) <= cfg.tolerance and (
            abs(rotate - cfg.thumb_rotate) <= cfg.tolerance
        )
