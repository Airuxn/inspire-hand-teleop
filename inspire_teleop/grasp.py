"""Contact and grasp detection from the fingertip force sensors.

Thresholds come from recordings on the hand after a force sensor zero calibration
(docs/hardware.md, "Force sensors"): closing fully with nothing in the hand read -40 ... 76 g
on the five bending actuators, holding a deodorant bottle read 296 ... 1048 g.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .driver import FINGERS, NUM_DOF

THUMB_BEND = FINGERS.index("thumb_bend")
# thumb_rotate swings the thumb sideways and does not press on an object; it read -27 g while
# standing still during free closing, so it is left out.
CONTACT_ACTUATORS = tuple(i for i, f in enumerate(FINGERS) if f != "thumb_rotate")
OPPOSING = tuple(i for i in CONTACT_ACTUATORS if i != THUMB_BEND)


@dataclass
class GraspConfig:
    contact_on: float = 150.0  # grams; twice the largest reading without an object
    contact_off: float = 100.0  # lower release threshold so a reading near 150 does not flicker


class GraspDetector:
    """Per-actuator contact with hysteresis; a grasp is the thumb plus at least one finger."""

    def __init__(self, config: GraspConfig | None = None):
        self.config = config or GraspConfig()
        self.contact = np.zeros(NUM_DOF, dtype=bool)

    @property
    def grasping(self) -> bool:
        return bool(self.contact[THUMB_BEND] and self.contact[list(OPPOSING)].any())

    def reset(self) -> None:
        self.contact[:] = False

    def update(self, forces: np.ndarray) -> bool:
        """Feed one force reading per actuator (NaN = unknown); returns whether grasping."""
        cfg = self.config
        for i in CONTACT_ACTUATORS:
            f = forces[i]
            if np.isnan(f):
                continue
            self.contact[i] = f >= cfg.contact_off if self.contact[i] else f >= cfg.contact_on
        return self.grasping
