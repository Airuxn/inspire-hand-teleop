"""Emulated serial port whose actuators are the MuJoCo digital twin instead of a constant rate."""

from __future__ import annotations

import importlib.util

from ..sim_serial import Clock, FakeInspireSerial


def twin_available() -> bool:
    """True when the optional `sim` extra (MuJoCo) is installed."""
    return importlib.util.find_spec("mujoco") is not None


class TwinSerial(FakeInspireSerial):
    """`FakeInspireSerial` with the fitted actuators and MuJoCo joints of `DigitalTwin`.

    The Modbus registers, force calibration and simulated objects behave as in the base class;
    only the motion comes from the twin: dead time, speed limits, end offsets and the thumb
    stopping on closed fingers.
    """

    def __init__(self, slave_id: int = 1, latency: bool = False, clock: Clock | None = None):
        from .mujoco_twin import DigitalTwin

        super().__init__(slave_id, latency, clock)
        self.twin = DigitalTwin()
        self._t0 = self.clock.monotonic()
        self._sent: tuple[list[int], list[int]] | None = None

    def write(self, data: bytes) -> int:
        n = super().write(data)
        # the base class steps before applying a write; step again so a new target starts its
        # dead time when it was written, not at the next request
        self._step()
        return n

    def _move(self, targets: list[int], speeds: list[int], now: float, dt: float) -> None:
        t = now - self._t0
        if self._sent != (targets, speeds):
            self.twin.run_until(t)
            self.twin.command(targets, speeds)
            self._sent = (list(targets), list(speeds))
        self.twin.run_until(t)
        # contact can push a joint past its range; the hand reports 0..1000
        self._actual = [min(max(float(a), 0.0), 1000.0) for a in self.twin.angles]
