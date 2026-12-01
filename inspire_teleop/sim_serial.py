"""In-process emulation of the hand's serial port, used by `--mock` and the tests.

The real `ModbusRTU` driver runs unchanged on top of it, so mock mode exercises
the same protocol code path as the physical hand.
"""

from __future__ import annotations

import struct
import time
from typing import Protocol

from .driver import NUM_DOF, READ_HOLDING, WRITE_MULTIPLE, WRITE_SINGLE, Reg, crc16

FULL_STROKE_SECONDS = 0.8  # time for a full 0..1000 stroke at speed 1000
SIMULATED_TRANSFER_S = 0.002
# During force calibration the real hand keeps the thumb rotated in, and closes and reopens the
# four fingers in between.
FORCE_CALIBRATION_S = 15.0
CONTACT_GRAMS_PER_UNIT = 2.0  # simulated force per angle unit the target lies past an object
# ERROR, STATUS and TEMP hold one byte per actuator at consecutive addresses; the real hand
# serves each as its own register, so reads in this area step by 1 address instead of 2.
BYTE_AREA = range(Reg.ERROR, Reg.TEMP + NUM_DOF)


class Clock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float, /) -> None: ...


class FakeClock:
    """Manual clock: `sleep` advances time instantly, for fast deterministic tests."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)


def _address(base: int, k: int) -> int:
    return base + k if base in BYTE_AREA else base + 2 * k


class FakeInspireSerial:
    def __init__(self, slave_id: int = 1, latency: bool = False, clock: Clock | None = None):
        self.slave_id = slave_id
        self.latency = latency
        self.clock: Clock = clock or time
        self.is_open = True
        self.regs: dict[int, int] = {Reg.HAND_ID: slave_id}
        for i in range(NUM_DOF):
            self.regs[Reg.ANGLE_SET + 2 * i] = 1000
            self.regs[Reg.ANGLE_ACT + 2 * i] = 1000
            self.regs[Reg.SPEED_SET + 2 * i] = 1000
            self.regs[Reg.FORCE_SET + 2 * i] = 1000
        self._actual = [1000.0] * NUM_DOF
        self._last_step = self.clock.monotonic()
        self._out = bytearray()
        # Angle at which each actuator touches a simulated object (None = nothing in the way).
        self.objects: list[float | None] = [None] * NUM_DOF
        # Raw sensor readings with nothing touching, until a force calibration zeroes them.
        self.force_offsets = [0] * NUM_DOF
        self._calibration_start: float | None = None

    def _step(self) -> None:
        now = self.clock.monotonic()
        dt = now - self._last_step
        self._last_step = now
        start = self._calibration_start
        if start is not None and now - start >= FORCE_CALIBRATION_S:
            self._calibration_start = start = None
            self.force_offsets = [0] * NUM_DOF
        targets, speeds = [], []
        for i in range(NUM_DOF):
            target = self.regs[Reg.ANGLE_SET + 2 * i]
            if start is not None:
                part = (now - start) / FORCE_CALIBRATION_S
                fingers_closed = i < 4 and 1 / 3 <= part < 2 / 3
                target = 590 if i == NUM_DOF - 1 else 30 if fingers_closed else 1000
            targets.append(target)
            speeds.append(self.regs[Reg.SPEED_SET + 2 * i])
        self._move(targets, speeds, now, dt)
        for i, target in enumerate(targets):
            contact = self.objects[i]
            force = 0.0
            if contact is not None and self._actual[i] <= contact:
                self._actual[i] = contact
                force = max(0.0, contact - target) * CONTACT_GRAMS_PER_UNIT
            self.regs[Reg.ANGLE_ACT + 2 * i] = int(round(self._actual[i]))
            self.regs[Reg.FORCE_ACT + 2 * i] = int(round(force + self.force_offsets[i])) & 0xFFFF

    def _move(self, targets: list[int], speeds: list[int], now: float, dt: float) -> None:
        """Advance `self._actual` towards the targets: constant rate, no dead time."""
        for i, (target, speed) in enumerate(zip(targets, speeds, strict=True)):
            max_delta = speed / FULL_STROKE_SECONDS * dt
            self._actual[i] += max(-max_delta, min(max_delta, target - self._actual[i]))

    def write(self, data: bytes) -> int:
        if crc16(data[:-2]) != data[-2:] or data[0] != self.slave_id:
            return len(data)
        self._step()
        func = data[1]
        if func == READ_HOLDING:
            address, count = struct.unpack(">HH", data[2:6])
            values = [self.regs.get(_address(address, k), 0) for k in range(count)]
            body = struct.pack(">BBB", self.slave_id, func, 2 * count)
            body += struct.pack(f">{count}H", *values)
        elif func == WRITE_SINGLE:
            address, value = struct.unpack(">HH", data[2:6])
            self.regs[address] = value
            if address == Reg.FORCE_SENSOR_CALIB and value == 1:
                self._calibration_start = self.clock.monotonic()
            body = data[:6]
        elif func == WRITE_MULTIPLE:
            address, count = struct.unpack(">HH", data[2:6])
            values = struct.unpack(f">{count}H", data[7 : 7 + 2 * count])
            for k, value in enumerate(values):
                self.regs[_address(address, k)] = value
            body = data[:6]
        else:
            body = bytes([self.slave_id, func | 0x80, 0x01])
        self._out += body + crc16(body)
        if self.latency:
            self.clock.sleep(SIMULATED_TRANSFER_S)
        return len(data)

    def read(self, size: int) -> bytes:
        chunk = bytes(self._out[:size])
        del self._out[:size]
        return chunk

    def reset_input_buffer(self) -> None:
        self._out.clear()

    def close(self) -> None:
        self.is_open = False
