from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from inspire_teleop import routines, sim_serial
from inspire_teleop.driver import InspireHand, ModbusRTU
from inspire_teleop.sim_serial import FakeClock, FakeInspireSerial
from inspire_teleop.twin import serial as twin_serial

DATA = Path(__file__).parent / "data"
os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(autouse=True)
def demo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keeps recorded demonstrations out of the real data folder."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    return tmp_path / "xdg" / "inspire-hand-teleop" / "demos"


@pytest.fixture(autouse=True)
def constant_rate_sim(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated hands use the exact constant-rate model unless a test is marked `twin`."""
    if request.node.get_closest_marker("twin") is None:
        monkeypatch.setattr(twin_serial, "twin_available", lambda: False)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Simulated time shared by the fake hand and the routines, so motion tests run instantly."""
    fake = FakeClock()
    monkeypatch.setattr(routines, "time", fake)
    real_cls = sim_serial.FakeInspireSerial

    def make(slave_id: int = 1, latency: bool = False, clock=None) -> FakeInspireSerial:
        return real_cls(slave_id, latency=True, clock=clock or fake)

    monkeypatch.setattr(sim_serial, "FakeInspireSerial", make)
    return fake


@pytest.fixture
def hand(clock: FakeClock) -> InspireHand:
    return InspireHand(ModbusRTU(FakeInspireSerial(latency=True, clock=clock)))


class StillCamera:
    """Stands in for the webcam: returns the same image at ~30 fps."""

    def __init__(self, image):
        self.image, self.seq = image, 0

    def read(self, last_seq: int = 0, timeout: float = 1.0):
        time.sleep(1 / 30)
        self.seq += 1
        return self.image.copy(), time.monotonic(), self.seq

    def close(self) -> None:
        pass


@pytest.fixture
def still_camera(monkeypatch: pytest.MonkeyPatch):
    """`still_camera("victory")` makes every Camera return that test image."""
    import cv2

    from inspire_teleop import session

    def use(name: str) -> None:
        image = cv2.imread(str(DATA / f"{name}.jpg"))
        assert image is not None, name
        monkeypatch.setattr(session, "Camera", lambda index=0: StillCamera(image))

    return use


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll `condition` instead of sleeping a fixed time; robust on slow CI machines."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()
