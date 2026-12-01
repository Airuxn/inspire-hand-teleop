import csv
import time
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from conftest import wait_until

from inspire_teleop import cli
from inspire_teleop.driver import FINGERS, NUM_DOF, InspireHand, ModbusError
from inspire_teleop.grasp import GraspConfig, GraspDetector, GripLimiter
from inspire_teleop.routines import force_calibration, hand_check, wait_settled
from inspire_teleop.session import TeleopSession
from inspire_teleop.sim_serial import FakeInspireSerial

DOCS_DATA = Path(__file__).parent.parent / "docs" / "data"
THUMB_BEND, INDEX = FINGERS.index("thumb_bend"), FINGERS.index("index")


def replay(name: str) -> list[tuple[str, bool, np.ndarray]]:
    """Run a recording from scripts/force_probe.py through the detector, sample by sample."""
    det = GraspDetector()
    out = []
    with (DOCS_DATA / name).open() as f:
        for row in csv.DictReader(f):
            forces = np.array([float(row[f"force_{f}"]) for f in FINGERS])
            out.append((row["phase"], det.update(forces), det.contact.copy()))
    return out


def test_closing_on_nothing_never_detects_contact():
    samples = replay("force_close_free_2026-12-01.csv")
    assert {phase for phase, _, _ in samples} == {"open", "closing", "holding", "opening"}
    assert not any(contact.any() for _, _, contact in samples)


def test_holding_a_bottle_is_a_grasp_with_every_finger_in_contact():
    samples = replay("force_close_deodorant_2026-12-01.csv")
    holding = [(g, c) for phase, g, c in samples if phase == "holding"]
    assert holding and all(g and c[:5].all() for g, c in holding)
    assert not any(g for phase, g, _ in samples if phase == "open")
    assert not samples[-1][1], "contact ends once the hand has reopened"


def test_hysteresis_and_unknown_readings():
    det = GraspDetector(GraspConfig(contact_on=150, contact_off=100))
    forces = np.zeros(NUM_DOF)
    forces[INDEX] = 140
    det.update(forces)
    assert not det.contact[INDEX]
    forces[INDEX] = 160
    det.update(forces)
    forces[INDEX] = 120
    det.update(forces)
    assert det.contact[INDEX], "stays in contact above the release threshold"
    det.update(np.full(NUM_DOF, np.nan))
    assert det.contact[INDEX], "a missing reading keeps the last state"
    forces[INDEX] = 90
    det.update(forces)
    assert not det.contact[INDEX]


def test_grasp_needs_thumb_and_a_finger():
    det = GraspDetector()
    forces = np.zeros(NUM_DOF)
    forces[INDEX] = 400
    assert not det.update(forces)
    forces[THUMB_BEND] = 400
    assert det.update(forces)
    forces[INDEX] = 0
    assert not det.update(forces)
    rotate_only = np.zeros(NUM_DOF)
    rotate_only[FINGERS.index("thumb_rotate")] = 1000
    det.reset()
    det.update(rotate_only)
    assert not det.contact.any(), "thumb rotation never counts as contact"


def test_grip_limiter_holds_at_the_limit_until_the_webcam_opens():
    grip = GripLimiter(grams=300)
    target, actual, forces = np.zeros(NUM_DOF), np.full(NUM_DOF, 450.0), np.zeros(NUM_DOF)
    forces[INDEX] = 320
    assert np.array_equal(grip.apply(target, actual, forces), target), "off by default"
    grip.enabled = True
    out = grip.apply(target, actual, forces)
    assert out[INDEX] == 450 and out[FINGERS.index("ring")] == 0
    forces[INDEX], actual[INDEX] = 0, 430
    assert grip.apply(target, actual, forces)[INDEX] == 450, "stays held when the force drops"
    target[INDEX] = 600
    assert grip.apply(target, actual, forces)[INDEX] == 600, "opening past the hold releases"
    target[INDEX] = 0
    assert grip.apply(target, actual, forces)[INDEX] == 0
    rotate = np.zeros(NUM_DOF)
    rotate[FINGERS.index("thumb_rotate")] = 900
    assert grip.apply(target, actual, rotate)[FINGERS.index("thumb_rotate")] == 0
    grip.apply(target, actual, np.full(NUM_DOF, np.nan))
    grip.enabled = False
    grip.apply(target, actual, forces)
    assert np.isnan(grip.hold).all(), "switching off releases every finger"


def test_simulated_object_stops_the_finger_and_reports_force(hand):
    hand.bus.ser.objects[INDEX] = 300
    hand.set_angles([0] * NUM_DOF)
    wait_settled(hand)
    assert hand.get_angles()[INDEX] == 300
    assert hand.get_forces()[INDEX] == 600
    assert hand.get_forces()[FINGERS.index("ring")] == 0


def test_force_calibration_waits_for_the_routine_and_zeroes(hand):
    hand.bus.ser.force_offsets = [-10, -3, 5, -48, -51, 130]
    lines: list[str] = []
    result = force_calibration(hand, report=lines.append)
    assert result.before == [-10, -3, 5, -48, -51, 130]
    assert result.after == [0] * NUM_DOF
    assert 15.0 <= result.seconds < 17.0
    assert "moves by itself" in lines[0] and "zeroed" in lines[1]
    assert hand.get_angles() == [1000] * NUM_DOF


def test_hand_check_runs_finger_test_then_zeroing(hand):
    hand.bus.ser.force_offsets = [0, 0, 0, 0, 0, 90]
    lines: list[str] = []
    assert hand_check(hand, report=lines.append) == [0] * NUM_DOF
    assert lines[0].startswith("1/2") and sum("measured  400" in line for line in lines) == 6
    assert any(line.startswith("2/2") for line in lines)
    assert lines[-1] == "Error flags: none"
    assert hand.get_forces() == [0] * NUM_DOF


def test_force_calibration_skips_the_moment_the_hand_does_not_answer(hand, monkeypatch):
    real_get_angles, calls = InspireHand.get_angles, [0]

    def flaky(self):
        calls[0] += 1
        if 100 <= calls[0] < 110:  # silent for a few polls, like the real hand near the end
            raise ModbusError("timeout: expected 2 bytes, got 0")
        return real_get_angles(self)

    monkeypatch.setattr(InspireHand, "get_angles", flaky)
    result = force_calibration(hand, report=lambda _: None)
    assert calls[0] > 110 and result.after == [0] * NUM_DOF


def test_force_calibration_times_out_if_the_hand_never_moves(hand, monkeypatch):
    monkeypatch.setattr(InspireHand, "start_force_calibration", lambda self: None)
    with pytest.raises(RuntimeError, match="did not finish"):
        force_calibration(hand, report=lambda _: None, timeout=3.0)


def test_cli_force_zero_mock(clock, capsys):
    cli.main(["force-zero", "--mock"])
    assert "Force sensors zeroed" in capsys.readouterr().out


def test_session_reports_grasp_and_logs_contact(tmp_path):
    session = TeleopSession(tmp_path / "calib.json")
    try:
        log = tmp_path / "run.csv"
        session.set_logging(log)
        session.connect(None, mock=True)
        assert session.hand is not None and session.link is not None
        fake = cast(FakeInspireSerial, session.hand.bus.ser)
        fake.objects[INDEX] = fake.objects[THUMB_BEND] = 400
        session.set_teleop(True)
        session.link.submit(np.zeros(NUM_DOF), time.monotonic())
        assert wait_until(lambda: session.snapshot().grasping)
        assert session.snapshot().contact[[INDEX, THUMB_BEND]].all()
        session.set_logging(None)
        rows = list(csv.DictReader(log.open()))
        assert rows[-1]["grasping"] == "1" and rows[-1]["contact_index"] == "1"
        assert rows[-1]["contact_ring"] == "0"
    finally:
        session.close()


def test_gentle_grip_stops_squeezing_a_simulated_object(tmp_path):
    session = TeleopSession(tmp_path / "calib.json")
    try:
        session.grip.enabled, session.grip.grams = True, 300
        session.connect(None, mock=True)
        hand, link = session.hand, session.link
        assert hand is not None and link is not None
        fake = cast(FakeInspireSerial, hand.bus.ser)
        fake.objects[INDEX] = 400
        session.set_teleop(True)
        link.submit(np.zeros(NUM_DOF), time.monotonic())
        assert wait_until(lambda: session.snapshot().held[INDEX])
        assert wait_until(lambda: hand.get_target_angles()[INDEX] >= 400)
        assert hand.get_forces()[INDEX] < 300
        assert hand.get_target_angles()[FINGERS.index("ring")] == 0
    finally:
        session.close()
