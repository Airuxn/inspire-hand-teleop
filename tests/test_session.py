import csv
import termios
import threading
import time

import numpy as np
import pytest
from conftest import wait_until
from test_retarget import synthetic_hand

from inspire_teleop.driver import InspireHand, ModbusError, ModbusRTU
from inspire_teleop.retarget import Calibration
from inspire_teleop.session import CALIBRATION_SAMPLES, TeleopSession, pick_hand
from inspire_teleop.tracking import HandObservation


@pytest.fixture
def session(tmp_path):
    s = TeleopSession(tmp_path / "calib.json")
    yield s
    s.close()


def observation(
    curl: float, handedness: str = "Right", score: float = 0.9, thumb_curl: float = 0.0
) -> HandObservation:
    world = synthetic_hand(curl, thumb_curl)
    return HandObservation(
        world=world,
        image=0.5 + 3 * world[:, :2],
        handedness=handedness,
        score=score,
    )


def test_save_calibration_keeps_previous_values_for_tiny_ranges(session, tmp_path):
    default = Calibration()
    session._calib_results = {
        "open": [0.1, 0.1, 0.1, 0.1, 0.2, 0.0],
        "closed": [2.5, 2.5, 2.5, 0.15, 1.0, 0.5],
    }
    assert session.save_calibration() == ["index"]
    saved = Calibration.load(tmp_path / "calib.json")
    assert saved.open[0] == 0.1 and saved.closed[0] == 2.5
    assert saved.open[3] == default.open[3] and saved.closed[3] == default.closed[3]
    assert session.calibrated


def test_calibration_records_median_of_samples(session):
    session.start_calibration_pose("open")
    for _ in range(CALIBRATION_SAMPLES):
        session._process(observation(0.0), time.monotonic())
    session.start_calibration_pose("closed")
    for _ in range(CALIBRATION_SAMPLES):
        session._process(observation(1.2, thumb_curl=0.8), time.monotonic())
    assert session.calibration_ready()
    assert session.recorded_poses() == ["open", "closed"]
    assert session.save_calibration() == []
    assert session.calibration.closed[3] > 2.0


def test_calibration_ready_without_pinch(session):
    session._calib_results = {"open": [0.0] * 6, "closed": [1.0] * 6}
    assert session.calibration_ready()


def test_thumb_in_out_override_rotate_endpoints(session, tmp_path):
    session._calib_results = {
        "open": [0.0] * 6,
        "closed": [2.0] * 6,
        "thumb_out": [0.0] * 5 + [-0.8],
        "thumb_in": [0.0] * 5 + [-1.4],
    }
    assert session.save_calibration() == []
    loaded = Calibration.load(tmp_path / "calib.json")
    assert loaded.open[5] == pytest.approx(-0.8)
    assert loaded.closed[5] == pytest.approx(-1.4)


def test_save_calibration_stores_optional_pinch(session, tmp_path):
    session._calib_results = {
        "open": [0.0] * 6,
        "closed": [2.0] * 6,
        "pinch": [0.5] * 4 + [0.7, 0.2],
    }
    assert session.save_calibration() == []
    loaded = Calibration.load(tmp_path / "calib.json")
    assert loaded.pinch == [0.5] * 4 + [0.7, 0.2]
    assert loaded.pinch_robot_angles == [1000, 1000, 1000, 460, 540, 104]
    assert loaded.pinch_angles == [540, 104]


def test_an_older_taught_pinch_pose_is_replaced_by_the_preset(tmp_path):
    path = tmp_path / "calib.json"
    Calibration(
        open=[0.0] * 6,
        closed=[2.0] * 6,
        pinch=[0.5] * 6,
        pinch_angles=[578.0, 91.0],
        pinch_robot_angles=[996.0, 994.0, 995.0, 413.0, 578.0, 91.0],
    ).save(path)
    s = TeleopSession(path)
    assert s.calibration.pinch_robot_angles == [1000, 1000, 1000, 460, 540, 104]
    assert s.calibration.pinch_angles == [540, 104]
    s.close()


def test_unknown_calibration_pose_is_rejected(session):
    with pytest.raises(ValueError):
        session.start_calibration_pose("peace")


def test_process_maps_open_and_closed_hand(session):
    session._process(observation(0.0), 1.0)
    assert np.all(session._target[:4] > 900)
    session.filter.reset()
    session._process(observation(1.2), 2.0)
    assert np.all(session._target[:4] < 100)


def test_pick_hand_by_handedness_and_score():
    left, right = observation(0, "Left", 0.6), observation(0, "Right", 0.9)
    assert pick_hand([left, right], "any") is right
    assert pick_hand([left, right], "left") is left
    assert pick_hand([left], "right") is None
    assert pick_hand([], "any") is None


def test_mock_connect_stream_and_disconnect(session):
    assert session.connect(None, mock=True) == 1
    session.set_teleop(True)
    target = [0, 100, 200, 300, 400, 500]
    session.link.submit(np.array(target), time.monotonic())
    assert wait_until(lambda: np.allclose(session.hand.get_angles(), target, atol=5))
    session.disconnect()
    assert session.hand is None and not session.teleop_on


@pytest.mark.twin
def test_simulated_hand_runs_the_twin_when_mujoco_is_installed(session):
    pytest.importorskip("mujoco")
    session.connect(None, mock=True)
    assert wait_until(lambda: session.snapshot().twin)
    session.set_teleop(True)
    target = [200, 200, 200, 200, 1000, 1000]
    session.link.submit(np.array(target), time.monotonic())
    assert wait_until(lambda: np.allclose(session.hand.get_angles(), target, atol=15))
    session.disconnect()
    session.use_twin = False
    session.connect(None, mock=True)
    assert not session.twin
    assert wait_until(lambda: session.snapshot().connected and not session.snapshot().twin)


def test_shadow_flags_a_finger_blocked_by_an_object(session):
    session.connect(None, mock=True)
    assert np.isnan(session.snapshot().predicted).all(), "no prediction before teleoperation"
    index = 3
    session.hand.bus.ser.objects[index] = 600.0
    session.set_teleop(True)
    session.link.submit(np.array([1000, 1000, 1000, 0, 1000, 1000]), time.monotonic())
    assert wait_until(lambda: session.snapshot().lagging[index], timeout=5)
    snap = session.snapshot()
    assert snap.lagging.sum() == 1 and snap.shadow_model == "constant-rate model"
    assert snap.predicted[index] < 100 and snap.actual[index] == 600
    session.set_teleop(False)
    assert wait_until(lambda: np.isnan(session.snapshot().predicted).all())
    assert not session.snapshot().lagging.any()


def test_a_finger_stopped_by_gentle_grip_is_not_behind_the_prediction(session):
    session.connect(None, mock=True)
    session.grip.enabled, session.grip.grams = True, 300
    index = 3
    session.hand.bus.ser.objects[index] = 600.0
    session.set_teleop(True)
    flagged = False
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        session.link.submit(np.array([1000, 1000, 1000, 0, 1000, 1000]), time.monotonic())
        flagged |= bool(session.snapshot().lagging[index])
        time.sleep(0.02)
    snap = session.snapshot()
    assert snap.held[index] and snap.predicted[index] == pytest.approx(600, abs=5)
    assert not flagged


def test_real_hand_is_shadowed_by_the_fitted_model(session, monkeypatch):
    from inspire_teleop.sim_serial import FakeInspireSerial

    opened = InspireHand(ModbusRTU(FakeInspireSerial()))
    monkeypatch.setattr(InspireHand, "open", lambda *args: opened)
    session.connect("/dev/ttyUSB0")
    session.set_teleop(True)
    assert wait_until(lambda: session.snapshot().shadow_model == "motor model")


def test_link_without_a_shadow_predicts_nothing():
    from inspire_teleop.link import HandLink
    from inspire_teleop.sim_serial import FakeInspireSerial

    link = HandLink(InspireHand(ModbusRTU(FakeInspireSerial())))
    link.start()
    link.submit(np.full(6, 500.0), time.monotonic())
    assert wait_until(lambda: link.actual[0] < 900)
    link.stop()
    assert np.isnan(link.predicted).all() and not link.lag.lagging.any()


def test_shadow_uses_the_speed_setting(session):
    session.connect(None, mock=True)
    session.set_motion_limits(300, 500)
    assert session.link.speed == 300
    session.set_teleop(True)
    session.link.submit(np.full(6, 0.0), time.monotonic())
    assert wait_until(lambda: 0 < session.hand.get_angles()[0] < 900)
    time.sleep(1.0)
    snap = session.snapshot()
    assert np.abs(snap.predicted - snap.actual).max() < 60
    assert not snap.lagging.any()


def test_teleop_requires_a_connected_hand(session):
    session.set_teleop(True)
    assert not session.teleop_on


def test_connect_without_port_raises(session):
    with pytest.raises(ValueError):
        session.connect(None, mock=False)


def test_motion_limits_open_hand_and_clear_errors(session):
    session.connect(None, mock=True)
    session.set_motion_limits(300, 200)
    assert session.hand.bus.read_registers(1522, 6) == [300] * 6
    assert session.hand.bus.read_registers(1498, 6) == [200] * 6
    session.set_teleop(True)
    session.open_hand()
    assert not session.teleop_on
    session.link.errors, session.link.last_error = 3, "x"
    session.clear_errors()
    assert session.link.errors == 0


def test_logging_writes_csv(session, tmp_path):
    log = tmp_path / "run.csv"
    session.set_logging(log)
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.link.submit(np.full(6, 500.0), time.monotonic())
    assert wait_until(lambda: len(log.read_text().splitlines()) > 5)
    session.set_logging(None)
    rows = list(csv.DictReader(log.open()))
    assert "target_index" in rows[0] and "force_thumb_rotate" in rows[0]
    assert rows[-1]["predicted_index"] != "nan" and rows[-1]["lagging_index"] == "0"


def test_every_teleoperation_session_gets_its_own_log(session, tmp_path):
    folder = tmp_path / "logs"
    session.set_auto_log(folder)
    session.set_teleop(True)
    assert not folder.exists(), "no hand: teleoperation does not start, nothing is logged"
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.link.submit(np.full(6, 500.0), time.monotonic())
    first = session.log_path
    assert first is not None and first.parent == folder
    assert wait_until(lambda: len(first.read_text().splitlines()) > 3)
    session.set_teleop(True)  # already running: same file
    assert session.log_path == first
    session.set_teleop(False)
    assert session.log_path is None and session.link.recorder is None
    session.set_teleop(True)
    second = session.log_path
    assert second is not None and second != first, "a new file, even within the same second"
    session.set_auto_log(None)
    assert session.log_path is None and session.teleop_on
    session.set_auto_log(folder)
    third = session.log_path
    assert third is not None and third not in (first, second)
    session.disconnect()
    assert session.log_path is None
    assert len(list(folder.glob("teleop_*.csv"))) == 3


def test_auto_log_ends_when_the_hand_is_unplugged(session, tmp_path):
    session.set_auto_log(tmp_path)
    session.connect(None, mock=True)
    session.set_teleop(True)
    assert session.log_path is not None
    unplug(session)
    assert wait_until(lambda: session.snapshot().connection_lost)
    assert session.log_path is None


def test_a_log_path_set_by_hand_is_kept(session, tmp_path):
    manual = tmp_path / "run.csv"
    session.set_logging(manual)
    session.set_auto_log(tmp_path / "logs")
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.set_teleop(False)
    assert session.log_path == manual and not (tmp_path / "logs").exists()


def test_routine_blocks_teleop_until_done(session):
    session.connect(None, mock=True)
    release, done = threading.Event(), threading.Event()
    errors = []
    session.run_routine(
        "test", lambda hand: release.wait(2), on_done=lambda e: (errors.append(e), done.set())
    )
    session.set_teleop(True)
    assert session.busy == "test" and not session.teleop_on
    release.set()
    assert done.wait(2)
    assert errors == [None]
    session.set_teleop(True)
    assert session.teleop_on


def test_routine_errors_are_reported(session):
    session.connect(None, mock=True)
    done = threading.Event()
    errors = []

    def broken(hand):
        raise RuntimeError("boom")

    session.run_routine("broken", broken, on_done=lambda e: (errors.append(e), done.set()))
    assert done.wait(2)
    assert isinstance(errors[0], RuntimeError) and session.busy == ""


def test_snapshot_reflects_state(session):
    session.connect(None, mock=True)
    assert wait_until(lambda: session.snapshot().connected)
    snap = session.snapshot()
    assert snap.mock and not snap.camera_on and snap.frame is None


def unplug(session: TeleopSession, where: str = "reset_input_buffer") -> None:
    """Make the serial port fail like a pulled CH340 cable.

    Recorded on the hand: pyserial's reset_input_buffer raises termios.error (not an
    OSError); write and read raise SerialException (an OSError).
    """

    def unplugged(*args) -> None:
        if where == "reset_input_buffer":
            raise termios.error(5, "Input/output error")
        raise OSError(5, "Input/output error")

    assert session.hand is not None
    setattr(session.hand.bus.ser, where, unplugged)


@pytest.mark.parametrize("where", ["reset_input_buffer", "write"])
def test_unplugged_hand_is_reported_and_can_be_reconnected(session, where):
    session.connect(None, mock=True)
    session.set_teleop(True)
    unplug(session, where)
    assert wait_until(lambda: session.snapshot().connection_lost)
    snap = session.snapshot()
    assert not snap.connected and not snap.teleop_on
    assert snap.connection_lost == "[Errno 5] Input/output error"
    session.disconnect()  # nothing left to close; must not raise
    assert session.connect(None, mock=True) == 1
    assert wait_until(lambda: session.snapshot().connected)
    assert session.snapshot().connection_lost == ""


def test_failed_connect_closes_the_port(session, monkeypatch):
    closed = []

    def no_answer(self):
        raise ModbusError("timeout: expected 2 bytes, got 0")

    monkeypatch.setattr(InspireHand, "hand_id", no_answer)
    monkeypatch.setattr(InspireHand, "close", lambda self: closed.append(self))
    with pytest.raises(ModbusError):
        session.connect(None, mock=True)
    assert len(closed) == 1 and session.hand is None and session.link is None


def test_camera_timeouts_keep_the_loop_running(session):
    reads = []

    class SilentCamera:
        def read(self, seq, timeout):
            reads.append(seq)
            raise TimeoutError

        def close(self):
            pass

    session.tracker = object()
    session.camera = SilentCamera()
    assert wait_until(lambda: len(reads) >= 3)
    session.camera = session.tracker = None
    assert session.snapshot().frame is None


def test_disconnect_does_not_raise_on_a_dead_port(session):
    session.connect(None, mock=True)
    assert session.link is not None and session.hand is not None
    session.link.stop()  # the port dies before the link notices: disconnect hits it first
    unplug(session)
    session.hand.bus.ser.close = lambda: (_ for _ in ()).throw(termios.error(9, "Bad fd"))
    session.disconnect()
    assert session.hand is None and session.link is None


@pytest.mark.parametrize("content", ['{"open": [1, 2', '{"open": [1, 2]}', "[]"])
def test_damaged_calibration_falls_back_to_default(tmp_path, content):
    path = tmp_path / "calib.json"
    path.write_text(content)
    s = TeleopSession(path)
    try:
        assert not s.calibrated and s.calibration == Calibration()
        assert "Could not read the calibration" in s.calibration_warning
        assert (tmp_path / "calib.json.broken").read_text() == content
        assert not path.exists()
    finally:
        s.close()


def test_damaged_calibration_that_cannot_be_moved_stays_in_place(tmp_path, monkeypatch):
    path = tmp_path / "calib.json"
    path.write_text("{")

    def read_only(self, target):
        raise PermissionError("read-only")

    monkeypatch.setattr(type(path), "replace", read_only)
    s = TeleopSession(path)
    try:
        assert "left it in place" in s.calibration_warning and path.exists()
    finally:
        s.close()


def test_calibration_is_written_atomically(tmp_path):
    path = tmp_path / "calib.json"
    Calibration().save(path)
    Calibration(open=[0.2] * 6).save(path)
    assert Calibration.load(path).open == [0.2] * 6
    assert sorted(p.name for p in tmp_path.iterdir()) == ["calib.json"]
