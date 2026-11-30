import pytest

from inspire_teleop.calibration_flow import STEPS, CalibrationFlow
from inspire_teleop.retarget import Calibration
from inspire_teleop.session import Snapshot, TeleopSession

POSES = {
    "open": [0.2, 0.2, 0.2, 0.2, 0.3, -0.8],
    "closed": [2.5, 2.5, 2.5, 2.5, 1.1, -1.4],
    "thumb_out": [0.2, 0.2, 0.2, 0.2, 0.3, -0.6],
    "thumb_in": [0.2, 0.2, 0.2, 0.2, 0.6, -1.6],
    "pinch": [0.3, 0.3, 0.3, 1.2, 0.8, -1.1],
}
HAND, NO_HAND = Snapshot(hand_detected=True), Snapshot(hand_detected=False)


@pytest.fixture
def session(tmp_path, monkeypatch):
    s = TeleopSession(tmp_path / "calib.json")
    poses = dict(POSES)

    def record_instantly(pose: str) -> None:
        s._calib_results[pose] = list(poses[pose])

    monkeypatch.setattr(s, "start_calibration_pose", record_instantly)
    s.poses = poses  # type: ignore[attr-defined]
    yield s
    s.close()


def run_step(flow: CalibrationFlow, t: float) -> float:
    """Hand in view through reading, countdown and recording; returns the new time."""
    flow.tick(HAND, t)
    flow.tick(HAND, t + 5.1)
    flow.tick(HAND, t + 8.2)
    flow.tick(HAND, t + 8.3)
    return t + 9


def test_full_flow_records_every_pose_and_saves(session):
    flow = CalibrationFlow(session)
    flow.start()
    t = 0.0
    for i in range(len(STEPS)):
        assert (flow.index, flow.state) == (i, flow.READING)
        t = run_step(flow, t)
    assert flow.state == flow.DONE and flow.rejected == []
    saved = Calibration.load(session.calibration_path)
    assert saved.closed[5] == POSES["thumb_in"][5], "thumb in/out set the thumb_rotate range"
    cfg = session.pinch.config
    assert saved.pinch_robot_angles == [
        1000,
        1000,
        1000,
        cfg.index_final,
        cfg.thumb_bend,
        cfg.thumb_rotate,
    ]


def test_each_step_gives_reading_time_before_the_countdown(session):
    flow = CalibrationFlow(session)
    flow.start()
    flow.tick(HAND, 0.0)
    flow.tick(HAND, 4.9)
    assert flow.state == flow.READING and flow.seconds_left(4.0) == pytest.approx(1.0)
    flow.tick(HAND, 5.0)
    assert flow.state == flow.COUNTDOWN, "hand already in view: countdown starts right away"
    t = run_step(flow, 20.0)
    assert (flow.step.pose, flow.state) == ("closed", flow.READING), "next step reads first"
    flow.ready()
    flow.tick(HAND, t)
    assert flow.state == flow.COUNTDOWN, "I'm ready skips the reading time"


def test_countdown_waits_for_the_hand_and_restarts_when_it_leaves(session):
    flow = CalibrationFlow(session)
    flow.start()
    flow.ready()
    flow.tick(NO_HAND, 0.0)
    assert flow.state == flow.WAITING
    flow.tick(HAND, 1.0)
    assert flow.state == flow.COUNTDOWN and flow.seconds_left(2.0) == pytest.approx(2.0)
    flow.tick(NO_HAND, 2.5)
    assert flow.state == flow.WAITING, "hand left during the countdown"
    flow.tick(HAND, 3.0)
    flow.tick(HAND, 5.0)
    assert flow.state == flow.COUNTDOWN, "countdown restarted, not finished"


def test_fist_that_barely_differs_is_flagged_and_can_be_redone(session):
    session.poses["closed"] = list(POSES["open"])
    flow = CalibrationFlow(session)
    flow.start()
    t = run_step(flow, run_step(flow, 0.0))
    assert flow.state == flow.CHECK and "little, ring, middle, index" in flow.message
    session.poses["closed"] = list(POSES["closed"])
    flow.redo()
    run_step(flow, t)
    assert (flow.step.pose, flow.state) == ("thumb_out", flow.READING)


def test_keep_anyway_saves_with_the_old_calibration_for_those_fingers(session):
    session.poses["thumb_in"] = list(POSES["thumb_out"])
    flow = CalibrationFlow(session)
    flow.start()
    t = 0.0
    for _ in range(4):
        t = run_step(flow, t)
    assert flow.state == flow.CHECK and "thumb rotate" in flow.message
    flow.accept()
    run_step(flow, t)
    assert flow.state == flow.DONE and flow.rejected == ["thumb_rotate"]
    assert "Kept the previous calibration for thumb_rotate" in flow.message


def test_optional_steps_can_be_skipped_but_required_ones_cannot(session):
    flow = CalibrationFlow(session)
    flow.start()
    flow.skip()
    assert flow.step.pose == "open", "open hand is required"
    run_step(flow, run_step(flow, 0.0))
    for _ in range(3):
        flow.skip()
    assert flow.state == flow.DONE
    saved = Calibration.load(session.calibration_path)
    assert saved.pinch is None


def test_back_rerecords_the_previous_pose_and_cancel_keeps_the_old_file(session):
    flow = CalibrationFlow(session)
    flow.start()
    run_step(flow, 0.0)
    flow.back()
    assert flow.step.pose == "open" and "open" not in session.recorded_poses()
    flow.cancel()
    assert flow.state == flow.IDLE and not session.recorded_poses()
    assert not session.calibration_path.exists()
    assert "cancelled" in flow.message
