import numpy as np
import pytest

from inspire_teleop import cli
from inspire_teleop.driver import FINGERS, NUM_DOF
from inspire_teleop.latency import LatencyRecorder, analyze, crossings

FILTER, PROCESSING, MOTION = 0.040, 0.030, 0.060


def hand_motion(t: np.ndarray) -> np.ndarray:
    """Open (900) and close (100) once per second, each move taking 150 ms."""
    phase = np.mod(t, 1.0)
    closing = np.clip((phase - 0.2) / 0.15, 0, 1)
    opening = np.clip((phase - 0.7) / 0.15, 0, 1)
    return 900 - 800 * closing + 800 * opening


def synthetic_recording(seconds: float = 5.0) -> LatencyRecorder:
    rec = LatencyRecorder()
    for t in np.arange(0, seconds, 1 / 30):  # camera frames
        rec.add("raw", t, np.full(NUM_DOF, hand_motion(np.array([t]))[0]))
        rec.add("smoothed", t, np.full(NUM_DOF, hand_motion(np.array([t - FILTER]))[0]))
    for t in np.arange(0, seconds, 1 / 60):  # hand link cycles
        cmd = hand_motion(np.array([t - PROCESSING - FILTER]))[0]
        act = hand_motion(np.array([t - MOTION - PROCESSING - FILTER]))[0]
        rec.add("command", t, np.full(NUM_DOF, cmd))
        rec.add("actual", t + 0.002, np.full(NUM_DOF, act))
    return rec


def test_analyze_recovers_each_stage_delay():
    report = analyze(synthetic_recording())
    assert report.transitions == dict.fromkeys(FINGERS, 10)  # close + open, 5 times
    median = {stage: np.median(lags) for stage, lags in report.lags_ms.items()}
    assert median["filter"] == pytest.approx(FILTER * 1000, abs=2)
    assert median["total"] == pytest.approx((FILTER + PROCESSING + MOTION) * 1000, abs=4)
    # commands are piecewise constant: the crossing is seen at the next 60 Hz write
    assert PROCESSING * 1000 <= median["processing + bus"] <= PROCESSING * 1000 + 17
    assert report.frame_interval_ms == pytest.approx(1000 / 30)
    assert 0 <= report.software_ms <= 1000 / 30
    lines = report.lines()
    assert lines[0].startswith("60 transitions")
    assert "30.0 fps" in lines[-2]
    assert any(line.startswith("total") for line in lines)
    assert "camera exposure" in lines[-1]


def test_crossings_ignore_wiggles_below_hysteresis():
    t = np.arange(8.0)
    v = np.array([0, 100, 480, 520, 480, 900, 1000, 0])
    rising = 4 + 20 / 420  # between 480 (t=4) and 900 (t=5); the 520 wiggle is ignored
    assert crossings(t, v, 500, 200) == [(pytest.approx(rising), 1), (pytest.approx(6.5), -1)]
    assert crossings(t, v, 500, 200, hold=True) == [(5.0, 1), (7.0, -1)]


def test_still_hand_reports_no_transitions():
    rec = LatencyRecorder()
    for t in np.arange(0, 2, 1 / 30):
        rec.add("raw", t, np.full(NUM_DOF, 700.0))
    report = analyze(rec)
    assert report.count == 0
    assert "No full open/close movements" in report.lines()[0]


def test_recording_round_trips_through_csv_and_cli(tmp_path, capsys):
    path = tmp_path / "m" / "latency.csv"
    synthetic_recording(2.5).save(path)
    loaded = LatencyRecorder.load(path)
    assert analyze(loaded).transitions == analyze(synthetic_recording(2.5)).transitions
    cli.main(["latency", str(path)])
    assert "transitions" in capsys.readouterr().out
