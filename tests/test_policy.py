import csv
import importlib.util
import json
import sys
import time

import numpy as np
import pytest
from conftest import StillCamera, wait_until

from inspire_teleop import policy as policy_module
from inspire_teleop import session as session_module
from inspire_teleop.policy import (
    POLICY_SCRIPT,
    Model,
    PolicyRunner,
    find_models,
    policy_command,
    record_trial,
    trial_counts,
)
from inspire_teleop.session import TeleopSession

# Answers every frame with the same action, like run_policy.py does with a real model.
FAKE_POLICY = """
import struct, sys
replies, requests = sys.stdout.buffer, sys.stdin.buffer
print("loading", file=sys.stderr, flush=True)
replies.write(b"R"); replies.flush()
while True:
    kind = requests.read(1)
    if not kind:
        break
    if kind == b"N":
        print("reset", file=sys.stderr, flush=True)
        continue
    h, w, *state = struct.unpack("<HH12f", requests.read(52))
    requests.read(h * w * 3)
    replies.write(struct.pack("<6ff", -50, 1200, 300, 300, 300, 300, 2.5)); replies.flush()
"""
CRASHING_POLICY = "import sys; print('CUDA out of memory', file=sys.stderr); sys.exit(3)"


def fake(code: str = FAKE_POLICY) -> list[str]:
    return [sys.executable, "-c", code]


def make_model(root, run: str, steps: int | None = 1000):
    path = root / run / "checkpoints" / "last" / "pretrained_model"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    if steps is not None:
        state = path.parent / "training_state"
        state.mkdir()
        (state / "training_step.json").write_text(json.dumps({"step": steps}))
    return path


IMAGE = np.full((48, 64, 3), 100, np.uint8)


def runner(code: str = FAKE_POLICY, state=lambda: np.full(12, 500.0)):
    submitted: list[np.ndarray] = []
    r = PolicyRunner(fake(code), StillCamera(IMAGE), state, submitted.append)
    return r, submitted


# models and trials -----------------------------------------------------------


def test_trained_models_are_found_newest_first(tmp_path):
    make_model(tmp_path, "can_20261210_163937", 300)
    make_model(tmp_path, "can_20261210_233248", 100_000)
    make_model(tmp_path, "cup_20261211_090000", None)
    (tmp_path / "unfinished" / "checkpoints").mkdir(parents=True)
    models = find_models(tmp_path)
    assert [m.label for m in models] == [
        "cup_20261211_090000",
        "can_20261210_233248 (100,000 steps)",
        "can_20261210_163937 (300 steps)",
    ]
    assert models[1].evaluation == tmp_path / "can_20261210_233248" / "evaluation.csv"


def test_models_are_looked_for_in_the_data_folder(demo_root):
    make_model(demo_root.parent / "policies", "can_1")
    assert [m.run for m in find_models()] == ["can_1"]


def test_trials_are_appended_and_counted_per_model(tmp_path):
    model = Model(make_model(tmp_path, "can_1"), "can_1", 1000)
    assert trial_counts(model) == (0, 0)
    record_trial(model, "success", 4.25, 812.4, action_steps=10, gentle_grip_g="300")
    record_trial(model, "failed", 3.0, 0.0, action_steps=10)
    path = record_trial(model, "success", 2.0, 500.0)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 3 and rows[0]["model"] == str(model.path)
    assert rows[0]["seconds"] == "4.2" and rows[0]["peak_force_g"] == "812"
    assert rows[0]["gentle_grip_g"] == "300" and rows[1]["gentle_grip_g"] == ""
    assert trial_counts(model) == (2, 1)
    other = Model(model.path.with_name("other"), "can_1", 0)
    assert trial_counts(other) == (0, 0), "another checkpoint of the same run"


def test_the_policy_runs_in_lerobots_environment(tmp_path):
    command = policy_command("uv", tmp_path / "model", 5)
    assert command == ["uv", "run", str(POLICY_SCRIPT), "--model", str(tmp_path / "model"),
                       "--action-steps", "5"]  # fmt: skip


def test_the_app_and_the_script_speak_the_same_protocol():
    spec = importlib.util.spec_from_file_location("run_policy", POLICY_SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for name in ("READY", "STEP", "RESET"):
        assert getattr(script, name) == getattr(policy_module, name)
    assert script.STEP_HEADER.format == policy_module.STEP_HEADER.format
    assert script.REPLY.format == policy_module.REPLY.format


# the runner ----------------------------------------------------------------


def test_the_runner_submits_the_policys_actions_within_range():
    r, submitted = runner()
    r.start()
    try:
        assert wait_until(lambda: len(submitted) >= 3)
        assert r.ready and r.steps >= 3 and r.inference_ms == 2.5
        assert submitted[0].tolist() == [0, 1000, 300, 300, 300, 300]
        r.new_trial()
        assert wait_until(lambda: "reset" in r.tail)
        assert "loading" in r.tail
    finally:
        r.stop()
    assert not r.is_alive() and r.error == ""


def test_frames_without_a_measured_state_are_skipped():
    r, submitted = runner(state=lambda: np.full(12, np.nan))
    r.start()
    try:
        assert wait_until(lambda: r.ready)
        time.sleep(0.2)
        assert submitted == []
    finally:
        r.stop()


def test_a_crashing_policy_is_reported_with_its_output():
    r, submitted = runner(CRASHING_POLICY)
    r.start()
    assert wait_until(lambda: bool(r.error))
    r.join(5)
    assert r.error == "the policy stopped (exit code 3)"
    assert wait_until(lambda: "CUDA out of memory" in r.tail)
    assert submitted == [] and not r.ready


def test_a_policy_that_cannot_start_is_reported():
    r = PolicyRunner(["/nonexistent/uv"], StillCamera(IMAGE), lambda: np.zeros(12), print)
    r.start()
    r.join(5)
    assert r.error.startswith("could not start the policy")


class PausingCamera(StillCamera):
    """No frame for the first two reads, like a camera that is still starting."""

    def __init__(self):
        super().__init__(IMAGE)
        self.misses = 2

    def read(self, last_seq: int = 0, timeout: float = 1.0):
        if self.misses:
            self.misses -= 1
            raise TimeoutError("no camera frame received")
        return super().read(last_seq, timeout)


def test_the_runner_waits_for_the_camera():
    submitted: list[np.ndarray] = []
    r = PolicyRunner(fake(), PausingCamera(), lambda: np.zeros(12), submitted.append)
    r.start()
    try:
        assert wait_until(lambda: len(submitted) >= 1)
    finally:
        r.stop()


def test_a_reply_cut_short_is_reported():
    code = "import sys; sys.stdout.buffer.write(b'R'); sys.stdin.buffer.read(1); " + (
        "sys.stdout.buffer.write(b'xx'); sys.stdout.buffer.flush()"
    )
    r, submitted = runner(code)
    r.start()
    r.join(5)
    assert r.error == "the policy stopped (exit code 0)" and submitted == []


def test_a_reply_after_stop_is_not_submitted(monkeypatch):
    r, submitted = runner()
    real_unpack = policy_module.REPLY.unpack

    def stop_while_waiting(data):
        r._stop.set()
        return real_unpack(data)

    monkeypatch.setattr(policy_module, "REPLY", type("R", (), {"size": 28}))
    policy_module.REPLY.unpack = staticmethod(stop_while_waiting)
    r.start()
    r.join(5)
    assert submitted == [] and r.error == ""


def test_the_slowest_reply_of_the_last_second_is_shown(monkeypatch):
    r, _ = runner()
    now = [100.0]
    monkeypatch.setattr(policy_module.time, "monotonic", lambda: now[0])
    r._note_time(150.0)
    now[0] = 100.5
    r._note_time(2.0)
    assert r.inference_ms == 150.0
    now[0] = 101.2
    r._note_time(3.0)
    assert r.inference_ms == 3.0


def test_unexpected_errors_are_reported(monkeypatch):
    r, _ = runner()

    def broken(*args):
        raise RuntimeError("camera exploded")

    monkeypatch.setattr(r, "_loop", broken)
    r.start()
    r.join(5)
    assert r.error == "camera exploded"


# the session -------------------------------------------------------------------


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "Camera", lambda index=0: StillCamera(IMAGE))
    monkeypatch.setattr(session_module, "policy_command", lambda uv, model, steps: fake())
    s = TeleopSession(tmp_path / "calib.json")
    yield s
    s.close()


@pytest.fixture
def model(tmp_path):
    return Model(make_model(tmp_path / "policies", "can_1"), "can_1", 1000)


def test_a_policy_needs_the_hand_and_the_scene_camera(session, model):
    assert session.start_policy(model, "uv", 10) == "connect the hand first"
    session.connect(None, mock=True)
    assert session.start_policy(model, "uv", 10) == "start the scene camera first"
    session.start_scene_camera(2)
    session.busy = "hand test"
    assert "wait for the running test" in session.start_policy(model, "uv", 10)
    session.busy = ""
    assert session.start_policy(model, "uv", 10) == ""
    assert session.start_policy(model, "uv", 10) == "a policy is already running"


def test_the_policy_drives_the_hand_and_counts_trials(session, model):
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    assert session.end_trial(True) is None, "no policy yet"
    assert session.start_policy(model, "uv", 7) == ""
    assert not session.teleop_on and session.link.enabled and session.link.read_always
    session.set_teleop(True)
    assert not session.teleop_on, "the webcam cannot take over while the policy runs"
    session.run_routine("hand test", lambda hand: None)
    assert session.busy == ""
    assert wait_until(lambda: session.snapshot().policy == "running")
    assert wait_until(lambda: session.link.sent[2] == 300)
    assert wait_until(lambda: session.snapshot().policy_steps >= 2)
    snap = session.snapshot()
    assert snap.policy_ms == 2.5 and snap.trial_seconds >= 0
    session.grip.enabled, session.grip.grams = True, 300.0
    path = session.end_trial(True)
    assert path == model.evaluation
    session.grip.enabled = False
    session.end_trial(False)
    rows = list(csv.DictReader(path.open()))
    assert [r["result"] for r in rows] == ["success", "failed"]
    assert rows[0]["action_steps"] == "7" and rows[0]["gentle_grip_g"] == "300"
    assert rows[1]["gentle_grip_g"] == ""
    assert wait_until(lambda: any("reset" in line for line in session.policy.tail))

    session.stop_policy()
    assert session.policy is None and session.policy_ended == ""
    assert not session.link.enabled and not session.link.read_always
    assert wait_until(lambda: session.snapshot().policy == "")
    assert wait_until(lambda: session.link.actual[2] > 900), "stopping opens the hand"


def test_a_crashing_policy_stops_and_opens_the_hand(session, model, monkeypatch):
    monkeypatch.setattr(session_module, "policy_command", lambda *a: fake(CRASHING_POLICY))
    session.connect(None, mock=True)
    session.start_scene_camera(2)
    session.start_policy(model, "uv", 10)
    assert wait_until(lambda: bool(session.policy_ended))
    assert session.policy_ended == "the policy stopped (exit code 3)"
    assert "CUDA out of memory" in session.policy_log
    assert not session.link.enabled


@pytest.mark.parametrize("how", ["disconnect", "scene camera", "open hand"])
def test_the_policy_stops_with_the_hand_or_the_camera(session, model, how):
    session.connect(None, mock=True)
    session.start_scene_camera(2)
    session.start_policy(model, "uv", 10)
    assert wait_until(lambda: session.snapshot().policy == "running")
    if how == "disconnect":
        session.disconnect()
        assert session.policy_ended == "hand disconnected"
    elif how == "scene camera":
        session.stop_scene_camera()
        assert session.policy_ended == "scene camera stopped"
    else:
        session.open_hand()
        assert session.policy_ended == ""
    assert session.policy is None


def test_a_hand_that_does_not_open_still_stops_the_policy(session, model, monkeypatch):
    from inspire_teleop.driver import ModbusError

    session.connect(None, mock=True)
    session.start_scene_camera(2)
    session.start_policy(model, "uv", 10)
    assert wait_until(lambda: session.snapshot().policy == "running")

    def no_reply() -> None:
        raise ModbusError("no reply")

    monkeypatch.setattr(session.hand, "open_all", no_reply)
    session.stop_policy()
    assert session.policy is None and not session.link.enabled


def test_a_lost_connection_stops_the_policy(session, model):
    import termios

    session.connect(None, mock=True)
    session.start_scene_camera(2)
    session.start_policy(model, "uv", 10)
    assert wait_until(lambda: session.snapshot().policy == "running")

    def unplugged() -> None:
        raise termios.error(5, "Input/output error")

    session.hand.bus.ser.reset_input_buffer = unplugged
    assert wait_until(lambda: session.policy_ended.startswith("connection lost"))
    assert session.policy is None
