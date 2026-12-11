"""Smoke test of the Qt app, headless: drives the window like a user would."""

import os
import termios
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import inspire_teleop.app as app_module  # noqa: E402
from inspire_teleop.cameras import CameraInfo  # noqa: E402
from inspire_teleop.driver import FINGERS  # noqa: E402

OPEN, CLOSED = 700, 300


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app_module._dark_palette(app)
    return app


WEBCAM = CameraInfo(0, "Webcam", "usb-webcam")


@pytest.fixture(autouse=True)
def one_camera(monkeypatch):
    """The app sees one camera, whatever this machine has."""
    monkeypatch.setattr(app_module, "list_cameras", lambda: [WEBCAM])


def add_scene_camera(win, index: int = 2) -> CameraInfo:
    camera = CameraInfo(index, f"Scene cam {index}", f"usb-scene-{index}")
    win.scene_combo.addItem(camera.label, camera)
    win.scene_combo.setCurrentIndex(win.scene_combo.count() - 1)
    return camera


@pytest.fixture
def window(qapp, still_camera, clock, tmp_path, monkeypatch):
    still_camera("victory")
    monkeypatch.setattr(app_module, "list_serial_ports", lambda: [])
    win = app_module.MainWindow(tmp_path / "calib.json", camera_index=0)
    win.show()
    yield win
    win.close()


def pump(qapp, condition, timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def log_text(win) -> str:
    return win.log_view.toPlainText()


def test_full_user_flow(qapp, window, tmp_path):
    win = window
    assert pump(qapp, lambda: win.session.snapshot().hand_detected)
    assert win.mock_check.isChecked(), "no serial ports -> simulated hand preselected"
    assert not win.teleop_btn.isEnabled()

    win.connect_btn.click()
    assert pump(qapp, lambda: win.teleop_btn.isEnabled())
    assert "Connected to hand id 1 (simulated)" in log_text(win)

    assert pump(qapp, lambda: win.test_btn.isEnabled())
    assert not win.step_btn.isVisible(), "response times stay hidden until Advanced is ticked"
    win.session.hand.bus.ser.force_offsets = [-10, -3, 5, -48, -51, 130]
    win.test_btn.click()
    assert pump(qapp, lambda: "Routine finished." in log_text(win))
    text = log_text(win)
    assert text.count("commanded  400 -> measured  400") == 6
    assert "Force sensors zeroed" in text and "Error flags: none" in text
    assert win.session.hand.get_forces() == [0] * 6

    win.advanced_check.setChecked(True)
    assert pump(qapp, lambda: win.step_btn.isVisible() and win.step_btn.isEnabled())
    assert win.step_finger_combo.currentText() == "All actuators"
    win.step_btn.click()
    assert pump(qapp, lambda: log_text(win).count("Routine finished.") == 2)
    assert "close dead/rise ms" in log_text(win)
    (measurement,) = (tmp_path / "measurements").glob("step_response_*.csv")
    assert len(measurement.read_text().splitlines()) > 18 * 10  # 6 actuators x 3 speeds

    win.flow.read_s = win.flow.countdown_s = 0.2
    assert pump(qapp, lambda: win.calib_start_btn.isEnabled())
    win.calib_start_btn.click()
    assert win.flow_banner.isVisible() and "Open hand" in win.flow_banner.text()
    assert "Countdown starts in" in win.flow_banner.text()
    assert win.flow_ready_btn.isVisible()
    assert not win.teleop_btn.isEnabled(), "no teleoperation while calibrating"
    # the same photo for open and fist: the flow flags it after the fist
    assert pump(qapp, lambda: win.flow.state == win.flow.CHECK)
    assert win.flow_keep_btn.isVisible() and "barely changed" in win.flow_msg.text()
    win.flow_keep_btn.click()
    for _ in range(3):
        assert pump(qapp, lambda: win.flow_skip_btn.isVisible())
        win.flow_skip_btn.click()
    assert pump(qapp, lambda: "Kept the previous calibration" in log_text(win))
    assert not win.flow_banner.isVisible() and win.calib_start_btn.isVisible()
    assert (tmp_path / "calib.json").exists()

    assert win.log_check.isChecked(), "every teleoperation session is logged by default"

    win.teleop_btn.click()
    (log_file,) = (tmp_path / "logs").glob("teleop_*.csv")
    assert pump(qapp, lambda: f"Logging to {log_file}" in log_text(win))
    index, ring = FINGERS.index("index"), FINGERS.index("ring")
    assert pump(
        qapp,
        lambda: (
            win.session.hand.get_angles()[index] > OPEN
            and win.session.hand.get_angles()[ring] < CLOSED
        ),
    )
    assert "Pause" in win.teleop_btn.text()

    win.latency_seconds = 0.5
    assert pump(qapp, lambda: win.latency_btn.isEnabled())
    win.latency_btn.click()
    assert pump(qapp, lambda: "Saved raw latency data" in log_text(win))
    assert "No full open/close movements" in log_text(win), "a still photo never opens/closes"
    (latency_csv,) = (tmp_path / "measurements").glob("latency_*.csv")
    kinds = {line.split(",")[0] for line in latency_csv.read_text().splitlines()[1:]}
    assert {"raw", "smoothed", "actual"} <= kinds
    assert win.session.link is not None and win.session.link.recorder is None

    win.gentle_slider.setValue(250)
    win.gentle_check.setChecked(True)
    assert win.session.grip.enabled and win.session.grip.grams == 250
    assert "Gentle grip on: fingers stop closing at 250 g." in log_text(win)
    win.gentle_check.setChecked(False)

    win.smooth_slider.setValue(100)
    assert win.session.filter.min_cutoff == pytest.approx(0.3)
    win.speed_slider.setValue(500)
    win._apply_limits()
    assert win.session.hand.bus.read_registers(1522, 6) == [500] * 6

    win.open_btn.click()
    assert not win.session.teleop_on
    assert pump(qapp, lambda: f"Saved the log to {log_file}" in log_text(win))
    assert len(log_file.read_text().splitlines()) > 1
    win.log_check.setChecked(False)
    assert "CSV logging off." in log_text(win)
    win.teleop_btn.click()
    win.teleop_btn.click()
    assert len(list((tmp_path / "logs").glob("teleop_*.csv"))) == 1

    win.connect_btn.click()
    assert pump(qapp, lambda: win.connect_btn.text() == "Connect")
    win.camera_btn.click()
    assert pump(qapp, lambda: "Camera off" in win.camera_status.text())
    win.grab()  # renders bars, plot and video view


def test_grasp_status_line(qapp, window):
    win = window
    contact = np.zeros(6, dtype=bool)
    win._update_controls(app_module.Snapshot())
    assert "No contact" in win.grasp_status.text()
    contact[FINGERS.index("index")] = True
    win._update_controls(app_module.Snapshot(contact=contact))
    assert "Contact: Index" in win.grasp_status.text()
    held = contact.copy()
    held[FINGERS.index("thumb_bend")] = True
    win._update_controls(app_module.Snapshot(contact=held, grasping=True, held=held))
    text = win.grasp_status.text()
    assert "Holding an object" in text and "Gentle grip stopped: Index, Thumb bend" in text


def test_prediction_status_line_and_bars(qapp, window):
    win = window
    win._update_controls(app_module.Snapshot())
    assert "Prediction starts with teleoperation" in win.lag_status.text()
    predicted = np.full(6, 500.0)
    win._update_controls(app_module.Snapshot(predicted=predicted, shadow_model="MuJoCo twin"))
    assert "Following the prediction (MuJoCo twin)" in win.lag_status.text()
    lagging = np.zeros(6, dtype=bool)
    lagging[[FINGERS.index("index"), FINGERS.index("middle")]] = True
    snap = app_module.Snapshot(
        predicted=predicted, lagging=lagging, actual=np.full(6, 800.0), target=np.zeros(6)
    )
    win._update_controls(snap)
    assert "Behind the prediction: Middle, Index" in win.lag_status.text()
    win.bars.update_values(snap)
    assert win.bars.grab().toImage().pixelColor(0, 0).isValid()  # paints ticks and outlines
    win._update_plot(snap)
    assert win.curve_predicted.getData()[1][-1] == 500


def test_unplugged_hand_is_shown_and_reconnects(qapp, window):
    win = window
    win.connect_btn.click()
    assert pump(qapp, lambda: "Connected to simulated hand" in win.hand_status.text())

    def unplugged() -> None:
        raise termios.error(5, "Input/output error")

    win.session.hand.bus.ser.reset_input_buffer = unplugged
    assert pump(qapp, lambda: "Connection lost" in win.hand_status.text())
    assert log_text(win).count("Lost the connection to the hand ([Errno 5] Input/output") == 1
    assert win.connect_btn.text() == "Connect"
    win.connect_btn.click()
    assert pump(qapp, lambda: "Connected to simulated hand" in win.hand_status.text())


def test_damaged_calibration_is_logged(qapp, still_camera, tmp_path, monkeypatch):
    still_camera("victory")
    monkeypatch.setattr(app_module, "list_serial_ports", lambda: [])
    calib = tmp_path / "calib.json"
    calib.write_text("{")
    win = app_module.MainWindow(calib, camera_index=0)
    try:
        assert "Could not read the calibration" in log_text(win)
        assert (tmp_path / "calib.json.broken").exists()
    finally:
        win.close()


def test_no_twin_view_without_mujoco(window):
    assert window.twin_view is None


@pytest.mark.twin
def test_twin_view_follows_the_simulated_hand(qapp, still_camera, tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    still_camera("victory")
    monkeypatch.setattr(app_module, "list_serial_ports", lambda: [])
    win = app_module.MainWindow(tmp_path / "calib.json", camera_index=0)
    win.show()
    view = win.twin_view
    assert view is not None
    if view.renderer is None:
        win.close()
        pytest.skip(f"offscreen rendering unavailable: {view.text()}")
    assert pump(qapp, lambda: not view.pixmap().isNull())
    open_image = view.pixmap().toImage()

    win.connect_btn.click()
    assert pump(qapp, lambda: "MuJoCo twin" in win.hand_status.text())
    hand = win.session.hand
    assert hand is not None
    hand.set_angles([0] * 6)
    assert pump(qapp, lambda: view.pixmap().toImage() != open_image)

    camera = view.renderer.camera
    azimuth, distance = camera.azimuth, camera.distance
    center = view.rect().center()
    left, none = app_module.Qt.MouseButton.LeftButton, app_module.Qt.KeyboardModifier.NoModifier
    QTest.mousePress(view, left, none, center)
    QTest.mouseMove(view, center + QPoint(40, 0))
    QTest.mouseRelease(view, left, none, center)
    assert camera.azimuth != azimuth
    view.wheelEvent(WheelUp())
    assert camera.distance < distance
    win.close()
    assert view.renderer is None


class WheelUp:
    def angleDelta(self):
        return QPoint(0, 120)


def test_twin_view_reports_rendering_errors(qapp, monkeypatch):
    pytest.importorskip("mujoco")
    from inspire_teleop.twin import view as view_module

    def broken(*args):
        raise RuntimeError("no EGL display")

    monkeypatch.setattr(view_module, "TwinRenderer", broken)
    view = app_module.TwinView()
    assert view.renderer is None and "3D view unavailable" in view.text()
    view.show_angles(np.full(6, np.nan))
    view.mouseMoveEvent(None)
    view.wheelEvent(WheelUp())
    view.close_renderer()


def test_connect_failure_is_reported(qapp, window, monkeypatch):
    win = window
    win.mock_check.setChecked(False)

    def unpowered(*args, **kwargs):
        raise app_module.ModbusError("timeout: expected 2 bytes, got 0")

    monkeypatch.setattr(win.session, "connect", unpowered)
    win.connect_btn.click()
    assert "power supply" in log_text(win)


def test_recording_a_demonstration(qapp, window, demo_root):
    win = window
    win.connect_btn.click()
    assert pump(qapp, lambda: win.teleop_btn.isEnabled())
    assert "0 episodes saved" in win.episodes_label.text()

    assert win.scene_combo.currentData() == WEBCAM, "no other camera"
    win.scene_btn.click()
    assert "Webcam (video0) already tracks your hand" in log_text(win)
    add_scene_camera(win)
    win.scene_btn.click()
    assert "Scene camera Scene cam 2 (video2) started." in log_text(win)
    assert pump(qapp, lambda: win.scene_view.pixmap() is not None and not win.scene_view.text())
    assert "Start teleoperation to record" in win.record_status.text()
    win.teleop_btn.click()
    assert pump(qapp, lambda: "Describe the task first" in win.record_status.text())
    assert not win.record_btn.isEnabled()
    win.task_edit.setText("pick up the can")
    assert pump(qapp, lambda: win.record_btn.isEnabled())

    for button, outcome in ((win.success_btn, "success"), (win.failed_btn, "failed")):
        assert pump(qapp, lambda: win.record_btn.isEnabled())
        win.record_btn.click()
        assert pump(qapp, lambda: "frames" in win.record_status.text())
        assert not win.task_edit.isEnabled() and not win.record_btn.isEnabled()
        assert pump(qapp, lambda: win.session.snapshot().episode_frames >= 3)
        button.click()
        assert f"as {outcome} in {demo_root}" in log_text(win)
    assert "2 episodes saved (1 success, 1 failed)" in win.episodes_label.text()

    assert pump(qapp, lambda: win.record_btn.isEnabled())
    win.record_btn.click()
    assert pump(qapp, lambda: win.discard_btn.isEnabled())
    win.discard_btn.click()
    assert "Discarded episode_" in log_text(win)
    assert len(list(demo_root.iterdir())) == 2

    assert pump(qapp, lambda: win.record_btn.isEnabled())
    win.record_btn.click()
    assert pump(qapp, lambda: win.session.snapshot().episode_frames >= 1)
    win.scene_btn.click()
    assert "Scene camera stopped." in log_text(win)
    assert pump(qapp, lambda: "saved as failed (scene camera stopped)" in log_text(win))
    assert "3 episodes saved (1 success, 2 failed)" in win.episodes_label.text()
    assert pump(qapp, lambda: win.scene_view.text() == "Scene camera off")


def test_the_scene_camera_defaults_to_the_other_camera(qapp, still_camera, tmp_path, monkeypatch):
    still_camera("victory")
    monkeypatch.setattr(app_module, "list_serial_ports", lambda: [])
    other = CameraInfo(4, "HD Camera", "usb-hd")
    monkeypatch.setattr(app_module, "list_cameras", lambda: [WEBCAM, other])
    win = app_module.MainWindow(tmp_path / "calib.json", camera_index=0)
    try:
        assert win.scene_combo.currentData() == other
    finally:
        win.close()


def test_the_cameras_are_remembered_by_name_not_number(qapp, still_camera, tmp_path, monkeypatch):
    """After a reboot Linux can swap the numbers; the app follows the names."""
    still_camera("victory")
    monkeypatch.setattr(app_module, "list_serial_ports", lambda: [])
    webcam, hd = CameraInfo(0, "Integrated Camera", "usb-int"), CameraInfo(2, "HD Camera", "usb-hd")
    monkeypatch.setattr(app_module, "list_cameras", lambda: [webcam, hd])
    win = app_module.MainWindow(tmp_path / "calib.json")
    assert win.camera_combo.currentData() == webcam, "nothing remembered: the first camera"
    win.camera_btn.click()
    win.camera_combo.setCurrentIndex(1)
    win.camera_btn.click()
    assert "Camera HD Camera (video2) started." in log_text(win)
    win.scene_combo.setCurrentIndex(0)
    win.scene_btn.click()
    assert "Scene camera Integrated Camera (video0) started." in log_text(win)
    assert win.session.scene_camera_name == "Integrated Camera (video0)"
    win.close()

    swapped = [CameraInfo(0, "Integrated Camera", "usb-hd"), CameraInfo(2, "HD", "usb-int")]
    monkeypatch.setattr(app_module, "list_cameras", lambda: swapped)
    win = app_module.MainWindow(tmp_path / "calib.json")
    try:
        assert win.camera_combo.currentData().key == "usb-hd"
        assert win.scene_combo.currentData().key == "usb-int"
        assert "Camera Integrated Camera (video0) started." in log_text(win)
    finally:
        win.close()


def test_recording_errors_are_logged(qapp, window):
    win = window
    win.connect_btn.click()
    assert pump(qapp, lambda: win.teleop_btn.isEnabled())
    win.teleop_btn.click()
    add_scene_camera(win)
    win.scene_btn.click()
    win.task_edit.setText("grasp")
    assert pump(qapp, lambda: win.record_btn.isEnabled())
    win.record_btn.click()
    assert win.session.episode is not None
    win.session.episode.error = "disk full"
    assert pump(qapp, lambda: "Recording error: disk full" in log_text(win))


def test_choosing_the_demonstration_folder(qapp, window, tmp_path, monkeypatch):
    win = window
    chosen = tmp_path / "my data"
    chosen.mkdir()
    dialog = app_module.QFileDialog
    monkeypatch.setattr(dialog, "getExistingDirectory", lambda *a: "")
    win.folder_btn.click()
    assert "Demonstrations are saved" not in log_text(win)
    monkeypatch.setattr(dialog, "getExistingDirectory", lambda *a: str(chosen))
    win.folder_btn.click()
    assert f"Demonstrations are saved in {chosen}" in log_text(win)
    assert f"0 episodes saved (0 success, 0 failed) in {chosen}" in win.episodes_label.text()
    assert win.session.demo_dir == chosen

    win.connect_btn.click()
    assert pump(qapp, lambda: win.teleop_btn.isEnabled())
    win.teleop_btn.click()
    add_scene_camera(win)
    win.scene_btn.click()
    win.task_edit.setText("grasp")
    assert pump(qapp, lambda: win.record_btn.isEnabled())
    win.record_btn.click()
    assert pump(qapp, lambda: not win.folder_btn.isEnabled())
    win._choose_demo_dir()
    assert "Stop the episode before changing the folder." in log_text(win)


def test_scene_camera_errors_are_logged(qapp, window, monkeypatch):
    def broken(index=0):
        raise RuntimeError("cannot open camera 2")

    monkeypatch.setattr(
        app_module.TeleopSession, "start_scene_camera", lambda self, i, name: broken()
    )
    add_scene_camera(window)
    window.scene_btn.click()
    assert "Scene camera error: cannot open camera 2" in log_text(window)


def fake_job_commands(monkeypatch, export_code: str, train_code: str) -> None:
    """The training block runs these Python snippets instead of LeRobot through uv."""
    import sys

    from inspire_teleop import training

    monkeypatch.setattr(app_module, "find_uv", lambda: "uv")
    monkeypatch.setattr(
        training.TrainingJob, "export_command", lambda self, uv: [sys.executable, "-c", export_code]
    )
    monkeypatch.setattr(
        training.TrainingJob, "train_command", lambda self, uv: [sys.executable, "-c", train_code]
    )


def saved_episodes(win, demo_root, n: int, task: str = "hold can") -> None:
    import json

    for i in range(n):
        folder = demo_root / f"episode_{i:03d}"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"task": task, "success": True}))
    win._count_episodes()


EXPORT_OK = (
    "import time\n"
    "for i in range(2): print(f'episode_{i}: 5 frames, success, task x', flush=True)\n"
    "time.sleep(0.3)"
)
TRAIN_OK = (
    "import sys, time\n"
    "for s in (100, 200, 300):\n"
    "    sys.stderr.write(f'\\rTraining: x%|#| {s}/300 [00:01<00:01] INFO step:{s} smpl:8 "
    "loss:{9 / s:.3f} grdn:1\\n'); sys.stderr.flush(); time.sleep(0.2)"
)


def test_training_exports_then_trains(qapp, window, demo_root, monkeypatch):
    win = window
    assert "Record successful episodes first" in win.train_status.text() or pump(
        qapp, lambda: "Record successful episodes first" in win.train_status.text()
    )
    assert not win.train_btn.isEnabled()
    saved_episodes(win, demo_root, 2)
    assert win.train_task.currentText() == "hold can (2 episodes)"
    fake_job_commands(monkeypatch, EXPORT_OK, TRAIN_OK)
    win.train_steps.setValue(300)
    assert pump(qapp, lambda: win.train_btn.isEnabled())
    win.train_btn.click()
    assert "Exporting the episodes of 'hold can'" in log_text(win)
    assert not win.train_task.isEnabled() and win.train_stop_btn.isEnabled()
    assert pump(qapp, lambda: "Exporting episode 2/2" in win.train_status.text())
    assert pump(qapp, lambda: "Exported 2 episodes; training starts." in log_text(win))
    assert pump(qapp, lambda: "Training step" in win.train_status.text())
    assert pump(qapp, lambda: "Training finished. The policy is in" in log_text(win))
    assert win.train_job is not None
    assert str(win.train_job.model) in log_text(win)
    assert win.train_progress_data.losses == [(100, 0.09), (200, 0.045), (300, 0.03)]
    assert pump(qapp, lambda: "Ready to train" in win.train_status.text())
    assert win.loss_plot.isVisible() and win.train_task.isEnabled()


def test_a_failed_training_step_shows_its_output(qapp, window, demo_root, monkeypatch):
    win = window
    saved_episodes(win, demo_root, 1)
    fake_job_commands(monkeypatch, "import sys; print('no GPU found'); sys.exit(2)", "")
    win.train_btn.click()
    assert pump(qapp, lambda: "The export step failed (exit code 2)" in log_text(win))
    assert "  no GPU found" in log_text(win)
    assert pump(qapp, lambda: win.train_btn.isEnabled())


def test_training_can_be_stopped(qapp, window, demo_root, monkeypatch):
    win = window
    saved_episodes(win, demo_root, 1)
    fake_job_commands(monkeypatch, EXPORT_OK, "import time; time.sleep(30)")
    win.train_btn.click()
    assert pump(qapp, lambda: win.train_phase == "train")
    assert pump(qapp, lambda: "Preparing the training" in win.train_status.text())
    win.train_stop_btn.click()
    assert pump(qapp, lambda: "Training stopped." in log_text(win))
    assert pump(qapp, lambda: win.train_btn.isEnabled())
    win.train_btn.click()
    assert pump(qapp, lambda: win.train_phase == "train")
    win.close()
    assert win.train_proc is None


def test_a_training_step_that_cannot_start_is_reported(qapp, window, demo_root, monkeypatch):
    from inspire_teleop import training

    win = window
    win._start_training()  # no task yet
    win._training_output()  # no process
    assert win.train_proc is None
    saved_episodes(win, demo_root, 1)
    monkeypatch.setattr(app_module, "find_uv", lambda: "uv")
    missing = ["/nonexistent/uv", "run"]
    monkeypatch.setattr(training.TrainingJob, "export_command", lambda self, uv: missing)
    win.train_btn.click()
    assert pump(qapp, lambda: "Could not start the export step" in log_text(win))
    assert win.train_proc is None and win.train_phase == ""
    assert pump(qapp, lambda: win.train_btn.isEnabled())


def test_training_without_uv_says_how_to_get_it(qapp, window, demo_root, monkeypatch):
    saved_episodes(window, demo_root, 1)
    monkeypatch.setattr(app_module, "find_uv", lambda: None)
    window.train_btn.click()
    assert "Training needs uv" in log_text(window)
    assert window.train_proc is None


FAKE_POLICY = """
import struct, sys
print("Loaded act", file=sys.stderr, flush=True)
sys.stdout.buffer.write(b"R"); sys.stdout.buffer.flush()
while kind := sys.stdin.buffer.read(1):
    if kind == b"N":
        continue
    h, w, *state = struct.unpack("<HH12f", sys.stdin.buffer.read(52))
    sys.stdin.buffer.read(h * w * 3)
    sys.stdout.buffer.write(struct.pack("<6ff", 400, 400, 400, 400, 400, 400, 3.0))
    sys.stdout.buffer.flush()
"""


def trained_policy(win, demo_root, monkeypatch, code: str = FAKE_POLICY) -> None:
    import json
    import sys

    from inspire_teleop import session as session_module

    path = demo_root.parent / "policies" / "can_1" / "checkpoints" / "last" / "pretrained_model"
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path.parent / "training_state").mkdir()
    (path.parent / "training_state" / "training_step.json").write_text(json.dumps({"step": 500}))
    monkeypatch.setattr(app_module, "find_uv", lambda: "uv")
    monkeypatch.setattr(
        session_module, "policy_command", lambda uv, model, steps: [sys.executable, "-c", code]
    )
    win._find_models()


def start_scene_camera(win) -> None:
    add_scene_camera(win)
    win.scene_btn.click()


def test_running_a_policy_and_marking_tries(qapp, window, demo_root, monkeypatch):
    win = window
    assert "No trained policy yet" in win.trials_label.text()
    assert pump(qapp, lambda: "Train a policy first" in win.policy_status.text())
    assert not win.policy_btn.isEnabled()
    trained_policy(win, demo_root, monkeypatch)
    assert win.policy_combo.currentText() == "can_1 (500 steps)"
    newer = demo_root.parent / "policies" / "can_2" / "checkpoints" / "last" / "pretrained_model"
    newer.mkdir(parents=True)
    (newer / "config.json").write_text("{}")
    win._find_models()
    assert win.policy_combo.currentText() == "can_1 (500 steps)", "the choice is kept"
    assert win.policy_combo.itemText(0) == "can_2"
    assert "0 tries: 0 success, 0 failed ·" in win.trials_label.text()
    assert pump(qapp, lambda: "Connect the hand first" in win.policy_status.text())
    win.connect_btn.click()
    assert pump(qapp, lambda: "Start the scene camera" in win.policy_status.text())
    start_scene_camera(win)
    assert pump(qapp, lambda: win.policy_btn.isEnabled())
    assert not win.trial_ok_btn.isEnabled()

    win.policy_btn.click()
    assert "Loading can_1 (500 steps)" in log_text(win)
    assert pump(qapp, lambda: "The policy drives the hand" in win.policy_status.text())
    assert "Stop policy" in win.policy_btn.text() and not win.policy_combo.isEnabled()
    assert pump(qapp, lambda: not win.teleop_btn.isEnabled())
    assert win.teleop_btn.text() == "The policy drives the hand (step 8)"
    assert pump(qapp, lambda: win.session.link.sent[3] == 400)
    win.trial_ok_btn.click()
    assert "Try saved as success in" in log_text(win)
    win.trial_fail_btn.click()
    assert "2 tries: 1 success, 1 failed (50%)" in win.trials_label.text()

    win.policy_btn.click()
    assert "Policy stopped; the hand opened." in log_text(win)
    assert pump(qapp, lambda: "Ready to run" in win.policy_status.text())
    assert pump(qapp, lambda: win.teleop_btn.isEnabled())


def test_a_crashing_policy_shows_its_output(qapp, window, demo_root, monkeypatch):
    win = window
    code = "import sys; print('CUDA out of memory', file=sys.stderr); sys.exit(1)"
    trained_policy(win, demo_root, monkeypatch, code)
    win.connect_btn.click()
    start_scene_camera(win)
    assert pump(qapp, lambda: win.policy_btn.isEnabled())
    win.policy_btn.click()
    assert pump(qapp, lambda: "Policy stopped: the policy stopped (exit code 1)" in log_text(win))
    assert "  CUDA out of memory" in log_text(win)
    assert pump(qapp, lambda: "Ready to run" in win.policy_status.text())


def test_imitation_and_reinforcement_learning_are_labelled(window):
    titles = [box.title() for box in window.findChildren(QtWidgets.QGroupBox)]
    for title in ("6  Record", "7  Train from demonstrations", "8  Run a policy"):
        assert any(t.startswith(title) and t.endswith("imitation learning") for t in titles)
    assert "9  Train in simulation · reinforcement learning" in titles
    texts = [label.text() for label in window.findChildren(QtWidgets.QLabel)]
    assert any("Imitation learning (steps 6–8)" in t and "copy you" in t for t in texts)
    assert any("Reinforcement learning (step 9)" in t and "trial and error" in t for t in texts)


def fake_rl(monkeypatch, code: str, watch: str = "") -> None:
    import sys

    monkeypatch.setattr(app_module, "find_uv", lambda: "uv")
    monkeypatch.setattr(app_module, "train_command", lambda uv, steps: [sys.executable, "-c", code])
    monkeypatch.setattr(app_module, "watch_command", lambda uv, p: [sys.executable, "-c", watch])


RL_OK = """
import json, os, pathlib, time
run = pathlib.Path(os.environ["XDG_DATA_HOME"]) / "inspire-hand-teleop/rl/grasp_20261211_2300"
run.mkdir(parents=True)
print(f"run {run}; 40 training and 13 evaluation handovers", flush=True)
time.sleep(0.3)
print("train: 31 of 40 handovers can be held", flush=True)
time.sleep(0.3)
rows = []
for i, ok in ((1, None), (2, 0.08), (3, 0.23)):
    line = f"it {i}/3 steps {i * 0.1:.1f}M 2,500/s support 0.00 train ok 0.01 drop 0.50"
    row = {"iteration": i, "steps": i * 100000}
    if ok is not None:
        line += f" | eval ok {ok:.2f} drop 0.40 rot 400"
        row["eval"] = {"success_rate": ok, "episodes": 13}
        (run / "policy.pt").write_bytes(b"")
    rows.append(row)
    (run / "progress.json").write_text(json.dumps(rows))
    print(line, flush=True)
    time.sleep(0.2)
(run / "evaluation.json").write_text(json.dumps({"cpu": {"success_rate": 0.2}}))
"""


def test_training_in_simulation(qapp, window, monkeypatch):
    win = window
    assert pump(qapp, lambda: "Ready to train in simulation" in win.rl_status.text())
    assert "No result yet" in win.rl_result.text() and not win.rl_watch_btn.isEnabled()
    fake_rl(monkeypatch, RL_OK, "print('handover 4000: held'); print('handover 4001: dropped')")
    win.rl_steps.setValue(3)
    win.rl_btn.click()
    assert "Reinforcement learning in the twin: 3,000,000 steps." in log_text(win)
    assert not win.rl_btn.isEnabled() and win.rl_stop_btn.isEnabled()
    assert "Finding which handovers" in win.rl_status.text()
    assert pump(qapp, lambda: "31 of 40 handovers can be held" in win.rl_status.text())
    assert pump(qapp, lambda: "Round 3/3 · 0.3M steps" in win.rl_status.text())
    assert "last test 23% held" in win.rl_status.text()
    assert pump(qapp, lambda: "Training in simulation finished." in log_text(win))
    assert "Simulation test at 0.2M steps: 8% held." in log_text(win)
    assert win.rl_curve.getData()[1].tolist() == [8, 23]
    assert win.rl_run_combo.currentText() == "grasp_20261211_2300 (0.3M steps, 23% held)"
    assert "Best test: 23% of 13 new handovers held (latest 23%)" in win.rl_result.text()
    assert "on the CPU twin 20%" in win.rl_result.text()
    win._find_rl_runs()
    assert win.rl_run_combo.currentText().startswith("grasp_20261211_2300"), "the choice is kept"

    assert pump(qapp, lambda: win.rl_watch_btn.isEnabled())
    win.rl_watch_btn.click()
    assert "in the MuJoCo viewer" in log_text(win)
    assert pump(qapp, lambda: "handover 4001: dropped" in log_text(win))
    assert pump(qapp, lambda: win.rl_watch_proc is None)
    win._watch_rl()
    assert pump(qapp, lambda: win.rl_watch_proc is None)
    assert "The viewer stopped" not in log_text(win)


def test_training_in_simulation_can_be_stopped(qapp, window, monkeypatch):
    win = window
    fake_rl(monkeypatch, "import time; print('working', flush=True); time.sleep(30)")
    win.rl_btn.click()
    win._start_rl()  # already running: ignored
    assert pump(qapp, lambda: win.rl_tail)
    win.rl_stop_btn.click()
    assert pump(qapp, lambda: "Training in simulation stopped" in log_text(win))
    assert pump(qapp, lambda: win.rl_btn.isEnabled())
    win.rl_btn.click()
    assert pump(qapp, lambda: win.rl_tail)
    win.close()
    assert win.rl_proc is None


def test_a_failed_training_in_simulation_shows_its_output(qapp, window, monkeypatch):
    win = window
    fake_rl(
        monkeypatch, "import sys; print('no CUDA device'); sys.exit(1)", "import sys; sys.exit(3)"
    )
    win.rl_btn.click()
    assert pump(qapp, lambda: "Training in simulation failed (exit code 1)" in log_text(win))
    assert "  no CUDA device" in log_text(win)

    run = app_module.RLRun(app_module.Path("grasp_x"), latest=0.1, best=0.1)
    win.rl_run_combo.addItem(run.label, run)
    win.rl_run_combo.setCurrentIndex(win.rl_run_combo.count() - 1)
    assert "Best test: 10%" in win.rl_result.text()
    assert pump(qapp, lambda: win.rl_watch_btn.isEnabled())
    win.rl_watch_btn.click()
    assert pump(qapp, lambda: "The viewer stopped (exit code 3)" in log_text(win))
    untested = app_module.RLRun(app_module.Path("grasp_y"))
    win.rl_run_combo.addItem(untested.label, untested)
    win.rl_run_combo.setCurrentIndex(win.rl_run_combo.count() - 1)
    assert "Not tested yet" in win.rl_result.text()


def test_training_in_simulation_without_uv_or_start(qapp, window, monkeypatch):
    win = window
    win._rl_output()
    win._watch_output()
    win._watch_rl()  # no run
    monkeypatch.setattr(app_module, "find_uv", lambda: None)
    win.rl_btn.click()
    assert "Training in simulation needs uv" in log_text(win)
    run = app_module.RLRun(app_module.Path("grasp_x"))
    win.rl_run_combo.addItem(run.label, run)
    win._watch_rl()
    assert "Watching needs uv" in log_text(win)
    monkeypatch.setattr(app_module, "find_uv", lambda: "uv")
    monkeypatch.setattr(app_module, "train_command", lambda uv, steps: ["/nonexistent/uv"])
    win.rl_btn.click()
    assert pump(qapp, lambda: "Could not start the training in simulation" in log_text(win))
    assert pump(qapp, lambda: win.rl_btn.isEnabled())


def test_a_policy_that_cannot_run_says_why(qapp, window, demo_root, monkeypatch):
    win = window
    win._toggle_policy()  # no policy yet
    trained_policy(win, demo_root, monkeypatch)
    win._toggle_policy()
    assert "Cannot run the policy: connect the hand first." in log_text(win)
    monkeypatch.setattr(app_module, "find_uv", lambda: None)
    win._toggle_policy()
    assert "Running a policy needs uv" in log_text(win)
    win._end_trial(True)
    assert "Try saved" not in log_text(win)
