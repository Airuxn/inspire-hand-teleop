import csv
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import StillCamera, wait_until

from inspire_teleop import session as session_module
from inspire_teleop.demos import (
    ACTION_NAMES,
    STATE_NAMES,
    EpisodeRecorder,
    default_demo_dir,
    list_episodes,
    load_demo_dir,
    new_episode_folder,
    save_demo_dir,
)
from inspire_teleop.session import TeleopSession


class CountingCamera:
    """Frame n is filled with gray level 10 n, so the video can be matched to frames.csv."""

    def __init__(self, frames: int = 12, fail: Exception | None = None):
        self.frames, self.fail, self.seq = frames, fail, 0

    def read(self, last_seq: int = 0, timeout: float = 1.0):
        if self.fail is not None:
            raise self.fail
        if self.seq >= self.frames:
            time.sleep(timeout)
            raise TimeoutError("no camera frame received")
        time.sleep(1 / 30)
        image = np.full((48, 64, 3), 10 * self.seq, np.uint8)
        self.seq += 1
        return image, 100.0 + self.seq / 30, self.seq

    def close(self) -> None:
        pass


_calls = itertools.count()


def sample():
    n = next(_calls)
    return np.full(6, 500.0 + n), np.full(6, 20.0), np.full(6, 400.0 + n)


def record(tmp_path, camera, success, **kw):
    rec = EpisodeRecorder(camera, sample, tmp_path / "episode_x", "pick up the can", "camera 2")
    rec.start()
    assert wait_until(lambda: rec.frames == camera.frames or bool(rec.error))
    return rec, rec.finish(success, **kw)


def test_an_episode_keeps_video_state_and_action_in_step(tmp_path):
    rec, folder = record(tmp_path, CountingCamera(), True)
    assert folder == tmp_path / "episode_x" and folder is not None
    rows = list(csv.DictReader((folder / "frames.csv").open()))
    assert len(rows) == 12
    assert list(rows[0]) == ["frame_index", "t", *STATE_NAMES, *ACTION_NAMES]
    first = int(rows[0]["angle_little"]) - 500
    for i, row in enumerate(rows):
        assert int(row["frame_index"]) == i
        assert int(row["angle_little"]) == 500 + first + i
        assert int(row["target_thumb_rotate"]) == 400 + first + i
        assert row["force_index"] == "20"
    video = cv2.VideoCapture(str(folder / "scene.avi"))
    for i in range(12):
        ok, image = video.read()
        assert ok and abs(image.mean() - 10 * i) < 3
    assert not video.read()[0]
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["task"] == "pick up the can" and meta["success"] is True
    assert (meta["frames"], meta["width"], meta["height"], meta["fps"]) == (12, 64, 48, 30)
    assert meta["seconds"] == pytest.approx(11 / 30, abs=1e-3)
    assert meta["measured_fps"] == pytest.approx(30, abs=0.1)
    assert meta["camera"] == "camera 2"
    assert meta["state_names"] == STATE_NAMES and meta["action_names"] == ACTION_NAMES


def test_failed_episodes_are_kept_with_their_label(tmp_path):
    _, folder = record(tmp_path, CountingCamera(), False, note="dropped the can")
    assert folder is not None
    (meta,) = list_episodes(tmp_path)
    assert meta["success"] is False and meta["note"] == "dropped the can"
    assert meta["folder"] == str(folder)


def test_discarding_deletes_the_episode(tmp_path):
    _, folder = record(tmp_path, CountingCamera(), None)
    assert folder is None and not (tmp_path / "episode_x").exists()


def test_an_episode_without_frames_is_not_kept(tmp_path):
    _, folder = record(tmp_path, CountingCamera(frames=0), True)
    assert folder is None and not (tmp_path / "episode_x").exists()


def test_a_video_file_that_cannot_be_written_is_reported(tmp_path, monkeypatch):
    class Closed:
        fourcc = cv2.VideoWriter.fourcc

        def __init__(self, *args):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", Closed)
    rec, folder = record(tmp_path, CountingCamera(), True)
    assert rec.error.startswith("cannot write") and folder is None


def test_a_camera_failure_is_reported(tmp_path):
    rec, folder = record(tmp_path, CountingCamera(fail=OSError("camera unplugged")), True)
    assert rec.error == "camera unplugged" and folder is None


def test_episode_folders_never_collide(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "strftime", lambda fmt, *a: "20261210_120000")
    first = new_episode_folder(tmp_path)
    first.mkdir()
    second = new_episode_folder(tmp_path)
    assert (first.name, second.name) == ("episode_20261210_120000", "episode_20261210_120000_2")


def test_list_episodes_skips_folders_without_metadata(tmp_path):
    (tmp_path / "episode_a").mkdir()
    assert list_episodes(tmp_path) == []
    assert list_episodes(tmp_path / "missing") == []


def test_the_demo_folder_defaults_to_the_xdg_data_folder(tmp_path, monkeypatch, demo_root):
    assert default_demo_dir() == demo_root
    monkeypatch.delenv("XDG_DATA_HOME")
    assert default_demo_dir() == Path.home() / ".local/share/inspire-hand-teleop/demos"


def test_the_chosen_demo_folder_is_remembered(tmp_path, demo_root):
    config = tmp_path / "config"
    assert load_demo_dir(config) == demo_root
    save_demo_dir(config, tmp_path / "data")
    assert load_demo_dir(config) == tmp_path / "data"
    settings = config / "settings.json"
    settings.write_text('{"other": 1, "demo_dir": "/x"}')
    save_demo_dir(config, tmp_path / "data2")
    assert json.loads(settings.read_text()) == {"other": 1, "demo_dir": str(tmp_path / "data2")}


@pytest.mark.parametrize("content", ["{", "[]", '{"demo_dir": 3}', "{}"])
def test_a_damaged_settings_file_falls_back_to_the_default(tmp_path, demo_root, content):
    (tmp_path / "settings.json").write_text(content)
    assert load_demo_dir(tmp_path) == demo_root
    save_demo_dir(tmp_path, tmp_path / "data")
    assert load_demo_dir(tmp_path) == tmp_path / "data"


# session ---------------------------------------------------------------


@pytest.fixture
def session(tmp_path, monkeypatch):
    image = np.full((48, 64, 3), 128, np.uint8)
    monkeypatch.setattr(session_module, "Camera", lambda index=0: StillCamera(image))
    s = TeleopSession(tmp_path / "calib.json")
    yield s
    s.close()


def test_an_episode_needs_the_scene_camera_and_teleoperation(session):
    assert session.start_episode("grasp") is None
    session.connect(None, mock=True)
    session.set_teleop(True)
    assert session.start_episode("grasp") is None, "no scene camera yet"
    session.start_scene_camera(2)
    session.set_teleop(False)
    assert session.start_episode("grasp") is None, "teleoperation paused"


def test_the_session_records_the_hand_while_teleoperating(session, demo_root):
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    assert wait_until(lambda: session.snapshot().scene_frame is not None)
    assert session.snapshot().scene_on
    session.link.submit(np.full(6, 300.0), time.monotonic())
    folder = session.start_episode("  close the hand ")
    assert folder is not None and folder.parent == demo_root
    assert session.start_episode("again") is None, "one episode at a time"
    assert session.link.read_always
    assert wait_until(lambda: session.snapshot().episode_frames >= 10)
    snap = session.snapshot()
    assert snap.recording == str(folder) and snap.episode_seconds > 0
    assert session.stop_episode(True) == folder
    assert not session.link.read_always and session.episode_ended == ""
    assert wait_until(lambda: session.snapshot().recording == "")
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["task"] == "close the hand" and meta["camera"] == "camera 2"
    rows = list(csv.DictReader((folder / "frames.csv").open()))
    assert all(float(r["target_index"]) == 300 for r in rows)
    assert float(rows[-1]["angle_index"]) < 1000, "the measured angles follow the hand"
    assert session.stop_episode(True) is None


def test_a_scene_camera_without_new_frames_keeps_the_last_one(session, monkeypatch):
    monkeypatch.setattr(session_module, "Camera", lambda index=0: CountingCamera(frames=1))
    session.start_scene_camera(3)
    assert wait_until(lambda: session.snapshot().scene_frame is not None)
    time.sleep(0.1)
    assert session.snapshot().scene_frame is not None


def test_the_session_records_in_the_chosen_folder(session, tmp_path):
    assert session.set_demo_dir(tmp_path / "chosen")
    assert TeleopSession(tmp_path / "calib.json").demo_dir == tmp_path / "chosen"
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    folder = session.start_episode("grasp")
    assert folder is not None and folder.parent == tmp_path / "chosen"
    assert not session.set_demo_dir(tmp_path / "other"), "not while recording"
    assert session.demo_dir == tmp_path / "chosen"
    session.stop_episode(None)


def test_disconnecting_ends_the_episode_as_failed(session):
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    folder = session.start_episode("grasp")
    assert folder is not None
    assert wait_until(lambda: session.snapshot().episode_frames >= 2)
    session.disconnect()
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["success"] is False and meta["note"] == "hand disconnected"
    assert session.episode_ended == f"{folder.name} saved as failed (hand disconnected)"


def test_stopping_the_scene_camera_ends_the_episode(session):
    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    folder = session.start_episode("grasp")
    assert folder is not None
    assert wait_until(lambda: session.snapshot().episode_frames >= 2)
    session.stop_scene_camera()
    assert session.episode is None
    assert wait_until(lambda: not session.snapshot().scene_on)
    assert json.loads((folder / "meta.json").read_text())["note"] == "scene camera stopped"


def test_a_lost_connection_ends_the_episode(session):
    import termios

    session.connect(None, mock=True)
    session.set_teleop(True)
    session.start_scene_camera(2)
    folder = session.start_episode("grasp")
    assert folder is not None
    assert wait_until(lambda: session.snapshot().episode_frames >= 2)

    def unplugged() -> None:
        raise termios.error(5, "Input/output error")

    session.hand.bus.ser.reset_input_buffer = unplugged
    assert wait_until(lambda: (folder / "meta.json").exists())
    assert "connection lost" in json.loads((folder / "meta.json").read_text())["note"]
