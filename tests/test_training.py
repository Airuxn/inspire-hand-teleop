import ast
import csv
import importlib.util
import json
import time

import numpy as np
import pytest
from conftest import wait_until

from inspire_teleop import cli, training
from inspire_teleop.demos import (
    SPLIT_ORIGINALS,
    EpisodeRecorder,
    find_grasps,
    grasp_episodes,
    list_episodes,
    split_episode,
)
from inspire_teleop.training import (
    EXPORT_SCRIPT,
    LEARNING,
    TRAIN_SCRIPT,
    Progress,
    TrainingJob,
    find_uv,
    slug,
    task_counts,
)

# Output of a real `lerobot-train` run (LeRobot 0.7.0, ACT, 100 steps) and of the export.
TRAIN_OUTPUT = (
    "Training:   9%|▉         | 9/100 [00:05<00:19,  4.55step/s]"
    "\rTraining:  10%|█         | 10/100 [00:05<00:17,  5.12step/s]INFO 2026-12-10 16:36:24 "
    "ot_train.py:894 step:10 smpl:80 ep:1 epch:0.01 loss:35.857 grdn:638.912 lr:1.0e-05 "
    "step_s:0.583 smp/s:14 mem_gb:2.20 l1_loss:0.903 kld_loss:3.495\n"
    "\rTraining:  20%|██        | 20/100 [00:07<00:11,  7.04step/s]INFO 2026-12-10 16:36:25 "
    "ot_train.py:894 step:20 smpl:160 ep:1 epch:0.01 loss:9.681 grdn:253.709\n"
)
EXPORT_OUTPUT = (
    "episode_20261210_160821_g099: 178 frames, success, task 'hold red bull can'\n"
    "episode_20261210_160821_g100: 182 frames, success, task 'hold red bull can'\n"
    "Wrote 2 episodes to /tmp/x\n"
)


def load_export_module():
    spec = importlib.util.spec_from_file_location("export_lerobot", EXPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# recorded episodes ---------------------------------------------------------


class Frames:
    """Scene camera for the recorder: `n` frames whose gray level is the frame number."""

    def __init__(self, n: int):
        self.n, self.seq = n, 0

    def read(self, last_seq: int = 0, timeout: float = 1.0):
        if self.seq >= self.n:
            time.sleep(timeout)
            raise TimeoutError
        image = np.full((24, 32, 3), self.seq % 250, np.uint8)
        self.seq += 1
        return image, self.seq / 30, self.seq


def record(root, forces_per_frame, task="hold can", success=True, nan_frames=0):
    """Record an episode whose finger forces follow `forces_per_frame` (grams, per frame)."""
    calls = iter(range(10**6))

    def sample():
        i = next(calls)
        f = forces_per_frame[min(i, len(forces_per_frame) - 1)]
        target = np.full(6, np.nan) if i < nan_frames else np.full(6, 300.0 + i)
        return np.full(6, 500.0), np.array([f, f, f, f, 0.0, 0.0]), target

    folder = root / f"episode_{len(list(root.glob('episode_*'))):04d}"
    rec = EpisodeRecorder(Frames(len(forces_per_frame)), sample, folder, task)
    rec.start()
    assert wait_until(lambda: rec.frames == len(forces_per_frame))
    assert rec.finish(success) == folder
    return folder


def grasps(n: int, hold: int = 30, gap: int = 60) -> list[float]:
    return ([0.0] * gap + [600.0] * hold) * n + [0.0] * gap


# grasp splitting -------------------------------------------------------------


def test_grasps_are_found_from_two_pressing_fingers():
    f = np.zeros((300, 6))
    f[30:60, :2] = 400  # two fingers: a grasp
    f[100:130, 0] = 400  # one finger only: not a grasp
    f[150:170, :4] = 400
    f[178:200, :4] = 400  # 8-frame gap is bridged
    f[250:260, :4] = 400  # 10 frames is too short
    assert find_grasps(f) == [(30, 60), (150, 200)]


def test_episodes_are_cut_halfway_between_grasps():
    assert grasp_episodes([(30, 60), (150, 200), (260, 280)], 300) == [
        (0, 105),
        (105, 230),
        (230, 300),
    ]


def test_a_long_episode_is_split_into_one_episode_per_grasp(tmp_path):
    folder = record(tmp_path, grasps(3), nan_frames=5)
    original_rows = list(csv.reader((folder / "frames.csv").open()))
    parts = split_episode(folder)
    assert [p.name for p in parts] == [f"{folder.name}_g00{k}" for k in (1, 2, 3)]
    assert not folder.exists() and (tmp_path / SPLIT_ORIGINALS / folder.name).is_dir()
    assert [e["folder"] for e in list_episodes(tmp_path)] == [str(p) for p in parts]
    start = 0
    for p in parts:
        meta = json.loads((p / "meta.json").read_text())
        a, b = meta["source_frames"]
        assert a == start and meta["frames"] == b - a and meta["source"] == folder.name
        assert meta["task"] == "hold can" and meta["success"] is True
        assert meta["measured_fps"] == pytest.approx(30, abs=0.5)
        rows = list(csv.reader((p / "frames.csv").open()))
        assert rows[0] == original_rows[0]
        assert [r[1:] for r in rows[1:]] == [r[1:] for r in original_rows[1 + a : 1 + b]]
        assert [int(r[0]) for r in rows[1:]] == list(range(b - a))
        forces = np.array([[float(x) for x in r[8:14]] for r in rows[1:]])
        assert len(find_grasps(forces)) == 1
        import cv2

        video = cv2.VideoCapture(str(p / "scene.avi"))
        for i in range(a, b):
            ok, image = video.read()
            assert ok and abs(image.mean() - i % 250) < 3
        assert not video.read()[0]
        start = b
    assert start == len(original_rows) - 1


def test_an_episode_with_one_grasp_is_left_alone(tmp_path):
    folder = record(tmp_path, grasps(1))
    assert split_episode(folder) == []
    assert folder.exists() and not (tmp_path / SPLIT_ORIGINALS).exists()


def test_a_broken_split_leaves_the_original_untouched(tmp_path):
    folder = record(tmp_path, grasps(3))
    rows = (folder / "frames.csv").read_text().splitlines()
    (folder / "frames.csv").write_text("\n".join(rows + rows[-30:]) + "\n")  # video too short
    with pytest.raises(ValueError, match="video ends"):
        split_episode(folder)
    assert sorted(p.name for p in tmp_path.iterdir()) == [folder.name]


# training jobs -----------------------------------------------------------------


def test_task_names_become_folder_names():
    assert slug("Hold Red Bull can!") == "hold_red_bull_can"
    assert slug("???") == "task"


def test_successful_episodes_are_counted_per_task(tmp_path):
    for task, ok in [("a", True), ("b", True), ("b", True), ("b", False)]:
        record(tmp_path, [0.0] * 3, task=task, success=ok)
    assert task_counts(tmp_path) == {"b": 2, "a": 1}
    assert list(task_counts(tmp_path)) == ["b", "a"]


def test_uv_is_found_on_the_path_or_where_its_installer_puts_it(tmp_path, monkeypatch):
    monkeypatch.setattr(training.shutil, "which", lambda name: "/usr/bin/uv")
    assert find_uv() == "/usr/bin/uv"
    monkeypatch.setattr(training.shutil, "which", lambda name: None)
    monkeypatch.setattr(training.Path, "home", lambda: tmp_path)
    assert find_uv() is None
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    (tmp_path / ".cargo" / "bin" / "uv").touch()
    assert find_uv() == str(tmp_path / ".cargo" / "bin" / "uv")


def test_a_job_exports_then_trains_into_the_data_folder(tmp_path, demo_root):
    job = TrainingJob("hold can", tmp_path / "demos", steps=500, stamp="20261210_160000")
    data = demo_root.parent
    assert job.repo_id == "local/hold_can"
    assert job.dataset == data / "datasets" / "hold_can"
    assert job.model == data / "policies/hold_can_20261210_160000/checkpoints/last/pretrained_model"
    export = job.export_command("uv")
    assert export[:3] == ["uv", "run", str(EXPORT_SCRIPT)]
    assert export[3:] == [
        "--demos", str(tmp_path / "demos"), "--task", "hold can",
        "--repo-id", "local/hold_can", "--root", str(job.dataset),
    ]  # fmt: skip
    train = job.train_command("uv")
    assert train[:3] == ["uv", "run", str(TRAIN_SCRIPT)]
    assert f"--dataset.root={job.dataset}" in train and "--policy.type=act" in train
    assert "--steps=500" in train and "--batch_size=8" in train
    assert f"--output_dir={job.output}" in train and "--policy.push_to_hub=false" in train
    job.dataset.mkdir(parents=True)
    (job.dataset / "old").touch()
    job.clear_dataset()
    assert not job.dataset.exists()


def test_progress_is_read_from_the_export_and_training_output():
    p = Progress()
    p.feed(EXPORT_OUTPUT)
    assert p.exported == 2
    p.feed(TRAIN_OUTPUT)
    assert (p.step, p.total_steps) == (20, 100)
    assert p.losses == [(10, 35.857), (20, 9.681)]


# the scripts that run in LeRobot's environment -------------------------------


GRASP_SCRIPT = LEARNING / "train_grasp.py"


@pytest.mark.parametrize(
    "script", sorted(set(LEARNING.glob("*.py")) - {GRASP_SCRIPT}), ids=lambda p: p.name
)
def test_learning_scripts_are_valid_python_3_12(script):
    ast.parse(script.read_text(), feature_version=(3, 12))
    assert 'requires-python = ">=3.12,<3.14"' in script.read_text()
    assert 'dependencies = ["lerobot[training]==0.7.0"]' in script.read_text()


def test_the_grasp_training_runs_in_its_own_gpu_environment():
    text = GRASP_SCRIPT.read_text()
    ast.parse(text, feature_version=(3, 12))
    assert 'requires-python = "==3.12.*"' in text
    assert '"mujoco-warp==4.1.0"' in text and '"torch==2.15.0"' in text


def test_the_export_reads_the_chosen_folder_and_filters_by_task(tmp_path, monkeypatch):
    export = load_export_module()
    monkeypatch.setattr(export, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert export.demo_dir() == tmp_path / "xdg" / "inspire-hand-teleop" / "demos"
    (tmp_path / "settings.json").write_text(json.dumps({"demo_dir": str(tmp_path / "d")}))
    assert export.demo_dir() == tmp_path / "d"
    demos = tmp_path / "d"
    demos.mkdir()
    a = record(demos, [0.0] * 3, task="a")
    b = record(demos, [0.0] * 3, task="b")
    c = record(demos, [0.0] * 3, task="b", success=False)
    assert export.select(demos, False) == [a, b]
    assert export.select(demos, True, "b") == [b, c]


def test_the_export_drops_frames_before_the_first_command(tmp_path):
    export = load_export_module()
    folder = record(tmp_path, [0.0] * 8, nan_frames=3)
    meta, frames = export.load_episode(folder)
    assert len(frames) == 5
    image, state, action = frames[0]
    assert image.shape == (24, 32, 3) and state.dtype == np.float32 and state.shape == (12,)
    assert action[0] == 303
    features = export.features(meta)
    assert features["observation.images.scene"]["shape"] == (24, 32, 3)
    assert features["observation.state"]["names"] == meta["state_names"]


def test_the_export_rejects_gaps_and_short_videos(tmp_path):
    export = load_export_module()
    folder = record(tmp_path, [0.0] * 6)
    path = folder / "frames.csv"
    rows = path.read_text().splitlines()
    gap = rows[3].split(",")
    gap[-6:] = ["nan"] * 6
    path.write_text("\n".join([*rows[:3], ",".join(gap), *rows[4:]]) + "\n")
    with pytest.raises(ValueError, match="missing values at frame 2"):
        export.load_episode(folder)
    path.write_text("\n".join(rows + rows[-2:]) + "\n")
    with pytest.raises(ValueError, match="video ends at frame 6"):
        export.load_episode(folder)


# command line ------------------------------------------------------------------


def test_split_command(tmp_path, capsys):
    folder = record(tmp_path, grasps(2))
    with pytest.raises(SystemExit, match="not an episode folder"):
        cli.main(["split", str(tmp_path / "nothing")])
    cli.main(["split", str(folder)])
    out = capsys.readouterr().out
    assert "Split into 2 episodes; moved the original to split_originals/." in out
    single = record(tmp_path, grasps(1))
    with pytest.raises(SystemExit, match="fewer than two grasps"):
        cli.main(["split", str(single)])


@pytest.mark.parametrize("name, script", [("export", EXPORT_SCRIPT), ("train", TRAIN_SCRIPT)])
def test_export_and_train_hand_their_arguments_to_uv(monkeypatch, name, script):
    calls = []

    class Done:
        returncode = 3

    monkeypatch.setattr(training, "find_uv", lambda: "/bin/uv")
    monkeypatch.setattr("subprocess.run", lambda cmd: calls.append(cmd) or Done())
    with pytest.raises(SystemExit) as exit_info:
        cli.main([name, "--help", "--task", "x"])
    assert exit_info.value.code == 3
    assert calls == [["/bin/uv", "run", str(script), "--help", "--task", "x"]]


def test_export_without_uv_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(training, "find_uv", lambda: None)
    with pytest.raises(SystemExit, match="uv not found"):
        cli.main(["export"])
