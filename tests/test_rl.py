import json
import os
import subprocess
import sys
import time
from pathlib import Path

from inspire_teleop import rl
from inspire_teleop.training import process_tree, stop_tree

OUTPUT = """\
run /data/rl/grasp_20261211_2300; 4000 training and 130 evaluation handovers
train: 3143 of 4000 handovers can be held
eval: 103 of 130 handovers can be held
grasp targets in 1043 s
it 9/28 steps 1.2M 2,931/s support 0.62 train ok 0.00 drop 0.12
it 10/28 steps 1.4M 3,012/s support 0.55 train ok 0.01 drop 0.20 | eval ok 0.04 drop 0.89 rot 3
it 20/28 steps 2.8M 2,402/s support 0.00 train ok 0.02 drop 0.61 | eval ok 0.12 drop 0.50 rot 380
"""


def test_progress_reads_the_training_output_in_pieces():
    p = rl.RLProgress()
    for i in range(0, len(OUTPUT), 37):
        p.feed(OUTPUT[i : i + 37])
    q = rl.RLProgress()
    q.feed(OUTPUT)
    assert p == q
    assert q.run == Path("/data/rl/grasp_20261211_2300")
    assert q.targets == {"train": (3143, 4000), "eval": (103, 130)}
    assert (q.iteration, q.iterations, q.steps, q.rate) == (20, 28, 2.8, 2402)
    assert q.evals == [(1.4, 0.04), (2.8, 0.12)]


def test_the_training_keeps_the_computer_awake_where_it_can(monkeypatch):
    monkeypatch.setattr(rl.shutil, "which", lambda name: "/usr/bin/systemd-inhibit")
    command = rl.train_command("uv", 5_000_000)
    assert command[:2] == ["/usr/bin/systemd-inhibit", "--what=sleep:idle:handle-lid-switch"]
    assert command[-5:] == ["uv", "run", str(rl.RL_SCRIPT), "--steps", "5000000"]
    monkeypatch.setattr(rl.shutil, "which", lambda name: None)
    assert rl.train_command("uv", 5)[0] == "uv"
    assert rl.watch_command("uv", Path("p.pt"))[-2:] == ["--watch", "p.pt"]
    assert rl.RL_SCRIPT.exists()


def write_run(root: Path, name: str, tests: list[float], cpu: float | None = None) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "policy.pt").write_bytes(b"")
    rows = [{"iteration": 1, "steps": 137_000}]
    rows += [
        {
            "iteration": i + 2,
            "steps": 137_000 * (i + 2),
            "eval": {"success_rate": s, "episodes": 103},
        }
        for i, s in enumerate(tests)
    ]
    (run / "progress.json").write_text(json.dumps(rows))
    if cpu is not None:
        (run / "evaluation.json").write_text(json.dumps({"cpu": {"success_rate": cpu}}))
    return run


def test_runs_are_listed_newest_first_with_their_scores(tmp_path):
    assert rl.find_runs(tmp_path / "missing") == []
    write_run(tmp_path, "grasp_20261210_1000", [0.04, 0.19, 0.15], cpu=0.18)
    (tmp_path / "grasp_20261211_0900").mkdir()  # stopped before the first test: no policy
    newest = write_run(tmp_path, "grasp_20261211_1000", [])
    (newest / "progress.json").write_text("[")
    first, second = rl.find_runs(tmp_path)
    assert first.path == newest and first.best is None and first.steps == 0
    assert first.label == "grasp_20261211_1000 (no test yet)"
    assert (second.best, second.latest, second.cpu, second.episodes) == (0.19, 0.15, 0.18, 103)
    assert second.label == "grasp_20261210_1000 (0.5M steps, 19% held)"
    assert second.policy == second.path / "policy.pt"
    (second.path / "best.pt").write_bytes(b"")
    assert second.policy == second.path / "best.pt"
    assert rl.runs_dir() == rl.data_dir() / "rl"


def test_stopping_ends_the_whole_process_tree():
    code = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "time.sleep(30)"
    )
    parent = subprocess.Popen([sys.executable, "-c", code])
    try:
        end = time.monotonic() + 10
        while len(process_tree(parent.pid)) < 2 and time.monotonic() < end:
            time.sleep(0.05)
        (child,) = set(process_tree(parent.pid)) - {parent.pid}
        stop_tree(parent.pid)
        parent.wait(5)
        end = time.monotonic() + 5
        while Path(f"/proc/{child}").exists() and time.monotonic() < end:
            time.sleep(0.05)
        assert not Path(f"/proc/{child}").exists() or "Z" in Path(f"/proc/{child}/stat").read_text()
    finally:
        parent.kill()
    assert process_tree(0) == [] and process_tree(1) == []
    stop_tree(os.getpid() + 10**7)  # gone already: nothing happens
