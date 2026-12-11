"""Export demonstrations and train a LeRobot policy, in LeRobot's own environment.

LeRobot needs numpy < 2.3, which has no Python 3.14 build, so the export and training run as
`uv run` scripts (`learning/`) that declare their own Python 3.13 environment. This module
builds their command lines and reads their progress; the app and the CLI run them.
"""

from __future__ import annotations

import collections
import os
import re
import shutil
import signal
from dataclasses import dataclass, field
from pathlib import Path

from .demos import list_episodes

LEARNING = Path(__file__).parent / "learning"
EXPORT_SCRIPT = LEARNING / "export_lerobot.py"
TRAIN_SCRIPT = LEARNING / "train_lerobot.py"
DEFAULT_STEPS = 100_000  # LeRobot's default for ACT
DEFAULT_BATCH = 8

_EXPORTED = re.compile(r"^episode_\S+: \d+ frames")
_TRAIN_BAR = re.compile(r"Training:.*?\|\s*(\d+)/(\d+)")
_LOSS = re.compile(r"\bstep:\S+ .*\bloss:([\d.]+)")


def data_dir() -> Path:
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data) / "inspire-hand-teleop"


def process_tree(pid: int) -> list[int]:
    """`pid` and every process below it, from /proc (empty where there is none)."""
    if pid <= 1:
        return []
    children: dict[int, list[int]] = collections.defaultdict(list)
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError, IndexError:
            continue
        children[int(fields[1])].append(int(stat.parent.name))
    tree, todo = [], [pid]
    while todo:
        tree.append(todo.pop())
        todo.extend(children.get(tree[-1], []))
    return tree


def stop_tree(pid: int) -> None:
    """Ask a job and everything it started to stop. `uv run` passes SIGTERM on to the script
    but cannot pass SIGKILL, so killing only the outer process leaves the training running."""
    for p in process_tree(pid):
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass


def find_uv() -> str | None:
    """`uv` on PATH, else where its installer puts it (desktop launchers have a short PATH)."""
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv"):
        if candidate.is_file():
            return str(candidate)
    return None


def slug(task: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", task.lower()).strip("_") or "task"


def task_counts(demo_dir: Path) -> dict[str, int]:
    """Successful episodes per task, most episodes first."""
    counts = collections.Counter(e["task"] for e in list_episodes(demo_dir) if e["success"])
    return dict(counts.most_common())


@dataclass
class TrainingJob:
    """One export + training run for the episodes of one task."""

    task: str
    demo_dir: Path
    steps: int = DEFAULT_STEPS
    batch_size: int = DEFAULT_BATCH
    stamp: str = ""

    @property
    def repo_id(self) -> str:
        return f"local/{slug(self.task)}"

    @property
    def dataset(self) -> Path:
        return data_dir() / "datasets" / slug(self.task)

    @property
    def output(self) -> Path:
        return data_dir() / "policies" / f"{slug(self.task)}_{self.stamp}"

    @property
    def model(self) -> Path:
        return self.output / "checkpoints" / "last" / "pretrained_model"

    def export_command(self, uv: str) -> list[str]:
        return [
            uv, "run", str(EXPORT_SCRIPT),
            "--demos", str(self.demo_dir),
            "--task", self.task,
            "--repo-id", self.repo_id,
            "--root", str(self.dataset),
        ]  # fmt: skip

    def train_command(self, uv: str) -> list[str]:
        return [
            uv, "run", str(TRAIN_SCRIPT),
            f"--dataset.repo_id={self.repo_id}",
            f"--dataset.root={self.dataset}",
            "--policy.type=act",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            f"--output_dir={self.output}",
            f"--steps={self.steps}",
            f"--batch_size={self.batch_size}",
        ]  # fmt: skip

    def clear_dataset(self) -> None:
        """LeRobot refuses to write into an existing folder; the export is rebuilt each run."""
        shutil.rmtree(self.dataset, ignore_errors=True)


@dataclass
class Progress:
    exported: int = 0
    step: int = 0
    total_steps: int = 0
    losses: list[tuple[int, float]] = field(default_factory=list)

    def feed(self, text: str) -> None:
        """Update from process output; tqdm redraws its bar with carriage returns."""
        for line in re.split(r"[\r\n]+", text):
            if _EXPORTED.match(line):
                self.exported += 1
            for bar in _TRAIN_BAR.finditer(line):
                self.step, self.total_steps = int(bar.group(1)), int(bar.group(2))
            loss = _LOSS.search(line)
            if loss:
                self.losses.append((self.step, float(loss.group(1))))
