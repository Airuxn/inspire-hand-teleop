"""The GPU twin against the CPU twin. Skipped without mujoco-warp, torch and a CUDA device."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from inspire_teleop.twin.batch import TIMESTEP, BatchHandover  # noqa: E402
from inspire_teleop.twin.batch_task import BatchTask, scripted_actions  # noqa: E402
from inspire_teleop.twin.handover import (  # noqa: E402
    Handover,
    HandoverTask,
    _mul,
    _quat,
    build_model,
)

DEV = "cuda:0"
MEASURED = (0.040, -0.015, 0.166)


def cpu_twin():
    m = build_model()
    m.opt.timestep = TIMESTEP
    return Handover(m, sensor_every=2)


def rows(n, *values):
    return [torch.tensor(np.array([v] * n), device=DEV, dtype=torch.float32) for v in values]


def test_closing_on_the_can_matches_the_cpu_twin():
    cpu = cpu_twin()
    cpu.reset(MEASURED)
    cpu.command([0, 0, 0, 0, 0, 36], 300)
    cpu.step(3.0)
    gpu = BatchHandover(2)
    pos, quat, zero, one = rows(2, MEASURED, (1.0, 0, 0, 0), (0.0, 0, 0), 1.0)
    gpu.reset(torch.ones(2, dtype=torch.bool, device=DEV), pos, quat, zero, 0 * one, one, one, one)
    gpu.command(*rows(2, [0, 0, 0, 0, 0, 36.0], [300.0] * 6))
    for _ in range(300):
        gpu.step(0.01)
    assert np.abs(gpu.angles[0].cpu().numpy() - cpu.angles).max() < 15
    assert np.abs(gpu.forces[0].cpu().numpy() - cpu.forces).max() < 100
    # turning in from open, the thumb ends on the can's end face (test_handover.py)
    assert not cpu.thumb_under() and not gpu.thumb_under().any()


def test_geometry_matches_the_cpu_twin():
    q = _mul(_quat((1, 0, 0), 12), _quat((0, 0, 1), -17))
    cpu = Handover()
    cpu.reset((0.04, -0.01, 0.18), q)
    gpu = BatchHandover(1)
    pos, quat, zero, one = rows(1, (0.04, -0.01, 0.18), q, (0.0, 0, 0), 1.0)
    gpu.reset(torch.ones(1, dtype=torch.bool, device=DEV), pos, quat, zero, 0 * one, one, one, one)
    assert np.allclose(gpu.can_axis[0].cpu().numpy(), cpu.can_axis, atol=1e-4)
    assert np.allclose(gpu.pad_distances()[0].cpu().numpy(), cpu.pad_distances(), atol=1e-5)


def test_observation_matches_the_cpu_task():
    seeds = [1_000_001, 1_000_002]
    task = BatchTask(2)
    obs, priv = task.reset(seeds)
    cpu = HandoverTask()
    expected, _ = cpu.reset(seed=seeds[1])
    assert obs.shape == (2, HandoverTask.OBS_SIZE) and priv.shape == (2, BatchTask.PRIVILEGED_SIZE)
    assert np.allclose(obs[1].cpu().numpy(), expected, atol=1e-4)


def test_holder_support_keeps_an_open_hand_from_dropping_the_can():
    seeds = list(range(1_000_000, 1_000_016))
    task = BatchTask(16)
    for support, dropped in ((0.0, True), (1.0, False)):
        task.reset(seeds, support=support)
        for _ in range(task.steps):
            task.step(torch.ones((16, 6), device=DEV))
        assert bool(task.dropped.all()) is dropped if dropped else not task.dropped.any()


def test_scripted_grip_holds_most_handovers():
    seeds = list(range(1_000_000, 1_000_064))
    task = BatchTask(64)
    task.reset(seeds)
    info = {}
    for _ in range(task.steps):
        *_, info = task.step(scripted_actions(task, 500))
    assert info["success"].float().mean() > 0.3
    assert bool(info["under"][info["success"]].all())


def test_the_hand_waits_open_and_pinches_before_the_other_fingers_close_on_the_gpu():
    seeds = list(range(1_000_000, 1_000_008))
    task = BatchTask(8)
    task.reset(seeds)
    closed = torch.full((8, 6), -1.0, device=DEV)  # asks to close from the start
    early_min, others_min = 1000.0, 1000.0
    for _ in range(task.steps // 2):
        was_pinched = task.pinched.clone()
        task.step(closed)
        angles, early = task.sim.angles, task.sim.time.float() < task.sim.arrive
        if early.any():
            early_min = min(early_min, float(angles[early][:, :5].min()))
        waiting = ~early & ~was_pinched
        if waiting.any():
            others_min = min(others_min, float(angles[waiting][:, :3].min()))
        assert bool((angles[:, 5] < 40).all())
    # the open fingers settle at about 992 (the motors' bias)
    assert early_min > 980 and others_min > 980
    assert bool(task.pinched.any())
