import dataclasses

import numpy as np
import pytest

pytest.importorskip("mujoco")

from inspire_teleop.driver import FINGERS  # noqa: E402
from inspire_teleop.twin.handover import (  # noqa: E402
    READY,
    Handover,
    HandoverTask,
    TaskConfig,
    build_model,
    feasible,
    geom_fingers,
    scripted_targets,
    thumb_under,
    transmission,
)

# placement that reproduces force_close_can_20261211_142945 (docs/twin.md)
MEASURED = (0.040, -0.015, 0.166)
GRIP = [0, 0, 0, 0, 0, 36]


@pytest.fixture(scope="module")
def model():
    return build_model()


def gripped(model, targets=GRIP, seconds=2.5):
    h = Handover(model)
    h.reset(MEASURED)
    h.command(targets, 300)
    h.step(seconds)
    return h


def test_transmission_follows_the_mimic_chain(model):
    w = transmission(model)

    def weight(actuator, joint):
        return w[FINGERS.index(actuator), model.jnt_dofadr[model.joint(joint).id]]

    assert weight("index", "index_1_joint") == 1.0
    assert weight("index", "index_2_joint") == pytest.approx(1.1169)
    assert weight("thumb_bend", "thumb_4_joint") == pytest.approx(1.1425 * 0.7508, abs=1e-4)
    assert weight("index", "middle_1_joint") == 0.0
    assert np.count_nonzero(w[FINGERS.index("thumb_rotate")]) == 1


def test_fingers_stop_on_the_can_and_keep_it_after_release(model):
    h = gripped(model)
    # the measured stop angles are 382-481 for the fingers; nothing closes through the can
    assert (h.angles[:4] > 300).all() and (h.angles[:4] < 550).all()
    assert h.stalled[:5].all()
    assert (h.forces[:5] > 100).all()
    h.release()
    h.step(1.0)
    assert h.drop < 0.005


def test_open_hand_drops_the_can(model):
    h = Handover(model)
    h.reset(MEASURED)
    h.release()
    h.step(0.5)
    assert h.drop > 0.5  # free fall: 1.2 m in 0.5 s


def test_free_closing_reads_no_force(model):
    h = Handover(model)
    h.reset((0.3, 0.0, 0.15))  # can far from the hand
    h.command([0, 0, 0, 0, 0, 1000], 1000)  # thumb out: rotated in it blocks the index
    h.step(1.0)
    assert h.angles[:4] == pytest.approx([0] * 4, abs=30)
    assert np.abs(h.forces).max() == 0
    assert not h.stalled.any()


def test_a_stalled_finger_holds_its_position_and_force(model):
    h = gripped(model)
    angles, forces = h.angles, h.forces
    h.step(1.0)
    assert h.angles[:4] == pytest.approx(angles[:4], abs=5)
    assert h.forces[:4] == pytest.approx(forces[:4], rel=0.2, abs=30)


def test_opening_frees_a_stalled_finger(model):
    h = gripped(model)
    h.command([1000] * 6, 1000)
    h.step(1.0)
    assert not h.stalled.any()
    assert h.angles[:4] == pytest.approx([1000] * 4, abs=30)


def test_the_holder_brings_the_can_in_before_it_arrives(model):
    h = Handover(model)
    h.reset(MEASURED, arrive=0.5, approach_s=0.3)
    h.step(0.1)
    assert h.can_pos[0] == pytest.approx(MEASURED[0] + 0.10, abs=0.002)
    h.step(0.5)
    assert np.linalg.norm(h.can_pos - MEASURED) < 0.003


def run(task, policy, seed):
    obs, info = task.reset(seed=seed)
    assert obs.shape == (HandoverTask.OBS_SIZE,)
    total, done, step_info, terminated = 0.0, False, {}, False
    while not done:
        obs, reward, terminated, truncated, step_info = task.step(policy(task))
        total += reward
        done = terminated or truncated
    return total, step_info, terminated


def to_action(targets):
    return np.asarray(targets, float) / 500 - 1


# the narrower handovers of docs/twin.md, where the scripted grip holds 188 of 200
EASY = TaskConfig(
    x=(0.034, 0.042),
    y=(-0.035, -0.005),
    z=(0.176, 0.186),
    tilt_x=(-5.0, 10.0),
    tilt_z=(-10.0, 10.0),
    approach_x=(0.06, 0.10),
    approach_y=(-0.03, 0.03),
    approach_z=(0.05, 0.08),
)


def scripted_grip(task, rotate_in=36):
    targets = scripted_targets(task, 36.0)
    if task.sim.time >= task.sim.arrive:
        targets[5] = rotate_in
    return to_action(targets)


def test_scripted_grip_holds_with_the_thumb_in_like_the_demonstrations():
    task = HandoverTask(EASY)
    held = 0
    for seed in range(10):
        _, info, terminated = run(task, scripted_grip, seed=seed)
        held += info["success"]
        assert not terminated
    assert held >= 8  # 188 of 200 over more seeds
    assert task.sim.angles[5] < 100  # demonstrations: 36


def test_a_thumb_left_out_does_not_count_as_a_grasp():
    free = HandoverTask(dataclasses.replace(EASY, lock_rotate=False))
    _, info, _ = run(free, lambda t: scripted_grip(t, rotate_in=700), seed=1)
    assert not info["success"]
    locked = HandoverTask(EASY)
    _, info, _ = run(locked, lambda t: scripted_grip(t, rotate_in=700), seed=1)
    assert info["success"] and locked.sim.angles[5] < 100  # the sixth action is ignored


def test_feasibility_accepts_a_holdable_handover_and_rejects_an_unreachable_one():
    assert feasible(HandoverTask(EASY), seed=1)
    far = TaskConfig(x=(0.09, 0.09), z=(0.12, 0.12))  # in front of the fingertips
    assert not feasible(HandoverTask(far), seed=1)


def test_task_ranks_gentle_hold_over_hard_hold_over_drop():
    task = HandoverTask(EASY)
    hard, info, terminated = run(task, scripted_grip, seed=1)
    assert info["success"] and not terminated
    gentle, info, _ = run(HandoverTask(dataclasses.replace(EASY, force_penalty=0.05)),
                          scripted_grip, seed=1)  # fmt: skip
    assert gentle > hard
    dropped, info, terminated = run(task, lambda t: to_action([1000] * 6), seed=1)
    assert not info["success"] and terminated
    assert dropped < hard


def test_two_fingers_on_top_do_not_count_as_a_grasp():
    def two_fingers(task):
        closing = task.sim.time >= task.sim.arrive
        return to_action([1000, 1000, 0, 0, 1000, 1000] if closing else [1000] * 6)

    total, info, _ = run(HandoverTask(EASY), two_fingers, seed=1)
    assert not info["success"] and not info["grasp"]
    full, _, _ = run(HandoverTask(EASY), scripted_grip, seed=1)
    assert total < full


def test_the_thumb_counts_only_under_the_can_opposite_the_fingers():
    finger = np.array([3, 2, 4])  # index, middle, thumb
    weight = np.array([1.0, 1.0, 2.0])
    above, below = [0.0, 0.0, 0.027], [0.0, 0.0, -0.027]
    side = np.array([0.0, 0.0, 0.0])
    assert thumb_under(finger, weight, side, np.array([above, above, below]))
    assert not thumb_under(finger, weight, side, np.array([above, above, above]))
    end_face = np.array([0.0, 0.0, 1.0])
    assert not thumb_under(finger, weight, end_face, np.array([above, above, below]))
    assert not thumb_under(finger[2:], weight[2:], side[2:], np.array([below]))
    assert not thumb_under(finger[:2], weight[:2], side[:2], np.array([above, above]))
    assert list(geom_fingers(build_model())).count(4) > 0


def test_from_the_ready_pose_the_thumb_ends_under_the_can(model):
    task = HandoverTask()
    obs, _ = task.reset(seed=2_000_000)
    assert task.sim.angles == pytest.approx(READY, abs=1)
    assert obs[12:18] == pytest.approx(np.array(READY) / 1000)  # previous targets
    _, info, _ = run(task, scripted_grip, seed=2_000_000)
    assert info["fits"] and info["under"] and info["success"]
    # turning in from open while closing, the thumb pushes the can along its axis and ends
    # on the end face: force and angles alone counted that as a grasp
    h = gripped(model)
    assert (h.forces[:5] > 150).all() and not h.thumb_under()
    assert not Handover(model).thumb_under(), "no contact"


def test_a_can_that_hits_the_ready_thumb_does_not_fit():
    low = dataclasses.replace(TaskConfig(), approach_z=(-0.02, -0.02), approach_x=(0.12, 0.12))
    task = HandoverTask(low)
    fits = [run(task, scripted_grip, seed=s)[1]["fits"] for s in range(2_000_000, 2_000_010)]
    assert not all(fits)
    assert not feasible(task, seed=fits.index(False) + 2_000_000)


def test_the_hand_waits_open_and_pinches_before_the_other_fingers_close():
    def grab(config):
        task = HandoverTask(config)
        task.reset(seed=1)
        early, before_pinch, done, info = [], [], False, {}
        while not done:
            was_pinched = task.pinched
            _, _, terminated, truncated, info = task.step(to_action([0] * 6))
            done = terminated or truncated
            if task.sim.time < task.sim.arrive:
                early.append(task.sim.angles.copy())
            elif not was_pinched:
                before_pinch.append(task.sim.angles[:3].copy())
        return np.array(early), np.array(before_pinch), info

    early, before_pinch, info = grab(EASY)
    # the policy asks to close from the start; the open fingers settle at about 992 (the
    # motors' bias)
    assert early[:, :5].min() > 980 and early[:, 5].max() < 40
    assert before_pinch.min() > 980 and info["pinched"] and info["success"]
    free = dataclasses.replace(EASY, open_until_arrival=False, others_after_pinch=False)
    early, _, info = grab(free)
    assert early[:, :5].min() < 500 and not info["success"]


def test_task_penalises_force_and_is_reproducible():
    gentle = HandoverTask(dataclasses.replace(EASY, force_penalty=0.0))
    harsh = HandoverTask(dataclasses.replace(EASY, force_penalty=1.0))
    a, info_a, _ = run(gentle, scripted_grip, seed=3)
    b, info_b, _ = run(harsh, scripted_grip, seed=3)
    assert info_a["peak_g"] == pytest.approx(info_b["peak_g"])
    assert b < a
    again, _, _ = run(gentle, scripted_grip, seed=3)
    assert again == pytest.approx(a)


def test_closing_on_the_can_brings_the_pads_to_it():
    h = Handover()
    h.reset(MEASURED)
    open_hand = h.pad_distances()
    h.command(GRIP, 1000)
    h.step(1.5)
    assert open_hand.min() > 0.03
    assert h.pad_distances()[:4].max() < 0.012


def test_observation_layout():
    task = HandoverTask()
    task.reset(seed=0)
    obs, *_ = task.step(to_action([500] * 6))
    s = task.sim
    assert obs.shape == (HandoverTask.OBS_SIZE,) == (34,)
    assert obs[:6] == pytest.approx(s.angles / 1000, abs=1e-6)
    assert obs[6:12] == pytest.approx(s.forces / 1000, abs=1e-6)
    assert obs[12:18] == pytest.approx(np.array(READY) / 1000)  # held open until arrival
    palm = s.data.xpos[s.model.body("palm").id]
    assert obs[18:21] == pytest.approx((s.can_pos - palm) * 10, abs=1e-5)
    assert obs[21:24] == pytest.approx(s.can_axis, abs=1e-6)
    assert obs[27:32] == pytest.approx(s.pad_distances() / 0.05, abs=1e-5)
    assert obs[32] == 0.0  # not released yet
    assert obs[33] == pytest.approx(s.time / task.config.seconds, abs=1e-6)
