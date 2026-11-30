import cv2
import numpy as np
import pytest
from conftest import DATA

from inspire_teleop.pinch import (
    INDEX,
    THUMB_BEND,
    THUMB_ROTATE,
    PinchAssist,
    PinchConfig,
    PinchMeasure,
    is_pinch,
    measure,
)
from inspire_teleop.tracking import HandTracker

NAN = np.full(6, np.nan)
OPEN = np.full(6, 1000.0)


def pinch_measure() -> PinchMeasure:
    return PinchMeasure(gap=0.1, index_reach=0.6)


def run(assist: PinchAssist, pinching: bool, frames: int, target=OPEN, actual=NAN, t=0.0):
    out = target
    for k in range(frames):
        out = assist.update(pinching, target, actual, t + k * 0.03)
    return out


def test_pinch_needs_tips_together_and_index_out_of_the_palm():
    cfg = PinchConfig()
    assert is_pinch(pinch_measure(), cfg, active=False)
    fist = PinchMeasure(gap=0.12, index_reach=0.27)  # thumb over the curled index in the image
    assert not is_pinch(fist, cfg, active=False)
    apart = PinchMeasure(gap=0.45, index_reach=0.6)
    assert not is_pinch(apart, cfg, active=False)


def test_gap_is_measured_in_the_image_relative_to_hand_size():
    world = np.zeros((21, 3))
    world[9] = [0, -0.08, 0]  # middle MCP: palm length 8 cm
    world[8] = [0, -0.15, 0]  # index tip 7 cm from index MCP (at the origin)
    world[5] = [0, -0.08, 0]
    image = np.tile([0.5, 0.9], (21, 1))  # everything at the wrist unless placed below
    image[12] = [0.5, 0.5]  # middle tip: hand is 0.4 image heights tall
    image[4], image[8] = [0.45, 0.6], [0.48, 0.6]  # tips 0.03 widths apart
    m = measure(world, image, aspect=4 / 3)
    assert m.gap == pytest.approx(0.03 * 4 / 3 / 0.4)
    assert m.index_reach == pytest.approx(0.07 / 0.08)


def test_hysteresis_keeps_an_active_pinch_with_a_slightly_wider_gap():
    cfg = PinchConfig()
    loose = PinchMeasure(gap=0.25, index_reach=0.6)
    assert not is_pinch(loose, cfg, active=False)
    assert is_pinch(loose, cfg, active=True)


@pytest.mark.parametrize("name", ["fist", "victory", "pointing_up", "thumb_up"])
def test_sample_photos_are_not_pinches(name):
    image = cv2.imread(str(DATA / f"{name}.jpg"))
    assert image is not None
    image = cv2.flip(image, 1)
    tracker = HandTracker()
    try:
        (hand,) = tracker.detect(image, 1.0)
    finally:
        tracker.close()
    aspect = image.shape[1] / image.shape[0]
    assert not is_pinch(measure(hand.world, hand.image, aspect), PinchConfig(), active=False)


def test_thumb_moves_first_with_index_held_at_minimum():
    assist = PinchAssist()
    target = OPEN.copy()
    target[INDEX] = 200  # webcam says index curled
    out = run(assist, True, 3, target=target)
    assert assist.phase == PinchAssist.THUMB
    assert (out[THUMB_BEND], out[THUMB_ROTATE]) == (540, 104)
    assert out[INDEX] == 500


def test_index_closes_once_thumb_arrives_and_stays():
    assist = PinchAssist()
    run(assist, True, 3)
    actual = OPEN.copy()
    actual[THUMB_BEND], actual[THUMB_ROTATE] = 546, 94  # where the real thumb stops
    out = run(assist, True, 2, actual=actual, t=0.2)
    assert assist.phase == PinchAssist.THUMB, "arrived, not yet held for 3 frames"
    assert out[INDEX] == 1000
    out = run(assist, True, 1, actual=actual, t=0.3)
    assert assist.phase == PinchAssist.CLOSE
    assert out[INDEX] == 460
    assert (out[THUMB_BEND], out[THUMB_ROTATE]) == (540, 104), "thumb command never changes"


def test_thumb_passing_through_the_target_does_not_close_the_index():
    assist = PinchAssist()
    run(assist, True, 3)
    near, away = OPEN.copy(), OPEN.copy()
    near[THUMB_BEND], near[THUMB_ROTATE] = 546, 94
    away[THUMB_BEND], away[THUMB_ROTATE] = 600, 94
    for actual in (near, near, away, near, near):
        run(assist, True, 1, actual=actual, t=0.2)
    assert assist.phase == PinchAssist.THUMB


def test_index_waits_while_thumb_is_still_far():
    assist = PinchAssist()
    run(assist, True, 3)
    actual = OPEN.copy()
    actual[THUMB_BEND], actual[THUMB_ROTATE] = 800, 400
    out = assist.update(True, OPEN, actual, 0.2)
    assert assist.phase == PinchAssist.THUMB
    assert out[INDEX] == 1000  # max(webcam index, 500)


def test_index_never_closes_while_the_thumb_is_reported_away():
    assist = PinchAssist()
    run(assist, True, 3)
    actual = OPEN.copy()
    actual[THUMB_BEND], actual[THUMB_ROTATE] = 800, 400
    target = OPEN.copy()
    target[INDEX] = 200
    out = assist.update(True, target, actual, 10.0)
    assert assist.phase == PinchAssist.THUMB, "no timeout while the hand reports its angles"
    assert out[INDEX] == 500


def test_a_few_frames_without_a_hand_keep_the_pinch():
    assist = PinchAssist()
    run(assist, True, 3)
    assist.hand_lost()
    assist.hand_lost()
    run(assist, True, 1, t=0.5)
    assert assist.phase == PinchAssist.THUMB
    for _ in range(3):
        assist.hand_lost()
    assert assist.phase == PinchAssist.IDLE


def test_timeout_closes_index_only_without_angle_feedback():
    assist = PinchAssist()
    run(assist, True, 3)
    out = assist.update(True, OPEN, NAN, 0.06 + PinchConfig().settle_timeout_s)
    assert assist.phase == PinchAssist.CLOSE
    assert out[INDEX] == 460


def test_releasing_the_pinch_returns_to_webcam_tracking():
    assist = PinchAssist()
    run(assist, True, 3)
    out = run(assist, False, 3, t=1.0)
    assert assist.phase == PinchAssist.IDLE
    np.testing.assert_array_equal(out, OPEN)


def test_single_frame_glitch_does_not_trigger_or_release():
    assist = PinchAssist()
    run(assist, True, 2)
    run(assist, False, 1)
    run(assist, True, 2)
    assert assist.phase == PinchAssist.IDLE
    run(assist, True, 3)
    run(assist, False, 2)
    assert assist.phase == PinchAssist.THUMB


def test_disabled_assist_passes_target_through():
    assist = PinchAssist()
    assist.enabled = False
    out = run(assist, True, 5)
    np.testing.assert_array_equal(out, OPEN)
    assert assist.phase == PinchAssist.IDLE
