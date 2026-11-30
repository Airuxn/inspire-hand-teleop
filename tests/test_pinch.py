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
    return PinchMeasure(gap=0.1, index_reach=0.6, gap_to_dip=0.3)


def run(assist: PinchAssist, pinching: bool, frames: int, target=OPEN, actual=NAN, t=0.0):
    out = target
    for k in range(frames):
        out = assist.update(pinching, target, actual, t + k * 0.03)
    return out


def test_pinch_needs_tips_together_and_index_out_of_the_palm():
    cfg = PinchConfig()
    assert is_pinch(pinch_measure(), cfg, active=False)
    fist = PinchMeasure(gap=0.18, index_reach=0.26, gap_to_dip=0.10)
    assert not is_pinch(fist, cfg, active=False)
    side = PinchMeasure(gap=0.2, index_reach=0.6, gap_to_dip=0.1)  # thumb on side of index
    assert not is_pinch(side, cfg, active=False)


def test_hysteresis_keeps_an_active_pinch_with_a_slightly_wider_gap():
    cfg = PinchConfig()
    loose = PinchMeasure(gap=0.38, index_reach=0.6, gap_to_dip=0.5)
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
    assert not is_pinch(measure(hand.world), PinchConfig(), active=False)


def test_thumb_moves_first_with_index_held_at_minimum():
    assist = PinchAssist()
    target = OPEN.copy()
    target[INDEX] = 200  # webcam says index curled
    out = run(assist, True, 3, target=target)
    assert assist.phase == PinchAssist.THUMB
    assert (out[THUMB_BEND], out[THUMB_ROTATE]) == (540, 104)
    assert out[INDEX] == 500


def test_index_closes_once_thumb_arrives():
    assist = PinchAssist()
    run(assist, True, 3)
    actual = OPEN.copy()
    actual[THUMB_BEND], actual[THUMB_ROTATE] = 530, 110
    out = assist.update(True, OPEN, actual, 0.2)
    assert assist.phase == PinchAssist.CLOSE
    assert out[INDEX] == 560


def test_index_waits_while_thumb_is_still_far():
    assist = PinchAssist()
    run(assist, True, 3)
    actual = OPEN.copy()
    actual[THUMB_BEND], actual[THUMB_ROTATE] = 800, 400
    out = assist.update(True, OPEN, actual, 0.2)
    assert assist.phase == PinchAssist.THUMB
    assert out[INDEX] == 1000  # max(webcam index, 500)


def test_timeout_closes_index_if_thumb_never_reports_arrival():
    assist = PinchAssist()
    run(assist, True, 3)
    out = assist.update(True, OPEN, NAN, 0.06 + PinchConfig().settle_timeout_s)
    assert assist.phase == PinchAssist.CLOSE
    assert out[INDEX] == 560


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
