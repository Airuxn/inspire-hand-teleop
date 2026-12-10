import csv
from pathlib import Path

import numpy as np
import pytest

from inspire_teleop.driver import FINGERS, NUM_DOF, InspireHand, ModbusRTU
from inspire_teleop.latency import LatencyRecorder
from inspire_teleop.shadow import LagConfig, LagDetector, ShadowHand, constant_rate_params
from inspire_teleop.sim_serial import FakeClock, FakeInspireSerial
from inspire_teleop.twin import MotorModel, load_params
from inspire_teleop.twin.motor import run_steps

DATA = Path(__file__).parent.parent / "docs" / "data"
INDEX, THUMB_BEND = FINGERS.index("index"), FINGERS.index("thumb_bend")


def test_idle_until_reset():
    shadow = ShadowHand(use_twin=False)
    assert not shadow.active and shadow.model == ShadowHand.MOTOR
    shadow.command(1.0, [0] * NUM_DOF, 1000)  # ignored
    assert np.isnan(shadow.predict(2.0)).all()
    shadow.reset(10.0, [1000] * NUM_DOF)
    # without a command it stays put, apart from settling at the fitted end offset (<= 17)
    assert shadow.active and shadow.predict(10.5) == pytest.approx([1000] * NUM_DOF, abs=17)
    shadow.stop()
    assert not shadow.active and np.isnan(shadow.target).all()


def test_motor_shadow_follows_the_fitted_model():
    shadow = ShadowHand(use_twin=False)
    shadow.reset(500.0, [1000] * NUM_DOF)
    shadow.command(500.0, [200] * NUM_DOF, 600)
    motor = MotorModel(load_params(), [1000] * NUM_DOF)
    motor.command(0.0, [200] * NUM_DOF, [600] * NUM_DOF)
    expected = np.array([a[0] for a in run_steps(motor, [np.array([0.3])] * NUM_DOF)])
    assert shadow.predict(500.3) == pytest.approx(expected, abs=1.0)
    assert shadow.target == pytest.approx([200] * NUM_DOF)


def test_constant_rate_shadow_matches_the_simulated_hand():
    clock = FakeClock()
    hand = InspireHand(ModbusRTU(FakeInspireSerial(clock=clock)))
    hand.set_speeds(500)
    shadow = ShadowHand.constant_rate()
    assert shadow.model == ShadowHand.CONSTANT_RATE
    shadow.reset(clock.monotonic(), hand.get_angles())
    target = [0, 200, 400, 600, 800, 1000]
    hand.set_angles(target)
    shadow.command(clock.monotonic(), target, 500)
    for _ in range(5):
        clock.sleep(0.2)
        assert shadow.predict(clock.monotonic()) == pytest.approx(hand.get_angles(), abs=2)


def test_constant_rate_params_take_a_full_stroke_in_0_8_s():
    (p, *_) = constant_rate_params()
    assert p.dead_time == 0 and p.gain_close * 1000 == pytest.approx(1250)


def test_lag_is_flagged_only_after_it_lasts():
    det = LagDetector(LagConfig(units=100, seconds=0.3))
    target, predicted = np.zeros(NUM_DOF), np.zeros(NUM_DOF)
    blocked = np.zeros(NUM_DOF)
    blocked[INDEX] = 300  # the index stopped on something at 300
    assert not det.update(0.0, blocked, predicted, target).any()
    assert not det.update(0.29, blocked, predicted, target).any()
    assert det.update(0.3, blocked, predicted, target)[INDEX]
    assert det.behind[INDEX] == pytest.approx(300)
    blocked[INDEX] = 80  # between the release (50) and the trigger (100): stays flagged
    assert det.update(0.4, blocked, predicted, target)[INDEX]
    blocked[INDEX] = 20
    assert not det.update(0.5, blocked, predicted, target).any()


def test_the_timer_survives_a_dip_above_half_the_trigger():
    det = LagDetector(LagConfig(units=100, seconds=0.3))
    zero = np.zeros(NUM_DOF)
    det.update(0.0, np.full(NUM_DOF, 150.0), zero, zero)
    det.update(0.2, np.full(NUM_DOF, 60.0), zero, zero)
    assert det.update(0.3, np.full(NUM_DOF, 150.0), zero, zero).all()


def test_a_short_lag_is_not_flagged():
    det = LagDetector(LagConfig(units=100, seconds=0.3))
    zero, blocked = np.zeros(NUM_DOF), np.full(NUM_DOF, 300.0)
    det.update(0.0, blocked, zero, zero)
    det.update(0.2, zero, zero, zero)
    assert not det.update(0.35, blocked, zero, zero).any()


def test_unknown_angles_clear_the_flags():
    det = LagDetector(LagConfig(seconds=0.0))
    zero = np.zeros(NUM_DOF)
    assert det.update(0.0, np.full(NUM_DOF, 500.0), zero, zero).all()
    assert not det.update(0.1, np.full(NUM_DOF, np.nan), zero, zero).any()


def replay(shadow, t_act, actual, commands):
    """What the hand link does: commands into the shadow, then compare at each reading."""
    det = LagDetector()
    shadow.reset(t_act[0], actual[0])
    flags = np.zeros((len(t_act), NUM_DOF), dtype=bool)
    k = 0
    for i, t in enumerate(t_act):
        while k < len(commands) and commands[k][0] <= t:
            shadow.command(*commands[k])
            k += 1
        flags[i] = det.update(t, actual[i], shadow.predict(t), shadow.target)
    return flags


def teleop_recording(name: str):
    rec = LatencyRecorder.load(DATA / name)
    t_act, actual = rec.series("actual")
    t_cmd, cmd = rec.series("command")
    return t_act, actual, [(t, c, 1000) for t, c in zip(t_cmd, cmd, strict=True)]


def deodorant_recording():
    with open(DATA / "force_close_deodorant_2026-12-01.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t"]) for r in rows])
    phase = np.array([r["phase"] for r in rows])
    actual = np.array([[float(r[f"angle_{f}"]) for f in FINGERS] for r in rows])
    closed = [0] * 5 + [1000]  # scripts/force_probe.py close: speed 300, four fingers to 0
    commands = [(t[phase == "closing"][0], closed, 300)]
    return t, actual, commands, phase


def test_motor_model_alone_flags_the_thumb_blocked_by_the_index():
    # 30 fps recording, 6.0-6.9 s: fist with the thumb rotated in, the thumb hits the index
    t, actual, commands = teleop_recording("latency_2026-11-30_30fps.csv")
    flags = replay(ShadowHand(use_twin=False), t, actual, commands)
    fist = (t - t[0] > 6.0) & (t - t[0] < 6.9)
    assert flags[fist, INDEX].any() and flags[fist, THUMB_BEND].any()


@pytest.mark.twin
class TestTwinShadow:
    @pytest.fixture(autouse=True)
    def _mujoco(self):
        pytest.importorskip("mujoco")

    def test_follows_the_digital_twin(self):
        from inspire_teleop.twin.mujoco_twin import DigitalTwin

        shadow = ShadowHand(use_twin=True)
        assert shadow.model == ShadowHand.TWIN
        shadow.reset(100.0, [1000] * NUM_DOF)
        shadow.command(100.0, [200] * 4 + [1000, 1000], 1000)
        twin = DigitalTwin()
        twin.command([200] * 4 + [1000, 1000], 1000)
        twin.run_until(0.4)
        assert shadow.predict(100.4) == pytest.approx(np.clip(twin.angles, 0, 1000), abs=1)

    @pytest.mark.parametrize(
        "name", ["latency_2026-11-30_15fps.csv", "latency_2026-11-30_30fps.csv"]
    )
    def test_free_teleoperation_is_not_flagged(self, name):
        t, actual, commands = teleop_recording(name)
        flags = replay(ShadowHand(use_twin=True), t, actual, commands)
        # thumb_bend, whose speed depends on its position, is flagged in the last reading of
        # the 15 fps recording; nothing else is
        assert flags.sum() <= 1
        assert not np.delete(flags, THUMB_BEND, axis=1).any()

    def test_a_deodorant_bottle_in_the_hand_is_flagged(self):
        t, actual, commands, phase = deodorant_recording()
        flags = replay(ShadowHand(use_twin=True), t, actual, commands)
        holding = phase == "holding"
        assert flags[holding, :4].all(), "all four fingers rest on the bottle"
