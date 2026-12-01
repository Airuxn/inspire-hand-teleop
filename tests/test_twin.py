from pathlib import Path

import numpy as np
import pytest

from inspire_teleop.driver import FINGERS, NUM_DOF
from inspire_teleop.twin import MotorModel, MotorParams, load_params
from inspire_teleop.twin.motor import load_steps, run_steps, save_params, simulate_step

STEPS = Path(__file__).parent.parent / "docs" / "data" / "step_response_2026-11-30.csv"


def test_no_motion_before_dead_time():
    p = MotorParams(dead_time=0.05)
    out = simulate_step(p, 1000, 200, 1000, np.array([0.01, 0.049, 0.08]))
    assert out[0] == out[1] == 1000
    assert out[2] < 1000


def test_cruise_velocity_is_rate_limited_by_speed():
    p = MotorParams(dead_time=0.0, accel_tau=0.001, gain_close=3.0, v_max_close=2000.0)
    for speed, velocity in ((300, 900.0), (1000, 2000.0)):
        a, b = simulate_step(p, 1000, 0, speed, np.array([0.1, 0.2]))
        assert (a - b) / 0.1 == pytest.approx(velocity, rel=0.01)


def test_settles_at_target_plus_direction_bias():
    p = MotorParams(bias_close=-15.0, bias_open=-5.0)
    assert simulate_step(p, 1000, 200, 1000, np.array([2.0]))[0] == pytest.approx(185, abs=0.5)
    assert simulate_step(p, 200, 600, 1000, np.array([2.0]))[0] == pytest.approx(595, abs=0.5)
    # the goal is clamped to the 0..1000 stroke
    assert simulate_step(p, 200, 0, 1000, np.array([2.0]))[0] == pytest.approx(0, abs=0.5)


def test_commands_reach_actuators_after_their_own_dead_time():
    fast, slow = MotorParams(dead_time=0.01), MotorParams(dead_time=0.1)
    motor = MotorModel([fast, slow], [1000, 1000])
    motor.command(0.0, [500, 500], [1000, 1000])
    motor.command(0.02, [800, 800], [1000, 1000])
    # the fast actuator takes both commands while the slow one still waits for the first
    a = run_steps(motor, [np.array([0.05, 2.0]), np.array([0.05, 2.0])])
    assert a[0][0] < 1000 and a[1][0] == 1000
    assert a[0][1] == pytest.approx(800, abs=0.5) and a[1][1] == pytest.approx(800, abs=0.5)


def test_fitted_params_round_trip(tmp_path):
    params = load_params()
    assert len(params) == NUM_DOF
    assert all(0 < p.dead_time < 0.1 for p in params)
    save_params(params, tmp_path / "p.json", source="x")
    again = load_params(tmp_path / "p.json")
    assert [p.dead_time for p in again] == pytest.approx([p.dead_time for p in params], abs=1e-4)


def test_fitted_model_matches_measured_steps():
    steps = load_steps(STEPS)
    for name, params in zip(FINGERS, load_params(), strict=True):
        err = np.concatenate(
            [
                simulate_step(params, a[0], target, speed, t) - a
                for speed, target, t, a in steps[name]
            ]
        )
        assert np.sqrt(np.mean(err**2)) < 35, name


class TestDigitalTwin:
    @pytest.fixture(autouse=True)
    def _mujoco(self):
        pytest.importorskip("mujoco")

    def make(self, **kw):
        from inspire_teleop.twin.mujoco_twin import DigitalTwin

        return DigitalTwin(**kw)

    def test_starts_open_and_maps_units(self):
        twin = self.make()
        assert twin.angles == pytest.approx([1000] * NUM_DOF, abs=3)
        assert twin.to_units(twin.to_radians(np.array([0, 250, 1000.0]).repeat(2))) == (
            pytest.approx(np.array([0, 250, 1000.0]).repeat(2))
        )

    def test_joints_follow_the_motor_model(self):
        twin = self.make()
        twin.command([200] * 4 + [1000, 1000], 1000)
        twin.step(0.25)
        assert twin.angles[:4] == pytest.approx(twin.motor.angle[:4], abs=15)
        twin.run_until(1.5)
        assert twin.angles[:4] == pytest.approx([200] * 4, abs=12)
        assert twin.angles[4:] == pytest.approx([1000, 1000], abs=15)

    def test_thumb_rotated_in_is_blocked_by_closed_fingers(self):
        fist = [96, 116, 144, 45, 42, 24]
        blocked = self.make()
        blocked.command(fist)
        blocked.step(1.0)
        free = self.make()
        free.command(fist[:5] + [1000])
        free.step(1.0)
        # thumb_bend stops on the fingers instead of reaching 42 (real hand: 565)
        assert blocked.angles[4] > 100
        assert free.angles[4] < 80

    def test_kinematic_pose_matches_the_simulated_pose(self):
        from inspire_teleop.twin.mujoco_twin import set_pose

        twin = self.make()
        twin.command([300, 400, 500, 600, 700, 200])
        twin.step(1.0)
        posed, still_open = self.make(), self.make()
        set_pose(posed.model, posed.data, twin.angles)
        assert posed.data.xpos == pytest.approx(twin.data.xpos, abs=1e-3)
        set_pose(posed.model, posed.data, [np.nan] * NUM_DOF)
        assert posed.data.xpos == pytest.approx(still_open.data.xpos, abs=1e-3)

    def test_serial_port_moves_with_twin_dynamics(self):
        from inspire_teleop.driver import InspireHand, ModbusRTU
        from inspire_teleop.sim_serial import FakeClock
        from inspire_teleop.twin.serial import TwinSerial

        clock = FakeClock()
        hand = InspireHand(ModbusRTU(TwinSerial(clock=clock)))
        params = load_params()
        hand.set_angles([200] * 4 + [1000, 1000])
        clock.sleep(min(p.dead_time for p in params[:4]) / 2)
        # within the dead time only the joints settling under gravity shows
        assert hand.get_angles()[:4] == pytest.approx([1000] * 4, abs=3)
        clock.sleep(1.5)
        angles = hand.get_angles()
        assert angles[:4] == pytest.approx([200] * 4, abs=15)
        assert angles[4:] == pytest.approx([1000, 1000], abs=15)

    def test_renderer_draws_the_pose_and_orbits(self):
        from inspire_teleop.twin.view import TwinRenderer

        try:
            renderer = TwinRenderer(160, 120)
        except Exception as exc:  # no OpenGL context on this machine
            pytest.skip(f"offscreen rendering unavailable: {exc}")
        open_img = renderer.render([np.nan] * NUM_DOF)
        assert open_img.shape == (120, 160, 3) and open_img.any()
        assert (renderer.render([0] * NUM_DOF) != open_img).any()
        renderer.orbit(1000, 1000)
        assert renderer.camera.elevation == -89.0
        renderer.zoom(-100)
        assert renderer.camera.distance == 1.0
        renderer.close()
