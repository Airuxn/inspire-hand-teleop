"""Teleoperation session: camera -> tracking -> retargeting -> filter -> hand link.

Runs the vision pipeline on a worker thread. Front ends (the Qt app and the OpenCV
window) call the control methods and poll `snapshot()` for display.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .demos import EpisodeRecorder, load_demo_dir, new_episode_folder, save_demo_dir
from .driver import FINGERS, NUM_DOF, InspireHand, ModbusError, ModbusRTU
from .filters import OneEuroFilter
from .grasp import GripLimiter
from .latency import LatencyRecorder
from .link import HandLink
from .pinch import PinchAssist, is_pinch, measure
from .policy import Model, PolicyRunner, policy_command, record_trial
from .retarget import Calibration, features
from .shadow import ShadowHand
from .tracking import Camera, HandObservation, HandTracker, draw_hand

REQUIRED_CALIBRATION_POSES = frozenset({"open", "closed"})
OPTIONAL_CALIBRATION_POSE = "pinch"
OPTIONAL_CALIBRATION_POSES = frozenset({"pinch", "thumb_out", "thumb_in"})
THUMB_ROTATE_INDEX = FINGERS.index("thumb_rotate")

CALIBRATION_POSES = {
    "open": (
        "Open hand: stretch every finger toward the camera, palm facing the lens, fingers "
        "close together; thumb flat along the side of the index (not sticking out)."
    ),
    "closed": (
        "Fist: curl all fingers tight into the palm; thumb folded across the middle of the fingers."
    ),
    "pinch": (
        "Pinch (optional): thumb tip on index tip (OK gesture), other fingers relaxed and open."
    ),
    "thumb_out": (
        "Thumb outward (optional): stretch the thumb away from the palm like a hitchhiker "
        "gesture, thumb extended and clear of the fingers."
    ),
    "thumb_in": (
        "Thumb inward (optional): swing the thumb across the palm toward the little-finger "
        "side, full opposition (fingers may stay relaxed)."
    ),
}

CALIBRATION_HINTS = (
    "One hand to the camera, palm toward you, about 40–60 cm away, hold each pose still "
    "for about two seconds while recording.\n"
    "• Open and fist are required.\n"
    "• For thumb in/out: record thumb outward, then thumb inward (improves thumb_rotate).\n"
    "• Pinch: thumb tip on index tip; it maps to the robot pinch pose.\n"
    "• If save reports poses looked almost the same, exaggerate the difference."
)

CALIBRATION_SAMPLES = 45
MIN_CALIBRATION_RANGE = 0.25  # radians between open and fist


def pick_hand(hands: list[HandObservation], which: str) -> HandObservation | None:
    if which == "any":
        return max(hands, key=lambda h: h.score, default=None)
    return next((h for h in hands if h.handedness == which.capitalize()), None)


@dataclass
class Snapshot:
    frame: np.ndarray | None = None  # mirrored, annotated BGR
    camera_on: bool = False
    hand_detected: bool = False
    handedness: str = ""
    connected: bool = False
    connection_lost: str = ""  # why the hand was disconnected by itself (cable, power)
    mock: bool = False
    twin: bool = False  # the simulated hand runs the MuJoCo digital twin
    teleop_on: bool = False
    busy: str = ""  # name of a running hardware routine, if any
    target: np.ndarray | None = None
    actual: np.ndarray = field(default_factory=lambda: np.full(NUM_DOF, np.nan))
    forces: np.ndarray = field(default_factory=lambda: np.full(NUM_DOF, np.nan))
    contact: np.ndarray = field(default_factory=lambda: np.zeros(NUM_DOF, dtype=bool))
    grasping: bool = False
    held: np.ndarray = field(default_factory=lambda: np.zeros(NUM_DOF, dtype=bool))  # gentle grip
    predicted: np.ndarray = field(default_factory=lambda: np.full(NUM_DOF, np.nan))
    lagging: np.ndarray = field(default_factory=lambda: np.zeros(NUM_DOF, dtype=bool))
    shadow_model: str = ""  # what predicts the angles: ShadowHand.TWIN, MOTOR or CONSTANT_RATE
    fps: float = 0.0
    write_ms: float = float("nan")
    pipeline_ms: float = float("nan")
    bus_errors: int = 0
    last_error: str = ""
    calibrated: bool = False
    calibrating: str = ""
    calib_progress: int = 0
    logging_to: str = ""
    pinch_phase: str = ""  # "" (off), "thumb" (placing thumb), "close" (index closing)
    pinch_gap: float = float("nan")  # thumb tip - index tip, in palm lengths
    scene_frame: np.ndarray | None = None  # demonstration camera, BGR, not mirrored
    scene_on: bool = False
    recording: str = ""  # folder of the episode being recorded
    episode_frames: int = 0
    episode_seconds: float = 0.0
    recording_error: str = ""
    policy: str = ""  # "" (off), "loading" or "running"
    policy_steps: int = 0
    policy_ms: float = float("nan")
    trial_seconds: float = 0.0
    trial_peak: float = 0.0  # highest finger force in this trial, g


def _close_quietly(hand: InspireHand) -> None:
    try:
        hand.close()
    except OSError:  # the adapter is already gone
        pass


class TeleopSession:
    def __init__(self, calibration_path: Path = Path("calibration.json"), which_hand: str = "any"):
        self.calibration_path = calibration_path
        self.which_hand = which_hand
        self.calibration_warning = ""
        try:
            self.calibration, self.calibrated = Calibration.load_or_default(calibration_path)
        except (ValueError, KeyError, TypeError, OSError) as exc:  # damaged or unreadable file
            broken = calibration_path.with_name(calibration_path.name + ".broken")
            try:
                calibration_path.replace(broken)
                kept = f"moved it to {broken}"
            except OSError:
                kept = "left it in place"
            self.calibration, self.calibrated = Calibration(), False
            self.calibration_warning = (
                f"Could not read the calibration {calibration_path} ({exc}); {kept} and use "
                "the default calibration. Calibrate again for best tracking."
            )
        self.filter = OneEuroFilter()
        self.pinch = PinchAssist()
        self.grip = GripLimiter()
        self.recorder: LatencyRecorder | None = None
        self.speed, self.force = 1000, 500

        self.camera: Camera | None = None
        self.scene_camera: Camera | None = None
        self.scene_camera_name = ""
        self.demo_dir = load_demo_dir(calibration_path.parent)
        self.episode: EpisodeRecorder | None = None
        self.episode_ended = ""  # set when an episode is stopped by something other than the user
        self.policy: PolicyRunner | None = None
        self.policy_model: Model | None = None
        self.policy_action_steps = 0
        self.policy_ended = ""  # set when the policy is stopped by something other than the user
        self.policy_log: list[str] = []  # the policy's last output lines when it was stopped
        self._trial_start = 0.0
        self._trial_peak = 0.0
        self._scene_frame: np.ndarray | None = None
        self._scene_seq = 0
        self.tracker: HandTracker | None = None
        self.hand: InspireHand | None = None
        self.link: HandLink | None = None
        self.mock = False
        # simulated hand: None = the MuJoCo twin when installed, else the constant-rate model
        self.use_twin: bool | None = None
        self.twin = False
        self.connection_lost = ""
        self.teleop_on = False
        self.busy = ""
        self.log_path: Path | None = None
        # a new CSV log in this folder for every teleoperation session; None = off
        self.auto_log_dir: Path | None = None
        self._auto_logging = False

        self._lock = threading.Lock()
        self._snapshot = Snapshot()
        self._target: np.ndarray | None = None
        self._pinch_gap = float("nan")
        self._calib_pose = ""
        self._calib_buffer: list[np.ndarray] = []
        self._calib_results: dict[str, list[float]] = {}
        self._use_pinch_preset(self.calibration)
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # camera ---------------------------------------------------------------

    def start_camera(self, index: int = 0) -> None:
        self.stop_camera()
        if self.tracker is None:
            self.tracker = HandTracker()
        self.camera = Camera(index)

    def stop_camera(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            camera.close()
        self.filter.reset()

    def start_scene_camera(self, index: int, name: str = "") -> None:
        """The camera that films the robot hand and the object for demonstrations."""
        self.stop_scene_camera()
        self.scene_camera = Camera(index)
        self.scene_camera_name = name or f"camera {index}"

    def stop_scene_camera(self) -> None:
        self.stop_episode(False, "scene camera stopped")
        self.stop_policy("scene camera stopped")
        camera, self.scene_camera = self.scene_camera, None
        self._scene_frame, self._scene_seq = None, 0
        if camera is not None:
            camera.close()

    # demonstrations -------------------------------------------------------

    def start_episode(self, task: str) -> Path | None:
        """Start recording an episode; needs the scene camera and running teleoperation."""
        if self.episode is not None or self.scene_camera is None or not self.teleop_on:
            return None
        link = self.link
        assert link is not None

        def sample() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return link.actual.copy(), link.forces.copy(), link.sent

        folder = new_episode_folder(self.demo_dir)
        link.read_always = True
        self.episode = EpisodeRecorder(
            self.scene_camera, sample, folder, task.strip(), self.scene_camera_name
        )
        self.episode.start()
        return folder

    def set_demo_dir(self, folder: Path) -> bool:
        """Record future episodes in `folder` and remember it; not while recording."""
        if self.episode is not None:
            return False
        self.demo_dir = folder
        save_demo_dir(self.calibration_path.parent, folder)
        return True

    def stop_episode(self, success: bool | None, note: str = "") -> Path | None:
        """Keep the episode as a success or failure, or discard it (`success` None)."""
        episode, self.episode = self.episode, None
        if episode is None:
            return None
        if self.link is not None:
            self.link.read_always = False
        folder = episode.finish(success, note)
        if folder is not None and note:
            self.episode_ended = f"{folder.name} saved as failed ({note})"
        return folder

    # policy ---------------------------------------------------------------

    def start_policy(self, model: Model, uv: str, action_steps: int) -> str:
        """Let `model` drive the hand from the scene camera; returns why it cannot, or ""."""
        if self.policy is not None:
            return "a policy is already running"
        if self.hand is None or self.link is None:
            return "connect the hand first"
        if self.scene_camera is None:
            return "start the scene camera first"
        if self.busy or self.episode is not None:
            return "wait for the running test or episode to finish"
        self.set_teleop(False)
        link = self.link

        def state() -> np.ndarray:
            return np.concatenate([link.actual, link.forces])

        link.read_always = True
        link.submit(np.full(NUM_DOF, 1000.0), time.monotonic())  # trials start open
        link.enabled = True
        self.policy_model, self.policy_action_steps = model, action_steps
        self.policy = PolicyRunner(
            policy_command(uv, model.path, action_steps),
            self.scene_camera,
            state,
            lambda action: link.submit(action, time.monotonic()),
        )
        self._start_trial()
        self.policy.start()
        return ""

    def end_trial(self, success: bool) -> Path | None:
        """Record the trial's outcome and start the next one."""
        policy, model = self.policy, self.policy_model
        if policy is None or model is None or not policy.ready:
            return None
        path = record_trial(
            model,
            "success" if success else "failed",
            time.monotonic() - self._trial_start,
            self._trial_peak,
            action_steps=self.policy_action_steps,
            gentle_grip_g=f"{self.grip.grams:.0f}" if self.grip.enabled else "",
        )
        policy.new_trial()
        self._start_trial()
        return path

    def _start_trial(self) -> None:
        self._trial_start, self._trial_peak = time.monotonic(), 0.0

    def stop_policy(self, note: str = "") -> None:
        """Stop the policy and open the hand."""
        policy, self.policy = self.policy, None
        if policy is None:
            return
        policy.stop()
        if note:
            self.policy_log = list(policy.tail)
            self.policy_ended = note
        link, hand = self.link, self.hand
        if link is None or hand is None or link.lost:  # the hand holds its last pose
            return
        link.enabled = False
        link.read_always = False
        try:
            hand.open_all()
        except ModbusError, OSError:
            pass

    def _check_policy(self) -> None:
        policy = self.policy
        if policy is not None and policy.error:
            self.stop_policy(policy.error)

    # hand -----------------------------------------------------------------

    def connect(
        self,
        port: str | None,
        mock: bool = False,
        slave_id: int = 1,
        baudrate: int = 115200,
        rate_hz: float = 60.0,
    ) -> int:
        """Open the hand (or a simulated one) and start streaming; returns the hand id."""
        from .twin.serial import twin_available

        self.disconnect()
        twin = False
        if mock:
            from .sim_serial import FakeInspireSerial
            from .twin.serial import TwinSerial

            twin = twin_available() if self.use_twin is None else self.use_twin
            serial = (TwinSerial if twin else FakeInspireSerial)(slave_id, latency=True)
            hand = InspireHand(ModbusRTU(serial, slave_id))
            shadow = ShadowHand(use_twin=True) if twin else ShadowHand.constant_rate()
        else:
            if port is None:
                raise ValueError("no serial port selected")
            hand = InspireHand.open(port, baudrate, slave_id)
            shadow = ShadowHand(use_twin=twin_available())
        try:
            hand_id = hand.hand_id()
            hand.set_speeds(self.speed)
            hand.set_forces(self.force)
        except ModbusError, OSError:
            _close_quietly(hand)
            raise
        self.hand, self.mock, self.twin = hand, mock, twin
        self.grip.reset()
        self.link = HandLink(hand, rate_hz=rate_hz, grip=self.grip, shadow=shadow)
        self.link.enabled = False
        self.link.speed = self.speed
        self.link.log_to(self.log_path)
        self.link.start()
        return hand_id

    def disconnect(self) -> None:
        self.stop_episode(False, "hand disconnected")
        self.stop_policy("hand disconnected")
        self.teleop_on = False
        self._end_auto_log()
        self.connection_lost = ""
        link, self.link = self.link, None
        hand, self.hand = self.hand, None
        if link is not None:
            link.stop()
        if hand is not None:
            if not (link is not None and link.lost):
                try:
                    hand.open_all()
                except ModbusError, OSError:
                    pass
            _close_quietly(hand)

    def _check_link(self) -> None:
        """Drop a hand whose serial port stopped working; the hand holds its last pose."""
        link = self.link
        if link is None or not link.lost:
            return
        self.stop_episode(False, f"connection lost: {link.lost}")
        self.stop_policy(f"connection lost: {link.lost}")
        self.teleop_on = False
        self._end_auto_log()
        self.link = None
        hand, self.hand = self.hand, None
        link.stop()
        if hand is not None:
            _close_quietly(hand)
        self.connection_lost = link.lost

    def set_motion_limits(self, speed: int, force: int) -> None:
        self.speed, self.force = speed, force
        if self.link is not None:
            self.link.speed = speed
        if self.hand is not None:
            self.hand.set_speeds(speed)
            self.hand.set_forces(force)

    def set_teleop(self, on: bool) -> None:
        if on and (self.hand is None or self.busy or self.policy is not None):
            return
        if on and not self.teleop_on:
            self._start_auto_log()
        self.teleop_on = on
        if self.link is not None:
            self.link.enabled = on
        if not on:
            self._end_auto_log()

    def set_auto_log(self, folder: Path | None) -> None:
        """Log every teleoperation session to its own CSV in `folder` (None = stop)."""
        self.auto_log_dir = folder
        if folder is None:
            self._end_auto_log()
        elif self.teleop_on:
            self._start_auto_log()

    def _start_auto_log(self) -> None:
        folder = self.auto_log_dir
        if folder is None or self.log_path is not None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"teleop_{time.strftime('%Y%m%d_%H%M%S')}"
        path, n = folder / f"{stem}.csv", 1
        while path.exists():
            n += 1
            path = folder / f"{stem}_{n}.csv"
        self.set_logging(path)
        self._auto_logging = True

    def _end_auto_log(self) -> None:
        if self._auto_logging:
            self._auto_logging = False
            self.set_logging(None)

    def start_latency_benchmark(self) -> bool:
        """Record every stage of the teleop chain until `stop_latency_benchmark`."""
        if self.link is None or not self.teleop_on:
            return False
        self.recorder = LatencyRecorder()
        self.link.recorder = self.recorder
        return True

    def stop_latency_benchmark(self) -> LatencyRecorder | None:
        recorder, self.recorder = self.recorder, None
        if self.link is not None:
            self.link.recorder = None
        return recorder

    def open_hand(self) -> None:
        self.stop_policy()
        self.set_teleop(False)
        if self.hand is not None:
            self.hand.open_all()

    def clear_errors(self) -> None:
        if self.hand is not None:
            self.hand.clear_errors()
        if self.link is not None:
            self.link.errors, self.link.last_error = 0, ""

    def run_routine(
        self,
        name: str,
        routine: Callable[[InspireHand], object],
        on_done: Callable[[Exception | None], None] = lambda exc: None,
    ) -> None:
        """Run a blocking hardware routine (e.g. finger test) on its own thread."""
        if self.hand is None or self.busy or self.policy is not None:
            return
        self.set_teleop(False)
        self.busy = name
        hand = self.hand

        def target() -> None:
            error: Exception | None = None
            try:
                routine(hand)
            except Exception as exc:  # reported to the UI, not raised on a daemon thread
                error = exc
            finally:
                self.busy = ""
                on_done(error)

        threading.Thread(target=target, daemon=True).start()

    def set_logging(self, path: Path | None) -> None:
        self.log_path = path
        if self.link is not None:
            self.link.log_to(path)

    # calibration ----------------------------------------------------------

    def _use_pinch_preset(self, calib: Calibration) -> None:
        """A recorded pinch always maps to the pinch-assist pose, never to an older one."""
        if calib.pinch is not None:
            pose = self.pinch.config.robot_pose()
            calib.pinch_robot_angles, calib.pinch_angles = pose, pose[4:]

    def start_calibration_pose(self, pose: str) -> None:
        if pose not in CALIBRATION_POSES:
            raise ValueError(pose)
        with self._lock:
            self._calib_pose, self._calib_buffer = pose, []

    def calibration_ready(self) -> bool:
        return REQUIRED_CALIBRATION_POSES <= set(self._calib_results)

    def recorded_poses(self) -> list[str]:
        return list(self._calib_results)

    def recorded_features(self, pose: str) -> list[float] | None:
        return self._calib_results.get(pose)

    def discard_calibration_pose(self, pose: str | None = None) -> None:
        """Forget one recorded pose (or all with None) and stop any recording in progress."""
        with self._lock:
            self._calib_pose, self._calib_buffer = "", []
            if pose is None:
                self._calib_results = {}
            else:
                self._calib_results.pop(pose, None)

    def save_calibration(self) -> list[str]:
        """Save the recorded poses; returns actuators that kept their previous calibration
        because open and fist were too similar (a tiny range would amplify tracking noise)."""
        new_open, new_closed = self._calib_results["open"], self._calib_results["closed"]
        calib = Calibration(open=list(self.calibration.open), closed=list(self.calibration.closed))
        rejected = []
        for i, finger in enumerate(FINGERS):
            span = abs(new_closed[i] - new_open[i])
            if span < MIN_CALIBRATION_RANGE and finger != "thumb_rotate":
                rejected.append(finger)
            else:
                calib.open[i], calib.closed[i] = new_open[i], new_closed[i]
        if OPTIONAL_CALIBRATION_POSE in self._calib_results:
            calib.pinch = list(self._calib_results[OPTIONAL_CALIBRATION_POSE])
            self._use_pinch_preset(calib)
        if "thumb_out" in self._calib_results:
            calib.open[THUMB_ROTATE_INDEX] = self._calib_results["thumb_out"][THUMB_ROTATE_INDEX]
        if "thumb_in" in self._calib_results:
            calib.closed[THUMB_ROTATE_INDEX] = self._calib_results["thumb_in"][THUMB_ROTATE_INDEX]
        if {"thumb_out", "thumb_in"} & set(self._calib_results):
            if abs(calib.closed[THUMB_ROTATE_INDEX] - calib.open[THUMB_ROTATE_INDEX]) < (
                MIN_CALIBRATION_RANGE
            ):
                calib.open[THUMB_ROTATE_INDEX] = self.calibration.open[THUMB_ROTATE_INDEX]
                calib.closed[THUMB_ROTATE_INDEX] = self.calibration.closed[THUMB_ROTATE_INDEX]
                if "thumb_rotate" not in rejected:
                    rejected.append("thumb_rotate")
        calib.save(self.calibration_path)
        self.calibration, self.calibrated = calib, True
        self._calib_results = {}
        return rejected

    # loop -----------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def _loop(self) -> None:
        seq, fps, last_t = 0, 0.0, time.monotonic()
        while self._running:
            self._check_link()
            self._check_policy()
            camera, tracker = self.camera, self.tracker
            frame, obs = None, None
            if camera is not None and tracker is not None:
                try:
                    frame, capture_t, seq = camera.read(seq, timeout=0.5)
                except TimeoutError:
                    continue
                frame = cv2.flip(frame, 1)
                obs = pick_hand(tracker.detect(frame, capture_t), self.which_hand)
                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3)
                last_t = now
                if obs is not None:
                    draw_hand(frame, obs)
                    self._process(obs, capture_t, frame.shape[1] / frame.shape[0])
                else:
                    self.filter.reset()
                    self.pinch.hand_lost()
                    self._pinch_gap = float("nan")
            else:
                fps = 0.0
                time.sleep(0.03)
            self._read_scene()
            self._publish(frame, obs, fps)

    def _read_scene(self) -> None:
        camera = self.scene_camera
        if camera is None:
            return
        try:
            self._scene_frame, _, self._scene_seq = camera.read(self._scene_seq, timeout=0)
        except TimeoutError:
            pass

    def _process(self, obs: HandObservation, capture_t: float, aspect: float = 4 / 3) -> None:
        feats = features(obs.world, obs.handedness)
        with self._lock:
            if self._calib_pose:
                self._calib_buffer.append(feats)
                if len(self._calib_buffer) >= CALIBRATION_SAMPLES:
                    median = np.median(np.array(self._calib_buffer), axis=0)
                    self._calib_results[self._calib_pose] = median.round(4).tolist()
                    self._calib_pose, self._calib_buffer = "", []
        raw = self.calibration.to_angles(feats)
        smoothed = np.clip(self.filter(raw, capture_t), 0, 1000)
        recorder = self.recorder
        if recorder is not None:
            recorder.add("raw", capture_t, np.clip(raw, 0, 1000))
            recorder.add("smoothed", capture_t, smoothed)
        pinch = measure(obs.world, obs.image, aspect)
        self._pinch_gap = pinch.gap
        pinching = is_pinch(pinch, self.pinch.config, self.pinch.phase != PinchAssist.IDLE)
        link = self.link
        actual = link.actual if link is not None else np.full(NUM_DOF, np.nan)
        self._target = self.pinch.update(pinching, smoothed, actual, time.monotonic())
        if link is not None and self.teleop_on:
            link.submit(self._target, capture_t)

    def _publish(self, frame: np.ndarray | None, obs: HandObservation | None, fps: float) -> None:
        link = self.link
        snap = Snapshot(
            frame=frame,
            camera_on=self.camera is not None,
            hand_detected=obs is not None,
            handedness=obs.handedness if obs else "",
            connected=self.hand is not None,
            connection_lost=self.connection_lost,
            mock=self.mock,
            twin=self.twin,
            teleop_on=self.teleop_on,
            busy=self.busy,
            target=None if self._target is None else self._target.copy(),
            fps=fps,
            calibrated=self.calibrated,
            calibrating=self._calib_pose,
            calib_progress=len(self._calib_buffer),
            logging_to=str(self.log_path) if self.log_path else "",
            pinch_phase=self.pinch.phase,
            pinch_gap=self._pinch_gap,
            scene_frame=self._scene_frame,
            scene_on=self.scene_camera is not None,
        )
        episode = self.episode
        if episode is not None:
            snap.recording = str(episode.folder)
            snap.episode_frames, snap.episode_seconds = episode.frames, episode.seconds
            snap.recording_error = episode.error
        policy = self.policy
        if policy is not None:
            snap.policy = "running" if policy.ready else "loading"
            snap.policy_steps, snap.policy_ms = policy.steps, policy.inference_ms
            if link is not None and policy.ready:
                peak = np.nan_to_num(link.forces[:4]).max(initial=0.0)
                self._trial_peak = max(self._trial_peak, float(peak))
            else:
                self._start_trial()
            snap.trial_seconds = time.monotonic() - self._trial_start
            snap.trial_peak = self._trial_peak
        if link is not None:
            snap.actual, snap.forces = link.actual.copy(), link.forces.copy()
            snap.contact, snap.grasping = link.grasp.contact.copy(), link.grasp.grasping
            snap.held = ~np.isnan(self.grip.hold)
            snap.predicted, snap.lagging = link.predicted.copy(), link.lag.lagging.copy()
            snap.shadow_model = link.shadow.model if link.shadow is not None else ""
            snap.write_ms, snap.pipeline_ms = link.write_ms, link.pipeline_ms
            snap.bus_errors, snap.last_error = link.errors, link.last_error
        with self._lock:
            self._snapshot = snap

    def close(self) -> None:
        self._running = False
        self._worker.join(timeout=1.0)
        self.stop_policy()
        self.disconnect()
        self.stop_camera()
        self.stop_scene_camera()
        if self.tracker is not None:
            self.tracker.close()
