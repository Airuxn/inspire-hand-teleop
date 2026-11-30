"""Guided calibration: one pose after another, recorded automatically and checked on the spot."""

from __future__ import annotations

from dataclasses import dataclass

from .driver import FINGERS
from .session import MIN_CALIBRATION_RANGE, Snapshot, TeleopSession

THUMB_ROTATE = FINGERS.index("thumb_rotate")


@dataclass(frozen=True)
class FlowStep:
    pose: str
    title: str
    instruction: str
    optional: bool = False


STEPS = (
    FlowStep(
        "open",
        "Open hand",
        "Palm to the camera, all fingers stretched and together, thumb flat along the index.",
    ),
    FlowStep(
        "closed",
        "Fist",
        "Curl all fingers tight into the palm, thumb folded across the fingers.",
    ),
    FlowStep(
        "thumb_out",
        "Thumb out",
        "Open hand, thumb stretched away from the palm like a hitchhiker.",
        optional=True,
    ),
    FlowStep(
        "thumb_in",
        "Thumb in",
        "Open hand, swing the thumb across the palm toward the little finger.",
        optional=True,
    ),
    FlowStep(
        "pinch",
        "Pinch",
        "Thumb tip on index tip (OK gesture), other fingers relaxed and open.",
        optional=True,
    ),
)


class CalibrationFlow:
    """State machine driven by `tick()`; the UI only shows `step`, `state` and `message`."""

    IDLE, READING, WAITING, COUNTDOWN, RECORDING, CHECK, DONE = (
        "idle",
        "reading",
        "waiting",
        "countdown",
        "recording",
        "check",
        "done",
    )

    def __init__(self, session: TeleopSession, read_s: float = 5.0, countdown_s: float = 3.0):
        self.session = session
        self.read_s = read_s
        self.countdown_s = countdown_s
        self.state = self.IDLE
        self.index = 0
        self.message = ""
        self.rejected: list[str] = []
        self._deadline: float | None = None

    @property
    def active(self) -> bool:
        return self.state not in (self.IDLE, self.DONE)

    @property
    def step(self) -> FlowStep:
        return STEPS[min(self.index, len(STEPS) - 1)]

    def start(self) -> None:
        self.session.discard_calibration_pose()
        self.index, self.rejected = 0, []
        self._enter_step()

    def cancel(self) -> None:
        self.session.discard_calibration_pose()
        self.state, self.message = self.IDLE, "Calibration cancelled; the previous one is kept."

    def redo(self) -> None:
        self.session.discard_calibration_pose(self.step.pose)
        self._enter_step()

    def back(self) -> None:
        self.session.discard_calibration_pose(self.step.pose)
        self.index = max(0, self.index - 1)
        self.session.discard_calibration_pose(self.step.pose)
        self._enter_step()

    def skip(self) -> None:
        if self.step.optional:
            self.session.discard_calibration_pose(self.step.pose)
            self._advance()

    def accept(self) -> None:
        """Keep a pose that failed the check and move on."""
        if self.state == self.CHECK:
            self._advance()

    def ready(self) -> None:
        """Skip the rest of the reading time."""
        if self.state == self.READING:
            self.state = self.WAITING

    def tick(self, snap: Snapshot, now: float) -> None:
        if self.state == self.READING:
            if self._deadline is None:
                self._deadline = now + self.read_s
            elif now >= self._deadline:
                self.state = self.WAITING
        if self.state == self.WAITING and snap.hand_detected:
            self.state, self._deadline = self.COUNTDOWN, now + self.countdown_s
        elif self.state == self.COUNTDOWN:
            if not snap.hand_detected:
                self.state = self.WAITING
            elif self._deadline is not None and now >= self._deadline:
                self.session.start_calibration_pose(self.step.pose)
                self.state = self.RECORDING
        elif self.state == self.RECORDING and self.step.pose in self.session.recorded_poses():
            problem = self._check(self.step.pose)
            if problem:
                self.state, self.message = self.CHECK, problem
            else:
                self._advance()

    def seconds_left(self, now: float) -> float:
        if self.state not in (self.READING, self.COUNTDOWN) or self._deadline is None:
            return self.read_s if self.state == self.READING else 0.0
        return max(0.0, self._deadline - now)

    def _enter_step(self) -> None:
        self.state, self.message, self._deadline = self.READING, "", None

    def _advance(self) -> None:
        self.index += 1
        if self.index < len(STEPS):
            self._enter_step()
        else:
            self._finish()

    def _finish(self) -> None:
        self.rejected = self.session.save_calibration()
        self.state = self.DONE
        if self.rejected:
            self.message = (
                "Saved. Kept the previous calibration for " + ", ".join(self.rejected) + "."
            )
        else:
            self.message = "Saved. Your hand is calibrated."

    def _check(self, pose: str) -> str:
        """A short reason if this pose is too close to its counterpart, else ''."""
        rec = self.session.recorded_features
        pairs = {"closed": ("open", range(THUMB_ROTATE)), "thumb_in": ("thumb_out", [THUMB_ROTATE])}
        if pose not in pairs or rec(pairs[pose][0]) is None:
            return ""
        other, actuators = pairs[pose]
        a, b = rec(other), rec(pose)
        assert a is not None and b is not None
        small = [
            FINGERS[i].replace("_", " ")
            for i in actuators
            if abs(b[i] - a[i]) < MIN_CALIBRATION_RANGE
        ]
        if not small:
            return ""
        return (
            f"{', '.join(small)} barely changed compared to '{other.replace('_', ' ')}'. "
            "Redo with a clearer pose, or keep it (those actuators keep their old calibration)."
        )
