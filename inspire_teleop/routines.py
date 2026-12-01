"""Hardware test routines shared by the CLI and the app."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .driver import FINGERS, NUM_DOF, InspireHand, ModbusError, describe_errors


def wait_settled(hand: InspireHand, timeout: float = 4.0, still_for: float = 0.25) -> float:
    """Poll until no actuator moves for `still_for` seconds; returns the elapsed time."""
    t0 = time.monotonic()
    last, still_since = hand.get_angles(), time.monotonic()
    while (now := time.monotonic()) - t0 < timeout:
        time.sleep(0.02)
        angles = hand.get_angles()
        if max(abs(a - b) for a, b in zip(angles, last, strict=True)) > 2:
            last, still_since = angles, now
        elif now - still_since >= still_for:
            break
    return time.monotonic() - t0


def finger_test(
    hand: InspireHand,
    depth: int = 400,
    report: Callable[[str], None] = print,
    should_stop: Callable[[], bool] = lambda: False,
) -> None:
    """Close each actuator in turn to `depth` and reopen it, reporting the measured angle."""
    hand.open_all()
    wait_settled(hand)
    for i, finger in enumerate(FINGERS):
        if should_stop():
            break
        angles = [1000] * NUM_DOF
        angles[i] = depth
        hand.set_angles(angles)
        elapsed = wait_settled(hand)
        report(
            f"{finger:13s} commanded {depth:4d} -> measured {hand.get_angles()[i]:4d} "
            f"(settled after {elapsed:.2f} s)"
        )
        hand.open_all()
        wait_settled(hand)


@dataclass
class ForceCalibration:
    before: list[int]  # force readings with the hand open, before zeroing
    after: list[int]
    seconds: float

    def summary(self) -> str:
        rows = [f"{'':14s}{'before':>8s}{'after':>8s}"]
        rows += [
            f"{finger:14s}{b:8d}{a:8d}"
            for finger, b, a in zip(FINGERS, self.before, self.after, strict=True)
        ]
        return "\n".join([f"Force sensors zeroed in {self.seconds:.1f} s (grams):", *rows])


def force_calibration(
    hand: InspireHand,
    report: Callable[[str], None] = print,
    timeout: float = 30.0,
    back_for: float = 1.0,
) -> ForceCalibration:
    """Zero the force sensors with the hand's own routine and wait until it has finished.

    The hand moves by itself during the routine, so it is done once the actuators have left
    the open pose and have been back within 50 units of it for `back_for` seconds. Near the end
    the hand does not answer for about 0.5 s (timeouts and a corrupt frame), which is skipped.
    """
    hand.open_all()
    wait_settled(hand)
    before, start = hand.get_forces(), hand.get_angles()
    report("Zeroing force sensors: the hand moves by itself for about 15 s. Keep it clear.")
    hand.start_force_calibration()
    t0 = time.monotonic()
    moved, back_since = False, None
    while (now := time.monotonic()) - t0 < timeout:
        time.sleep(0.05)
        try:
            angles = hand.get_angles()
        except ModbusError:
            back_since = None
            continue
        away = max(abs(a - b) for a, b in zip(angles, start, strict=True)) > 50
        moved = moved or away
        if away or not moved:
            back_since = None
        elif back_since is None:
            back_since = now
        elif now - back_since >= back_for:
            break
    else:
        raise RuntimeError(f"force calibration did not finish within {timeout:.0f} s")
    result = ForceCalibration(before, hand.get_forces(), back_since - t0)
    report(result.summary())
    return result


def hand_check(hand: InspireHand, report: Callable[[str], None] = print) -> list[int]:
    """Clear error flags, move each actuator in turn, zero the force sensors.

    Returns the error codes read at the end; the palm must be open with nothing in it.
    """
    hand.clear_errors()
    report("1/2  Fingers one by one: each closes to 400 and reopens. Check order and direction.")
    finger_test(hand, 400, report=report)
    report("2/2  Force sensors")
    force_calibration(hand, report=report)
    errors = hand.get_errors()
    bad = [f"{f}: {describe_errors(e)}" for f, e in zip(FINGERS, errors, strict=True) if e]
    report("Error flags: " + ("; ".join(bad) if bad else "none"))
    return errors


@dataclass
class StepResult:
    start: int
    target: int
    samples: list[tuple[float, int]]  # (seconds since command, measured angle)

    def _first_time(self, fraction: float) -> float | None:
        span = self.target - self.start
        for t, a in self.samples:
            if span and (a - self.start) / span >= fraction:
                return t
        return None

    @property
    def dead_time(self) -> float | None:
        """Time until the first measurable motion (5 units), independent of speed."""
        for t, a in self.samples:
            if abs(a - self.start) >= 5:
                return t
        return None

    @property
    def rise_time(self) -> float | None:
        t10, t90 = self._first_time(0.1), self._first_time(0.9)
        return t90 - t10 if t10 is not None and t90 is not None else None

    @property
    def poll_hz(self) -> float:
        return len(self.samples) / self.samples[-1][0] if self.samples else 0.0

    def summary(self) -> str:
        def ms(v: float | None) -> str:
            return f"{v * 1000:6.1f} ms" if v is not None else "   n/a"

        final = self.samples[-1][1] if self.samples else -1
        return (
            f"step {self.start:4d} -> {self.target:4d}: dead time {ms(self.dead_time)}, "
            f"10-90% rise {ms(self.rise_time)}, final {final:4d}, polling {self.poll_hz:.0f} Hz"
        )


def step_response(
    hand: InspireHand,
    finger: str,
    low: int = 200,
    duration: float = 1.5,
    still_for: float | None = None,
) -> list[StepResult]:
    """Close one actuator to `low` and reopen it, sampling the measured angle at full speed.

    Each step samples for `duration` seconds. With `still_for`, a step ends early once the
    actuator has moved and then held still that long, so slow speeds can use a long timeout.
    """
    i = FINGERS.index(finger)
    hand.open_all()
    wait_settled(hand)
    results = []
    for target in (low, 1000):
        angles = [1000] * NUM_DOF
        angles[i] = target
        start = hand.get_angles()[i]
        samples: list[tuple[float, int]] = []
        moved, last_change, ref = False, 0.0, start
        t0 = time.monotonic()
        hand.set_angles(angles)
        while (t := time.monotonic() - t0) < duration:
            angle = hand.get_angles()[i]
            if abs(angle - ref) > 2:
                ref, last_change = angle, t
            moved = moved or abs(angle - start) > 0.02 * abs(target - start)
            samples.append((t, angle))
            if still_for is not None and moved and t - last_change >= still_for:
                break
        results.append(StepResult(start, target, samples))
    return results


SWEEP_SPEEDS = (300, 600, 1000)


@dataclass
class SweepRow:
    finger: str
    speed: int
    close: StepResult
    reopen: StepResult

    def summary(self) -> str:
        def ms(v: float | None) -> str:
            return f"{v * 1000:5.0f}" if v is not None else "  n/a"

        c, o = self.close, self.reopen
        return (
            f"{self.finger:12s} {self.speed:5d}  "
            f"{ms(c.dead_time)} {ms(c.rise_time)}   {ms(o.dead_time)} {ms(o.rise_time)}"
        )


SWEEP_HEADER = "actuator     speed  close dead/rise ms  open dead/rise ms"


def step_sweep(
    hand: InspireHand,
    fingers: Sequence[str] = FINGERS,
    speeds: Sequence[int] = SWEEP_SPEEDS,
    low: int = 200,
    timeout: float = 5.0,
    report: Callable[[str], None] = print,
    should_stop: Callable[[], bool] = lambda: False,
) -> list[SweepRow]:
    """Step-test each actuator at each speed: dead time and 10-90 % rise time, both ways."""
    rows: list[SweepRow] = []
    report(SWEEP_HEADER)
    for speed in speeds:
        hand.set_speeds(speed)
        for finger in fingers:
            if should_stop():
                return rows
            close, reopen = step_response(hand, finger, low, duration=timeout, still_for=0.3)
            rows.append(SweepRow(finger, speed, close, reopen))
            report(rows[-1].summary())
    return rows


def write_step_csv(path: Path, rows: Sequence[SweepRow]) -> int:
    """One line per sample: actuator, speed, step target, seconds since command, angle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["actuator", "speed", "target", "t_since_command", "angle"])
        for row in rows:
            for step in (row.close, row.reopen):
                w.writerows(
                    (row.finger, row.speed, step.target, f"{t:.4f}", a) for t, a in step.samples
                )
                count += len(step.samples)
    return count
