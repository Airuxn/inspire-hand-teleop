"""Teleoperate with the real hand and trace every frame of the pinch logic to a CSV.

    uv run python scripts/pinch_trace.py [--port /dev/ttyUSB0] [--seconds 40]

Press SPACE in the window to start recording; q stops early.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from inspire_teleop import session as session_mod
from inspire_teleop.driver import FINGERS
from inspire_teleop.session import TeleopSession

CONFIG = Path.home() / ".config" / "inspire-hand-teleop"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--seconds", type=float, default=40.0)
    args = ap.parse_args()

    rows: list[list] = []
    recording = {"on": False, "t0": 0.0}
    last_measure: dict = {}

    real_measure, real_is_pinch = session_mod.measure, session_mod.is_pinch

    def traced_measure(world, image, aspect):
        m = real_measure(world, image, aspect)
        last_measure["m"] = m
        return m

    def traced_is_pinch(m, cfg, active):
        ok = real_is_pinch(m, cfg, active)
        last_measure["checks"] = (
            m.gap < (cfg.exit_gap if active else cfg.enter_gap),
            m.index_reach > cfg.min_index_reach,
        )
        return ok

    session_mod.measure, session_mod.is_pinch = traced_measure, traced_is_pinch
    s = TeleopSession(CONFIG / "calibration.json")
    real_update = s.pinch.update

    def traced_update(pinching, target, actual, now):
        before = s.pinch.phase
        out = real_update(pinching, target, actual, now)
        if recording["on"]:
            m, checks = last_measure["m"], last_measure["checks"]
            rows.append(
                [now - recording["t0"], int(pinching), before, s.pinch.phase,
                 m.gap, m.index_reach, *map(int, checks),
                 *np.round(target), *np.round(out), *np.round(actual)]
            )  # fmt: skip
        return out

    s.pinch.update = traced_update  # type: ignore[method-assign]
    s.start_camera(0)
    s.connect(args.port)
    s.set_teleop(True)
    try:
        while True:
            snap = s.snapshot()
            if snap.frame is not None:
                frame = snap.frame.copy()
                if recording["on"]:
                    left = args.seconds - (time.monotonic() - recording["t0"])
                    label = f"REC {left:.0f}s  phase: {snap.pinch_phase or 'tracking'}"
                    if left <= 0:
                        break
                else:
                    label = "SPACE = start recording, q = quit"
                cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255) if recording["on"] else (255, 200, 0), 2)  # fmt: skip
                cv2.imshow("pinch trace", frame)
            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not recording["on"]:
                recording.update(on=True, t0=time.monotonic())
    finally:
        s.set_teleop(False)
        s.close()
        cv2.destroyAllWindows()

    out_dir = CONFIG / "measurements"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"pinch_trace_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    header = (
        ["t", "pinching", "phase_before", "phase", "gap", "reach", "gap_ok", "reach_ok"]
        + [f"in_{f}" for f in FINGERS] + [f"out_{f}" for f in FINGERS]
        + [f"actual_{f}" for f in FINGERS]
    )  # fmt: skip
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(path, len(rows), "frames")


if __name__ == "__main__":
    main()
