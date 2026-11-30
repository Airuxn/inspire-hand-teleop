"""Labelled pinch recording: first hold a pinch, then make every other hand shape.

    uv run python scripts/pinch_probe.py [--seconds 20] [--camera 0]

Phase 1 frames are labelled pinch, phase 2 frames not-pinch. Writes
~/.config/inspire-hand-teleop/measurements/pinch_probe_<time>.csv and prints how the current
pinch checks score on both. The robot hand is not used.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from inspire_teleop.pinch import PinchConfig, is_pinch, measure
from inspire_teleop.tracking import Camera, HandTracker, draw_hand

WRIST, INDEX_MCP, PINKY_MCP = 0, 5, 17
HEADER = (
    ["t", "label", "hand", "gap", "reach", "palm_deg", "detected"]
    + [f"w{i}_{a}" for i in range(21) for a in "xyz"]
    + [f"i{i}_{a}" for i in range(21) for a in "xy"]
)
PHASES = (
    (1, "PINCH: hold it, slowly turn and tilt your hand in every direction"),
    (0, "NO PINCH: open, half closed, fist, pointing, thumb and index apart"),
)
PAUSE_S = 4.0


def palm_angle(world: np.ndarray) -> float:
    """Angle between the palm normal and the camera axis: 0 = palm facing the camera."""
    n = np.cross(world[INDEX_MCP] - world[WRIST], world[PINKY_MCP] - world[WRIST])
    n /= max(float(np.linalg.norm(n)), 1e-9)
    return float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    cfg = PinchConfig()
    cam, tracker = Camera(args.camera), HandTracker()
    out_dir = Path.home() / ".config" / "inspire-hand-teleop" / "measurements"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"pinch_probe_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    rows: list[list] = []
    seq, start = 0, time.monotonic()
    span = PAUSE_S + args.seconds
    try:
        while True:
            frame, t, seq = cam.read(seq)
            frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame, t)
            el = t - start
            k = int(el // span)
            if k >= len(PHASES):
                break
            label, text = PHASES[k]
            into = el - k * span
            recording = into >= PAUSE_S
            if hands:
                obs = max(hands, key=lambda h: h.score)
                draw_hand(frame, obs)
                m = measure(obs.world, obs.image, frame.shape[1] / frame.shape[0])
                det = is_pinch(m, cfg, False)
                row = [el, label, 1, m.gap, m.index_reach, palm_angle(obs.world)]
                row.append(int(det))
                row += [*obs.world.ravel(), *obs.image.ravel()]
            else:
                row = [el, label, 0, *[float("nan")] * 3, 0, *[float("nan")] * (63 + 42)]
            if recording:
                rows.append(row)
            status = f"{span - into:.0f}s" if recording else f"get ready {PAUSE_S - into:.0f}"
            colour = (0, 0, 255) if recording else (255, 200, 0)
            cv2.putText(frame, f"{k + 1}/2 {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        colour, 2)  # fmt: skip
            cv2.putText(frame, text, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1)  # fmt: skip
            cv2.imshow("pinch probe (q = stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()

    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    data = np.array(rows, dtype=float)
    print(path)
    for label, name in ((1, "pinch"), (0, "no pinch")):
        sel = data[:, 1] == label
        seen = sel & (data[:, 2] == 1)
        print(f"{name}: {sel.sum()} frames, hand lost {np.sum(sel & (data[:, 2] == 0))}, "
              f"detected as pinch {data[seen, 6].mean():.0%}")  # fmt: skip


if __name__ == "__main__":
    main()
