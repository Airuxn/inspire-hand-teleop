"""Force sensor recordings for zero calibration and grasp detection.

    uv run python scripts/force_probe.py rest  [--seconds 10]
    uv run python scripts/force_probe.py zero  [--seconds 10]
    uv run python scripts/force_probe.py close [--target 0] [--force 500] [--label free]

rest:  hand stays as it is; samples angles, forces and status (read-only).
zero:  rest recording, then the hand's own force sensor calibration (register 1009, palm open,
       nothing touching), then a second rest recording.
close: opens the hand, closes all four fingers and thumb bend to --target, holds, reopens.
       Run once with nothing in the hand (--label free) and once around an object
       (--label object) to compare the forces.

Writes ~/.config/inspire-hand-teleop/measurements/force_<mode>_<time>.csv and prints
per-actuator statistics.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from inspire_teleop.driver import FINGERS, NUM_DOF, STATUS_NAMES, InspireHand, Reg, find_ch340_ports
from inspire_teleop.routines import wait_settled

HEADER = (
    ["t", "phase"]
    + [f"angle_{f}" for f in FINGERS]
    + [f"force_{f}" for f in FINGERS]
    + [f"status_{f}" for f in FINGERS]
)
THUMB_ROTATE = FINGERS.index("thumb_rotate")


def sample(hand: InspireHand, seconds: float, phase: str, t0: float, rows: list[list]) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        angles, forces, status = hand.get_angles(), hand.get_forces(), hand.get_statuses()
        rows.append([f"{time.monotonic() - t0:.4f}", phase, *angles, *forces, *status])


def stats(rows: list[list], phase: str) -> None:
    sel = [r for r in rows if r[1] == phase]
    if not sel:
        return
    data = np.array([r[2:] for r in sel], dtype=float)
    force = data[:, NUM_DOF : 2 * NUM_DOF]
    angle = data[:, :NUM_DOF]
    status = data[:, 2 * NUM_DOF :].astype(int)
    print(f"\n{phase}: {len(sel)} samples")
    print(f"{'':14s}{'angle':>7s}{'f median':>10s}{'f std':>8s}{'f min':>8s}{'f max':>8s}  status")
    for i, name in enumerate(FINGERS):
        codes, counts = np.unique(status[:, i], return_counts=True)
        top = STATUS_NAMES.get(int(codes[np.argmax(counts)]), "?")
        print(
            f"{name:14s}{np.median(angle[:, i]):7.0f}{np.median(force[:, i]):10.0f}"
            f"{np.std(force[:, i]):8.1f}{force[:, i].min():8.0f}{force[:, i].max():8.0f}  {top}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("rest", "zero", "close"))
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--target", type=int, default=0, help="close angle for fingers and thumb bend")
    ap.add_argument("--speed", type=int, default=300)
    ap.add_argument("--force", type=int, default=500)
    ap.add_argument("--thumb-rotate", type=int, default=1000, help="thumb rotation while closing")
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--label", default="free")
    ap.add_argument("--wait", type=float, default=8.0, help="countdown before closing on an object")
    args = ap.parse_args()

    port = args.port or (find_ch340_ports() or [None])[0]
    if port is None:
        raise SystemExit("no CH340 adapter found; pass --port")
    out_dir = Path.home() / ".config" / "inspire-hand-teleop" / "measurements"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.mode if args.mode != "close" else f"close_{args.label}"
    path = out_dir / f"force_{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    rows: list[list] = []
    phases: list[str] = []
    with InspireHand.open(port) as hand:
        t0 = time.monotonic()
        if args.mode == "rest":
            sample(hand, args.seconds, "rest", t0, rows)
            phases = ["rest"]
        elif args.mode == "zero":
            sample(hand, args.seconds, "before", t0, rows)
            print("force sensor calibration: palm open, nothing touching the fingers")
            hand.bus.write_register(Reg.FORCE_SENSOR_CALIB, 1)
            sample(hand, 5.0, "calibrating", t0, rows)
            sample(hand, args.seconds, "after", t0, rows)
            phases = ["before", "calibrating", "after"]
        else:
            hand.set_speeds(args.speed)
            hand.set_forces(args.force)
            hand.open_all()
            wait_settled(hand)
            sample(hand, 1.0, "open", t0, rows)
            if args.label != "free":
                for left in range(int(args.wait), 0, -1):
                    print(f"hold the object ({args.label}) in the hand: closing in {left} s")
                    time.sleep(1)
            target = [args.target] * NUM_DOF
            target[THUMB_ROTATE] = args.thumb_rotate
            hand.set_angles(target)
            sample(hand, 2.5, "closing", t0, rows)
            sample(hand, args.hold, "holding", t0, rows)
            hand.open_all()
            sample(hand, 2.0, "opening", t0, rows)
            phases = ["open", "closing", "holding", "opening"]

    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(path)
    for phase in phases:
        stats(rows, phase)


if __name__ == "__main__":
    main()
