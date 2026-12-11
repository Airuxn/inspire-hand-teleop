# Digital twin

A MuJoCo model of the right RH56 whose actuators are fitted to the measured step responses of
the physical hand (system identification), then checked against teleoperation recordings that
were not used for fitting.

![MuJoCo twin: open hand, pinch and fist](images/twin.png)

## Running it

```bash
uv sync --extra sim                                   # adds mujoco
uv run --extra sim inspire-teleop app                 # app with the 3D view
uv run --extra sim python scripts/view_twin.py        # replay a teleop recording in the viewer
```

In the app, a 3D view next to the camera poses the model from the measured angles (of the
real hand, or of the twin with *Simulated hand*). It renders offscreen with
`MUJOCO_GL=egl`; set `MUJOCO_GL` yourself to use another backend. *Simulated hand* and
`inspire-teleop run --mock` use `TwinSerial`, an emulated serial port whose actuators are the
twin, while registers, force zeroing and simulated objects stay as in the constant-rate
simulator.

![The app with the 3D twin next to the camera](images/app_twin.png)

```python
from inspire_teleop.twin.mujoco_twin import DigitalTwin

twin = DigitalTwin()  # starts open, angles in hand units (0..1000)
twin.command([200, 200, 200, 200, 1000, 1000], speeds=1000)
twin.step(0.5)  # seconds
twin.angles  # little, ring, middle, index, thumb_bend, thumb_rotate
```

The model file `inspire_teleop/twin/model/rh56_right.xml` also opens in MuJoCo's standalone
`simulate` viewer.

## Model

`scripts/build_twin_model.py` converts the RH56DFX URDF description by Omkar Chandrakant
Kshirsagar ([rh56dfx_description](https://github.com/ookkshirsagar/rh56dfx_description), MIT,
commit `ce567a7`) for the right hand:

- **Meshes:** the collision meshes (5.9 MB) serve for display and contact; the 20 MB visual
  meshes are not included. The MIT license is in `inspire_teleop/twin/model/LICENSE`.
- **Joints:** the wrist joints of the description are fixed, because this RH56 has no wrist.
  Each actuator drives one joint: thumb_rotate `thumb_1`, thumb_bend `thumb_2`, the fingers
  `<finger>_1`. The coupled joints follow through equality constraints with the URDF's mimic
  factors (finger tip `1.1169 · q − 0.15`, thumb `1.1425` and `0.7508`).
- **Units:** hand unit 1000 is joint angle 0 (open), unit 0 the joint's upper limit (closed).
  The open and closed poses were checked in renders: at thumb_rotate 1000 the thumb lies beside
  the palm, as on the real hand.
- **Contact:** MuJoCo collides convex hulls, and the palm's hull encloses the finger bases, so
  hand parts do not collide with each other, except thumb against index and middle finger
  (below). Objects collide with every part.
- **Actuators:** a position servo per driven joint (kp 20, critically damped) follows the
  reference angle of the fitted actuator model at 1 kHz.

## Actuator model and fit

Each actuator (`inspire_teleop/twin/motor.py`) starts reacting a dead time after a command,
accelerates with a first-order lag to `min(gain · speed, v_max)` units/s (separate values
for closing and opening), brakes proportionally in the last units, and settles at the target
plus a measured end offset. The step data showed that velocity grows linearly with the speed
register and then saturates ([step response](hardware.md#step-response)), hence the
`min(gain · speed, v_max)` form.

`scripts/fit_twin.py` fits the nine parameters per actuator together on its six steps (speeds
300, 600 and 1000, closing and opening) from
[`data/step_response_2026-11-30.csv`](data/step_response_2026-11-30.csv), minimising the
angle error at the measured sample times (Powell, then Nelder–Mead). Result
([`params.json`](../inspire_teleop/twin/params.json)):

| Actuator | Dead time | Accel. lag | Gain close / open | v_max close / open (units/s) | End offset close / open | Fit RMSE |
|---|---|---|---|---|---|---|
| little | 50 ms | 17 ms | 2.89 / 2.78 | 2213 / 2347 | +2 / −8 | 14 |
| ring | 43 ms | 25 ms | 2.93 / 2.73 | 2372 / — | −1 / −5 | 15 |
| middle | 43 ms | 27 ms | 2.97 / 2.74 | 2457 / — | 0 / −8 | 15 |
| index | 42 ms | 18 ms | 2.90 / 2.73 | 2417 / 2440 | 0 / −7 | 14 |
| thumb_bend | 18 ms | 14 ms | 2.24 / 2.80 | 1484 / 1853 | −17 / 0 | 30 |
| thumb_rotate | 13 ms | 19 ms | 2.66 / 2.75 | 1740 / 1867 | −17 / −13 | 9 |

RMSE in hand units (0–1000). "—": no saturation up to speed 1000 (the fitted v_max lies
above `gain · 1000`). The dead time here is until the motor starts to accelerate; the
dead time in the hardware notes is until 5 units of motion, which includes part of the lag.
Every opening step ends at the 1000 stop, so the opening end offset is limited to ≤ 0.

## Sim vs real

`scripts/twin_vs_real.py` replays both data sets through the MuJoCo twin (MuJoCo 4.0.1 and 4.1.0 give the same numbers).

**Step responses** (the fitted data; one actuator moves, the others stay open, as in the
measurement): RMSE 15, 16, 16, 14, 30 and 11 units for little, ring, middle, index,
thumb_bend and thumb_rotate.

![Step response: real hand vs MuJoCo twin](images/twin_steps.png)

**Teleoperation** (validation, not used for fitting): the two camera-to-motion latency
recordings ([`latency_2026-11-30_15fps.csv`](data/latency_2026-11-30_15fps.csv),
[`latency_2026-11-30_30fps.csv`](data/latency_2026-11-30_30fps.csv), 10 s each, speed 1000).
Every command the app wrote is replayed at its timestamp, and the twin's angles are compared
with the measured ones. Two simpler models for reference: the constant-rate simulator of
`--mock` (no dead time, 1250 units/s), and an instant follower (angle = last command).

| Model | 15 fps recording | 30 fps recording |
|---|---|---|
| MuJoCo twin | **38.6** | **40.4** |
| constant-rate simulator | 89.7 | 106.2 |
| instant follower | 188.5 | 228.6 |

Mean RMSE over the six actuators, in hand units. Per actuator for the twin (15 / 30 fps):
little 25 / 27, ring 23 / 30, middle 52 / 36, index 24 / 38, thumb_bend 82 / 55,
thumb_rotate 25 / 56.

![Teleoperation replay: command, real hand, twin and constant-rate simulator](images/twin_teleop.png)

## Predicted versus measured in the app

During teleoperation the hand link sends every command it writes to the hand to a shadow
hand as well (`inspire_teleop/shadow.py`), and compares the prediction with each angle
reading. The shadow is the MuJoCo twin when the `sim` extra is installed and the fitted
actuator model alone otherwise; *Simulated hand* without MuJoCo is shadowed by its own
constant-rate model. It starts from the measured pose whenever teleoperation starts.

An actuator is *behind the prediction* when it stays further from its target than the
prediction does, `|measured − target| − |predicted − target| > 150` units, for at least
0.3 s. The timer keeps running while that gap stays above 75 units, and the flag clears below
75. The CSV log has `predicted_<actuator>` and `lagging_<actuator>` columns.

The threshold was chosen by replaying the recordings in `data/` through the shadow and the
detector, trying 60–150 units and 0.1–0.3 s:

| Recording | MuJoCo twin | Actuator model alone |
|---|---|---|
| Teleoperation, 15 fps (10 s, no object) | 1 thumb_bend reading flagged, at 9.98 s | thumb_bend flagged for 21 readings around 7.5 s |
| Teleoperation, 30 fps (10 s, no object) | nothing flagged | index and thumb_bend flagged for 12 readings in the fist with the thumb on the index, 6.6 s |
| Closing on a deodorant bottle (speed 300) | all four fingers flagged, from 1.32 s after the closing command until the opening command | same |

Lower thresholds or shorter times flag free motion more often: with the twin, 60 units for
0.1 s flags 1.4–1.5 s of each teleoperation recording. The fingers rest on the bottle 273–318
units short of the closed pose the twin predicts, so the margin to the threshold is large.
The bottle recording does not contain the thumb_rotate command, so only the four fingers are
scored on it. Not covered by these recordings: teleoperation below speed 1000, objects held
during teleoperation, and gentle grip. Gentle grip holds a finger's target at the angle where
the force limit was reached, and the shadow receives that held target; with a simulated
object under the index (constant-rate simulator and MuJoCo twin) the finger stops, the
prediction follows it and nothing is flagged. This has not been tried on the physical hand.

`tests/test_shadow.py` replays the same recordings, so a change to the twin or the detector
that breaks these results fails the tests.

## Where the twin differs from the hand

- **Thumb against fingers.** In the 30 fps recording at 6.0–6.9 s the hand made a fist with
  the thumb rotated in: the real index stayed at 193 and thumb_bend at 565 (mean over
  6.3–6.8 s) while both were commanded near 0, because the thumb hits the index finger. With
  thumb–finger contact the twin also stops, at index 115 and thumb_bend 499, and pushes
  thumb_rotate past its range (down to −58). Without the contact pairs the twin closes to
  index 19 and thumb_bend 155, and the validation RMSE is 51.3 / 49.9 instead of 38.6 / 40.4.
- **thumb_bend speed depends on its position.** At speed 300 it slows down while opening,
  at speed 1000 it speeds up near the end of closing. The model uses one velocity per
  direction, hence the higher RMSE of 30 on the steps.
- **The angle the hand reports** changes about every 18.6 ms
  ([step response](hardware.md#step-response)); the twin reports a continuous angle.
- **Forces** are not modelled yet: the real hand stops pushing at its force limit, the twin's
  servos do not.
- **MuJoCo version.** Free motion is identical on MuJoCo 3.3.7, 3.17.0, 4.0.1 and 4.1.0. The
  thumb–finger contact differs: in the fist pose above, thumb_bend stops at 153 on 3.3.7 and
  at 375–379 on 3.17.0, 4.0.1 and 4.1.0; the teleop validation RMSE on 3.3.7 is 44.9 / 46.7.

## Handing over a can

`inspire_teleop/twin/handover.py` adds an empty 250 ml can (134 × 53.3 mm, 10 g) to the twin,
lying across the palm as in the recorded demonstrations. The person handing it over is a spring
towards a target pose, capped at 3 N, plus the can's weight; it brings the can in and later
lets go. A rigid weld instead pinned the can while the thumb rotated into it, 12.6 mm deep.
Three changes to the twin make the grasp work:

- **Force sensor.** Each actuator reads the torque that the can's contacts put on its joint
  chain (mimic factors included), so free closing reads 0, as the real sensors read 13–40 g.
- **Stall at the force limit.** When that load passes the limit the actuator stops and holds
  its position until an opening command, as the real hand's readings stay constant while
  holding. Without this, a position servo pushes the can out of the holder.
- **Contact settings.** An elliptic friction cone, `impratio` 10 and 5 noslip iterations;
  with MuJoCo's defaults the closed hand let the can slide out in free fall. With these
  settings an open hand and a thumb alone still drop it. The can's contacts are stiffer than
  the default (`solref` 0.005 s): the deepest overlap with the hand in 20 handovers is 4.3 mm
  (median 2.0), against 8.0 mm with the default.

**Calibration.** On 2026-12-11 the hand closed on the can with `scripts/force_probe.py close
--thumb-rotate 36 --label can` (speed 300), the can held by hand:

| Recording | Stop angles (little … thumb rotate) | Forces (g) |
|---|---|---|
| `FORCE_SET` 500 | 404, 382, 400, 481, 667, 298 | 116, 838, 498, 64, 1383, 550 |
| `FORCE_SET` 200 | 435, 375, 554, 646, 750, 21 | 20, 493, −6, −16, 145, 95 |
| twin, stall 0.4 N·m, can at (40, −15, 166) mm | 440, 432, 438, 446, 591, 465 | 750, 710, 612, 547, 869, 787 |

The stall torque and placement were searched to match the stop angles of the 500 recording
(RMSE 82 units with the final contact settings); the gram scale (2200 g per N·m) is the ratio
of its force sum to the twin's in that search.
In the 200 recording the thumb rotated in, so the can sat elsewhere, and index and middle stopped
with almost no force; that is not reproduced. With `FORCE_SET` 200 the hand kept the can after
the hand holding it let go. Photos of the free hand at 500 and 298 matched the twin's finger
poses. In the 100 demonstrations (teleoperation, `FORCE_SET` 500) the fingers closed further,
to 270–370, also in the first ten grasps, before the can was dented.

**Placement.** The straight thumb spans z 96–176 mm; rotating in, it sweeps the space in
front of the palm, so a can centred below 176 mm is always in its way. With the order of the
demonstrations (thumb rotates in first, then everything closes) and the can at x 36,
y −30, z 168–174 mm, all five bending actuators read force (342–1391 g) and the can stays
after release.

**Task.** `HandoverTask` samples per episode the placement (x 34–42, y −35 to −5,
z 166–178 mm, tilted up to 10° two ways), the approach (60–100 mm in front, up to 30 mm to
either side and 40 mm above), when the can arrives (0.3–0.6 s) and is released (1.2–1.8 s),
the stall torque and gram scale (±30 %) and the can's friction (0.5–1.0, not measured). The
policy sees what the hand reports, angles and forces, plus its last targets, and sets the six
targets at 30 Hz. A grasp needs all four fingers and the bent thumb (below 900) above 150 g,
as in the demonstrations. In the twin, index and middle alone keep the can pressed against
the palm in 30 of 30 episodes; that is not compared with the real hand, and it does not count
as a grasp. Reward per step: +1 while the released can stays within 30 mm in a grasp, +0.1 per
grasp part in contact once the can has arrived, −0.2 per 1000 g of bending-actuator force,
−0.5 × the squared target change (per 1000), −50 for a drop.

```bash
uv run scripts/train_handover.py --steps 2000000   # PPO, 16 simulations on the CPU, ~24 min
```

PPO starts with a narrower action noise (standard deviation 0.37 instead of 1); with 1 the
policy held the can with noise and failed without it (100 % against 26 %). Every checkpoint is
evaluated without noise into `progress.json`. Without the contact term the policy found no full
grasp in 1.6 million steps and closed only the middle finger.

| 100 episodes without noise, 2 million steps | Held | Dropped | No grasp |
|---|---|---|---|
| PPO policy | 52 | 10 | 38 |
| Scripted grip (thumb in, then close everything) | 58 | 20 | 22 |

The policy closes all four fingers (429–448) and bends the thumb (697, demonstrations 638), but
leaves the thumb rotation at 627, where the demonstrations reach 36.

## Reproducing

```bash
git clone https://github.com/ookkshirsagar/rh56dfx_description /tmp/rh56dfx_description
uv run --extra sim --with xacro python scripts/build_twin_model.py /tmp/rh56dfx_description
uv run --extra sim --with scipy python scripts/fit_twin.py \
    docs/data/step_response_2026-11-30.csv inspire_teleop/twin/params.json      # ~4 min
uv run --extra sim --with matplotlib python scripts/twin_vs_real.py docs/images
uv run --extra sim --with matplotlib python scripts/view_twin.py --png docs/images/twin.png
```

The model in the repository was written with MuJoCo 3.3.7, so it loads in MuJoCo 3.3 and
newer (MuJoCo 4 adds attributes that 3.x rejects).
