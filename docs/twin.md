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
