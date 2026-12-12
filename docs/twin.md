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
| twin, stall 0.4 N·m, can at (40, −15, 166) mm | 439, 432, 439, 447, 598, 465 | 745, 714, 633, 591, 947, 806 |

The stall torque and placement were searched to match the stop angles of the 500 recording
(RMSE 82 units with the final contact settings); the gram scale (2200 g per N·m) is the ratio
of its force sum to the twin's in that search.
In the 200 recording the thumb rotated in, so the can sat elsewhere, and index and middle stopped
with almost no force; that is not reproduced. With `FORCE_SET` 200 the hand kept the can after
the hand holding it let go. Photos of the free hand at 500 and 298 matched the twin's finger
poses. In the 100 demonstrations (teleoperation, `FORCE_SET` 500) the fingers closed further,
to 270–370, also in the first ten grasps, before the can was dented.

**Placement.** The straight thumb spans z 96–176 mm; rotating in, it sweeps the space in
front of the palm, so a can centred below 176 mm is always in its way. Rotating in against the
can pushes it 20–30 mm along its axis towards the little finger. A finger that has stopped at
the force limit does not follow: in the `FORCE_SET` 200 recording the index stopped at 646
with 205 g, its force fell to −16 g and it stayed at 646 for 7 s until the hand opened. In the
twin those grasps lose contact and the can drops when the holder lets go (a softer holder or
one that lets go over 0.3 s changed nothing in 200 episodes each).

With the thumb half in (rotate 500) while the can comes, then fully in and everything closed,
the outcome depends mostly on height and on the tilt about x (24 episodes per cell, held):

| Can height | Little end 10° up | 5° up | Level | Index end 5° up | 10° up |
|---|---|---|---|---|---|
| 168 mm | 1 | 2 | 13 | 20 | 24 |
| 172 mm | 3 | 10 | 19 | 22 | 24 |
| 176 mm | 12 | 16 | 23 | 24 | 24 |
| 180 mm | 4 | 19 | 24 | 24 | 24 |
| 184 mm | 9 | 23 | 24 | 23 | 24 |

So the thumb gets under the can best at 176–186 mm, tilted −5° to +10° about x.

**Pinch from the ready pose.** The RH56 grips between thumb and index finger; the other
fingers only add grip. Every handover follows the same order, enforced by the task whatever
the policy sends:

1. The hand waits in the ready pose: fingers and thumb bend fully open, thumb_rotate at 36,
   which puts the thumb pad under the index finger, 112 mm from the index pad (the can is
   53 mm across). Turning the thumb in while the can came swept it along the can's axis until
   the thumb tip pushed on the end face.
2. Nothing closes until the can lies in the palm (the holder's approach has ended). A policy
   asking to close from the first step keeps every finger at 991 or more until then.
3. Thumb and index close. Little, ring and middle stay open until both hold the can with the
   thumb under it (`pinched`); the scripted grip gets there a median 0.48 s after arrival.
4. The other fingers close for extra grip.

thumb_rotate stays at 36 throughout (`lock_rotate`); in a trial without the lock the policy
turned the thumb out to about 470. The thumb counts as under the can (`thumb_under`) when
most of its contact force is on the curved side (contact normal within 60° of the can's
radius) and it presses from the other side than the index finger. Force and angles alone
also passed a thumb tip pushing on the end face: in 85 of 86 held test handovers of the
first long run (0.15.0 task), which closed a median 0.32 s before the can arrived, 78 mm
short of it.

![Three handovers, a policy asking to close from the start: 0.15 s before arrival, at arrival, pinched, held](images/twin_pinch.png)

**Task.** `HandoverTask` samples per episode a wider range than the table above: the placement
(x 30–50, y −45 to 5, z 160–196 mm, tilted ±15° about x and ±20° about z), the approach
(50–120 mm in front, up to 50 mm to either side, 40–90 mm above, into the gap between the ready
thumb and the fingers), when the can arrives (0.3–0.6 s) and is released (1.2–1.8 s), the stall
torque and gram scale (±30 %) and the can's friction (0.5–1.0, not measured). From 20 mm below
to 60 mm above, the can hit the ready thumb in 45 of 130 handovers; from 40–90 mm above, in 19.
A handover is used only when nothing on the ready hand touches the can before it arrives and
one of three scripted pinch grips holds it (`feasible`: steps 1–4 above at speed 1000, 300 or
600): 88 of 130 evaluation handovers on the CPU twin.

The policy sees 34 values at 30 Hz: what the hand reports (angles, forces, its last targets),
and what the simulation knows about the can (its position relative to the palm, axis and
velocity, each finger pad's distance to it, whether it has been released, the time). A grasp
needs the thumb under the can, bent (below 900) and rotated in (below 400), the index finger
and at least one other finger, each above 150 g. With the pinch first, the little finger
often stays clear of a can the index already holds: requiring all four fingers, the
scripted grip held 76 of 130 handovers, against 88 now. Reward per step once the can has
arrived: 0.2 × how close the pads are to the can, 0.6 × the share of the eight grasp parts
met; +1 while the released can stays within 30 mm in a grasp, −0.2 per 1000 g of
bending-actuator force, −0.5 × the squared target change (per 1000), −50 for a drop.

```bash
uv run scripts/train_handover.py --steps 5000000   # PPO (Stable-Baselines3), 16 CPU simulations
```

On the CPU (850 steps/s), with the 0.15.0 task, PPO did not learn the full grasp: after
5 million steps it held the can in 0 of 93 evaluation handovers.

## Training on the GPU

`inspire_teleop/twin/batch.py` runs the same handover in thousands of worlds at once with
MuJoCo Warp on the graphics card: the same model, and the motor model, holder, stall latch and
contact force readings rewritten in torch. Measured on an RTX 4070 Laptop (8 GB):

- **Timestep.** MuJoCo Warp at 2048 worlds, fingers closed on the can: 1650 control steps/s at
  1 ms, 3440 at 2 ms, 6230 at 4 ms. On the CPU twin, 2 ms changes the can-close stop angles by at
  most 1 unit and the scripted grip holds 270 of 400 feasible handovers (1 ms: 273); 4 ms moves
  the stop angles by up to 150 units. The GPU twin uses 2 ms.
- **Noslip** stays on: without it the scripted grip holds 35 of 400 instead of 270.
- **Holder.** Its turning spring was scaled by the can's largest inertia; about the can's own
  axis (5 times less inertia) that is unstable at 2 ms (k_d·dt/I = 2.6) and the can spun in the
  holder. The spring and damping now follow the inertia about each axis (`HOLD_TURN_RATE`), on
  the CPU twin as well.
- **Same results.** Can axis and pad distances agree to 0.01 mm. Closing on the can gives the
  same stop angles as the CPU twin at 2 ms and forces within 1 %. The scripted grip holds 284 of
  400 feasible handovers on the GPU and 270 on the CPU; 40 handovers differ, against 12 between
  two GPU runs (float32 and atomic sums make the GPU runs not bit-identical).

`inspire_teleop/twin/batch_task.py` is the training task on top of it. The policy sees the same
34 values as `HandoverTask`, so a policy trained on the GPU is evaluated on the CPU twin too.
What the trainer adds:

- **Target grasp per handover.** A GPU pass of the three scripted pinch grips decides which
  handovers can be held (2427 of 4000 for training, 87 of 130 for evaluation; the CPU and GPU
  twins agree on 123 of the 130) and records the finger angles of the grip that held each one. After arrival the policy earns 0.4 × how close each
  bending actuator is to that angle, counted only while it presses on the can; how and when it
  gets there is its own choice.
- **Force penalty above 1000 g per actuator only.** On the whole grip it cost the scripted grip
  48 per episode against 34 for holding the can, and the policy stopped its fingers at the can
  without force. Episode return of fixed behaviours with the 0.15.0 reward (256 handovers):
  open hand −50, fingers at the target angles without pressing −18, squeezing with the thumb out
  −28, everything closed at once −27, the scripted grip 86.
- **Asymmetric critic.** The value function also sees the arrival and release times, the
  randomised physics, the target grasp, the holder's target and the can's spin; the policy does
  not.
- **Normalisation.** Running mean and variance of both observations, rewards divided by the
  running standard deviation of the return.
- **Curriculum.** For the first 30 % of training the holder lets go gradually (its pull after
  release goes from full to none) and the drop penalty grows from 0 to its full value. With the
  holder's full pull an open hand drops the can in 0 of 256 handovers, without it in 256.

```bash
uv run inspire_teleop/learning/train_grasp.py --steps 100000000  # 2048 worlds, ~13 h on the RTX 4070 Laptop
uv run inspire_teleop/learning/train_grasp.py --evaluate <run>/policy.pt
uv run inspire_teleop/learning/train_grasp.py --watch <run>/policy.pt     # MuJoCo viewer
```

The app's step 9 (*Train in simulation · reinforcement learning*) runs the same training with
the computer kept awake, shows each test result as it comes in, and plays a finished run in the
viewer. Runs are written to `~/.local/share/inspire-hand-teleop/rl/grasp_<time>/`.

PPO is written in the script (clipped objective, GAE, adaptive step size on the KL divergence).
With the pinch from the ready pose, a 5-million-step run (28 iterations, 3330–3570 steps/s,
25 minutes) held the can in 90 % of the 87 evaluation handovers at 0.7 million steps and
95–98 % from 1.5 million on, with no drops after 1.5 million; at the end it holds 83 of 87
on the GPU twin and 80 of 87 on the CPU twin, dropping none. With the 0.15.0 task, a
5-million-step run held 19 %, and a long run stopped at 83 million steps held 88 % of 103
handovers, with the thumb on the can's end face in 85 of its 86 holds.

The policy sees where the can is, which only the simulation knows, so it does not run on the
physical hand. A policy for the hand has to work from the hand's own readings and a signal
that the can is in the palm.

A system suspend while the GPU is in use ended in a GPU fault that needed a reboot (NVIDIA Xid
31, twice); start long runs with `systemd-inhibit --what=sleep:idle:handle-lid-switch`.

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
