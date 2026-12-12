# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.16.0] - 2026-12-12

The can handover in the twin is now a pinch between thumb and index finger, in the order the
RH56 can grip. A 5-million-step GPU run holds 83 of 87 test handovers (95 %), and 80 of 87
(92 %) on the CPU twin, dropping none; with the 0.15.0 task the same length held 19 %. The
policy still sees where the can is, so it does not run on the physical hand.

### Removed

- The reward terms for closing early: the task now keeps the hand open instead.

### Changed

- Every handover starts in a ready pose: fingers and thumb bend open, thumb_rotate at 36, the
  thumb under the index finger. Until the can lies in the palm the hand stays in that pose
  whatever the policy sends; then thumb and index close, and little, ring and middle only
  once both hold the can. thumb_rotate stays at 36 throughout. The first long run closed a
  median 0.32 s before the can arrived and turned the thumb out.
- A held can needs the thumb under it, on the can's curved side and opposite the index
  finger (`thumb_under`), the index finger and at least one other finger. Force and angles
  alone counted a thumb tip pushing on the end face, as in 85 of 86 holds of the first long
  run. All four fingers are no longer required: with the pinch first the little finger often
  stays clear of the can (76 of 130 scripted handovers held instead of 88).
- The can comes in from 40–90 mm above instead of 20 mm below to 60 mm above, into the gap
  between the ready thumb and the fingers; from below it hit the thumb in 45 of 130
  handovers. A handover counts as feasible only if nothing touches the ready hand before the
  can arrives and one of three scripted pinch grips holds it: 88 of 130 test handovers on the
  CPU twin, 85 on the GPU twin, the two agreeing on 123.
- Reach and grasp rewards start when the can has arrived.

### Added

- `docs/twin.md` describes the pinch order, with renders of a policy asking to close from
  the start (`docs/images/twin_pinch.png`).
- Tests for the ready pose, the thumb rule, the enforced order and the locked thumb, on the
  CPU and GPU twins.
- Roadmap: RL grasping in simulation is done; running an RL grasp on the physical hand and
  fine-tuning and polishing the whole app are open.

## [0.15.0] - 2026-12-11

Reinforcement learning of the can grasp is work in progress: the GPU training below is in
place, a long run has not been done, and the roadmap item stays open.

### Added

- A can handover in the MuJoCo twin (`inspire_teleop/twin/handover.py`): an empty 250 ml can
  brought in by a compliant holder that lets go, contact-based force readings, fingers that
  stall at the force limit, and a reinforcement-learning task. The can comes in a wide range
  of positions, tilts and approaches, with randomised timing, stall torque, force scale and
  friction; only handovers that one of six scripted grips can hold are used. The policy sees
  the hand's readings and where the can is relative to the palm. A grasp counts only with all
  four fingers and the thumb on the can, the thumb bent and rotated in.
- `scripts/train_handover.py` trains a PPO policy on that task on the CPU, evaluates every
  checkpoint without action noise, and plays a policy in the MuJoCo viewer (`--watch`) or
  writes a GIF or MP4 (`--video`). On the CPU it did not learn the full grasp in 5 million
  steps.
- GPU training (`inspire_teleop/learning/train_grasp.py`, `inspire_teleop/twin/batch.py`,
  `batch_task.py`):
  the handover in 2048 parallel worlds with MuJoCo Warp, at 2100–3500 control steps per
  second on an RTX 4070 Laptop (the CPU: 850). Each handover has a target grasp, the finger
  angles in which a scripted grip held it; the critic also sees what the hand cannot (arrival
  and release times, randomised physics, the target grasp); observations and rewards are
  normalised; the holder lets go gradually early in training. In a 5-million-step run the
  policy went from 4% to 19% held on 103 held-out handovers, 18% on the CPU twin.
- `tests/test_batch.py` checks the GPU twin against the CPU twin (skipped without a CUDA
  device).
- App step 9, *Train in simulation · reinforcement learning*: trains the can handover on the
  GPU with the computer kept awake (`systemd-inhibit`), shows the progress and every test
  result as a curve, lists earlier runs with their best test score, and plays a run in the
  MuJoCo viewer (*Watch in the twin*, also `train_grasp.py --watch <policy>`). Steps 6–8 are
  labelled as imitation learning, with a heading above each group that says how the two
  differ.

### Fixed

- *Stop* in step 7 left the training running: it killed `uv run`, which cannot pass that on
  to the script. Stopping now ends the whole process tree.

- The holder's turning spring was scaled by the can's largest inertia, so the can spun about
  its own axis in the holder; at a 2 ms timestep that was unstable. Spring and damping now
  follow the inertia about each axis.

## [0.14.0] - 2026-12-11

### Added

- Step 8 in the app, Run a policy: pick a trained policy and press *Run policy*. The policy
  drives the hand from the scene camera; *Try: success* and *Try: failed* save each try to
  `evaluation.csv` in the training run's folder, with its duration and highest finger force,
  and the app shows the success rate. *Look again every* sets how many of ACT's planned
  actions run before it looks at the camera again (10 frames by default instead of 100).
  *Stop policy*, a disconnect, a lost connection, a stopped scene camera or a crashed policy
  ends the run and opens the hand. With the Red Bull policy, the simulated hand and a
  recorded episode as camera, it answered 29.7 frames per second, 9 ms per prediction.

### Changed

- Teleoperation, the hand tests and the *Open hand* button stop or wait for a running policy.
- The camera lists show each camera's name ("Integrated Camera (video2)") and only the
  devices that deliver images, not the metadata node every USB camera also has.
- The Train step's explanation no longer quotes this project's laptop (export minutes, steps
  per second on its graphics card); it says an NVIDIA graphics card is needed. The measured
  times stay in the README.

### Fixed

- After a reboot the app could swap the tracking and the scene camera: Linux numbers the
  cameras in the order it finds them, and the app always started with camera 0. The app now
  remembers both cameras by their stable name (`/dev/v4l/by-id`) in `settings.json` and
  picks them wherever they are numbered; `inspire-teleop app --camera N` still forces one.

## [0.13.0] - 2026-12-10

### Added

- Step 7 in the app, Train a policy: pick a task and the number of steps, press *Train*. The
  app exports the task's successful episodes to a LeRobot dataset in
  `~/.local/share/inspire-hand-teleop/datasets/` and trains an ACT policy on the GPU into
  `~/.local/share/inspire-hand-teleop/policies/`, with a progress bar, the loss curve and
  *Stop*; a failed step shows its last output in the app log. On an RTX 4070 laptop GPU,
  100 episodes exported in 6.6 minutes and ACT trained at about 7 steps per second using at
  most 3.2 GB of graphics memory.
- `inspire-teleop split <episode>` turns a recording with many grasps into one episode per
  grasp, found from the finger forces and cut halfway between grasps; the original moves to
  `split_originals/`. An 8-minute recording split into 100 episodes with one grasp each.
- `inspire-teleop export` and `inspire-teleop train` run the LeRobot export and
  `lerobot-train` in LeRobot's environment and pass all their arguments on.
- The export takes `--task` to export the episodes of one task.

### Changed

- The LeRobot export moved from `scripts/export_lerobot.py` into the package
  (`inspire_teleop/learning/`), next to the new training script, so the installed app finds
  them. Both declare `lerobot[training]==0.7.0` and share one environment.

### Fixed

- The LeRobot export in 0.12.0 did not start: the formatter had removed the parentheses
  from an `except` with several exception types, which only Python 3.14 accepts, and the
  script runs on Python 3.13. Ruff now treats the LeRobot scripts as Python 3.12 code, and a
  test parses them with the Python 3.12 grammar.

## [0.12.0] - 2026-12-10

### Added

- A *Folder…* button in the app's Record demonstrations step picks where episodes are
  saved. The choice is kept in `~/.config/inspire-hand-teleop/settings.json`, and
  `scripts/export_lerobot.py` reads from that folder by default. The folder cannot change
  while an episode records.

### Changed

- Demonstrations are saved in `~/.local/share/inspire-hand-teleop/demos/` by default (the
  XDG data folder, `$XDG_DATA_HOME` when set) instead of next to the calibration in
  `~/.config`. Episodes in the old folder are not moved automatically: move them to the new
  folder, or pick the old one with *Folder…*.

## [0.11.0] - 2026-12-10

### Added

- Demonstration recording in the app (step 6). A second camera films the robot hand and the
  object; each episode stores that video (`scene.avi`, MJPG, 30 fps) with per frame the
  measured angles and forces and the last targets sent to the hand (`frames.csv`), and the
  task, outcome and camera (`meta.json`), in `~/.config/inspire-hand-teleop/demos/`.
  Episodes are saved as success or failed, or discarded. A lost connection, a disconnect or
  a stopped scene camera saves the running episode as failed with the reason. The operator
  webcam is not saved. On the physical hand two episodes (16.5 s and 14.9 s) recorded at
  30.0 fps with no frame interval above 38 ms, and the video and `frames.csv` held the same
  number of frames.
- `scripts/export_lerobot.py` converts the successful episodes (all with
  `--include-failed`) to a LeRobot v3.0 dataset with `observation.images.scene`,
  `observation.state` (6 angles + 6 forces) and `action` (6 targets). It runs in its own
  Python 3.13 environment with `lerobot[dataset]==0.7.0`, declared in the script. Frames
  before the first command sent to the hand have no action and are left out. Both physical
  episodes exported and loaded back with `LeRobotDataset`; in a round trip with the
  simulated hand the state and action came back exactly.

### Changed

- While an episode records, the hand link reads angles and forces every cycle instead of
  every third one, so the state keeps up with the 30 fps camera.

## [0.10.0] - 2026-12-10

### Added

- Predicted versus measured per actuator during teleoperation. A shadow twin receives every
  command the hand link sends and predicts where each actuator should be: the MuJoCo twin
  when the `sim` extra is installed (thumb against index and middle finger included), else
  the fitted actuator model. Blue ticks in the app's bars and a dashed blue line in the
  history plot show the prediction. An actuator that stays more than 150 units behind it for
  0.3 s gets a red bar, and a status line names it (an object or another finger in the way).
  The `run` window shows the same. On the recordings in `docs/data` the twin flags one
  thumb-bend reading in 20 s of free teleoperation and all four fingers on a deodorant
  bottle; `docs/twin.md` has the threshold evaluation. On the physical hand, in six grasps
  of an empty Red Bull can, every finger that touched the can was flagged, 0.25–0.66 s after
  contact began (thumb bend 0.65–0.77 s), including fingers whose force stayed below the 150 g
  contact threshold. Known false flag: thumb rotate, for about 2 s, in a fist with the thumb
  bent fully closed, where the real thumb stops rotating earlier than the twin's.
- The CSV log has `predicted_<actuator>` and `lagging_<actuator>` columns.

### Changed

- The app logs every teleoperation session to its own CSV in
  `~/.config/inspire-hand-teleop/logs/` (`teleop_<date>_<time>.csv`), from start until pause,
  *Open hand*, a hardware routine, calibration, disconnect or a lost connection. The app log
  names each file. Logging is on by default; unticking *Log each teleoperation session to
  CSV* turns it off, and there is no file dialog anymore. Before, nothing was logged unless
  you ticked the box and picked a file. `inspire-teleop run --log` is unchanged.

## [0.9.2] - 2026-12-08

### Changed

- README screenshots regenerated from the current app, with the 3D twin view; README lists
  the `latency` command, the optional thumb poses of `calibrate`, Python 3.14 and the full
  project layout.
- Python 3.14 is required; 3.10 to 3.13 are no longer supported. uv downloads Python 3.14
  if it is missing, so installing works the same. Python 3.10 reached end of life in
  October 2026, and the newest NumPy and MuJoCo releases already dropped the older versions.
  Everyone now gets the same dependency versions, and CI tests the one version users run.
  `scripts/install_desktop.sh` asks uv for Python 3.14, because `uv tool install` otherwise
  uses its default Python. A launcher installed before 0.9.2 on an older Python stops
  starting after an update: run `scripts/install_desktop.sh` (with `--editable` if you used
  it) again.
- CI runs every Monday against the newest releases of all dependencies, so an upstream
  release that breaks the project shows up without a push. Dependabot opens a weekly pull
  request for new versions of the locked dependencies and the GitHub Actions.
- MediaPipe 1.3.0 (was 1.2.3), MuJoCo 4.1.0 (was 4.0.1) and `actions/cache` v6 in CI. The
  twin validation in `docs/twin.md` gives the same numbers on MuJoCo 4.1.0.

### Fixed

- A pulled USB cable or a power loss during teleoperation is now noticed. The hand link used
  to stop silently while the app kept showing *Connected* with frozen values, and
  *Disconnect* then raised an error. Now the hand holds its pose, the app logs the cause and
  shows *Connection lost*, and connecting again works. The `run` window shows *HAND
  DISCONNECTED*.
- A damaged `calibration.json` no longer stops the app from opening: it is moved to
  `calibration.json.broken`, the default calibration is used and the log says so. The
  calibration is written to a temporary file first and then swapped in, so a crash while
  saving cannot damage it.
- `inspire-teleop calibrate --help` names all optional poses (pinch, thumb in, thumb out).

## [0.9.1] - 2026-12-01

### Fixed

- The app no longer fails to open when the hand tracking model cannot be downloaded on the
  first run (no internet): the log explains what to do and the camera can be started again.
- The CSV log is line-buffered. On Python 3.14, whose default file buffer grew from 8 KB to
  128 KB, rows reached the file only every ~14 s and were lost on a crash.

### Changed

- CI also tests Python 3.14.

## [0.9.0] - 2026-12-01

### Added

- App: 3D view of the hand next to the camera, posed from the measured angles of the real or
  simulated hand; drag to rotate, scroll to zoom. Shown when the `sim` extra is installed,
  rendered offscreen with EGL.
- `TwinSerial`: emulated serial port whose actuators are the MuJoCo twin.

### Changed

- With the `sim` extra installed, *Simulated hand* in the app and `run --mock` use the
  MuJoCo twin (dead time, fitted speeds and end offsets, thumb blocked by closed fingers)
  instead of the constant-rate simulator. The status line reads *simulated hand (MuJoCo
  twin)*.
- `scripts/install_desktop.sh` installs the app with the `sim` extra.
- CI installs the Mesa EGL driver for the offscreen 3D rendering tests.

## [0.8.0] - 2026-12-01

### Added

- MuJoCo digital twin of the right RH56 (`inspire_teleop.twin`, optional extra `sim`). The
  model is converted from the MIT-licensed RH56DFX URDF description: collision meshes, wrist
  fixed, coupled finger joints as equality constraints, thumb–finger contact. Each actuator
  has a fitted model (dead time, acceleration lag, `min(gain · speed, v_max)` per direction,
  braking, end offset), fitted to the step responses of 2026-11-30: RMSE 9–15 units, 30 for
  thumb_bend. On the teleoperation recordings, which the fit did not use, the twin follows
  the hand with a mean RMSE of 38.6 / 40.4 units, against 89.7 / 106.2 for the constant-rate
  simulator. Details in `docs/twin.md`.
- Scripts: `build_twin_model.py` (URDF to MJCF), `fit_twin.py` (system identification),
  `twin_vs_real.py` (sim-vs-real plots and RMSE) and `view_twin.py` (viewer replay, renders).

### Changed

- CI installs the `sim` extra, so the twin is tested on Python 3.10, 3.12 and 3.13.
- README: new app screenshot, current status and measurements, grasp detection and gentle
  grip under *How it works*, updated test overview, digital twin.

### Fixed

- The legend above the actuator bars was cut off at the default window size; it is shorter
  now, and the bars have a tooltip that explains the colours.

## [0.7.0] - 2026-12-01

### Added

- *Gentle grip* option under *Teleoperate*, with a limit in grams (50–1000, default 300): a
  finger stops closing once its force sensor reaches the limit and is held there, even if the
  webcam asks it to close further; it follows the webcam again once your hand opens past that
  point. The force sensors cannot tell a light object from a heavy one, so the limit is chosen
  by the user (low for a plastic cup, high for heavy objects). While it is on, the hand link
  reads angles and forces every cycle instead of every third, so a finger stops sooner.

## [0.6.1] - 2026-12-01

### Changed

- Step 3 in the app is one *Test the hand* button: it clears the error flags, moves each finger
  in turn, zeroes the force sensors and reports the error flags. The response-time measurement
  moved under *Advanced*; the separate *Zero force sensors* and *Clear error flags* buttons are
  gone.

## [0.6.0] - 2026-12-01

### Added

- Force sensor zeroing: *Zero force sensors* in the app, `inspire-teleop force-zero` on the
  command line. It runs the hand's own calibration (register 1009), which moves the hand for
  about 15 s, and waits until the hand is back open. Rest readings went from −51 … 130 g to
  −2 … 4 g.
- Grasp detection (`grasp.py`): contact from 150 g, released below 100 g, on the five bending
  actuators; a grasp is thumb bend plus at least one finger. The app shows contact and grasp
  state, and the CSV log has `contact_<actuator>` and `grasping` columns.
- `scripts/force_probe.py`: rest, zeroing and closing recordings (free or around an object).
  The recordings behind the thresholds are in `docs/data/force_*_2026-12-01.csv`.
- The simulated hand emulates the force calibration routine and objects that stop a finger
  and produce a force.

## [0.5.0] - 2026-11-30

### Changed

- Calibration in the app is one guided flow instead of separate record, teach and save
  buttons: open hand, fist, thumb out, thumb in, pinch. Instructions appear above the camera
  view, each step gives 5 s to read (or press *I'm ready*), then records after a 3 s countdown
  with the hand in view, unclear poses are flagged on the spot (Redo / Keep anyway), optional
  steps can be skipped, and the result is saved at the end. Teleoperation is paused while
  calibrating.
- Pinch: the index is held at 500 or more until the thumb has reported bend 540 / rotate 104
  (±25) for 3 frames in a row, then closes to 460 (was 560; tuned on the hand). The 1.5 s
  fallback only applies when the hand reports no angles.
  Up to two frames without a detected hand no longer end a pinch.
- Pinch detection measures the thumb-index tip gap in the camera image (relative to the
  hand's size in the image: start below 0.20, end above 0.30) instead of in MediaPipe's 3D
  landmarks, and drops the thumb-on-tip check. On a labelled recording with the hand turned in
  every direction it holds the pinch 97% of the time (was 4%) with 0.3% false pinches.
- A recorded pinch always maps to the pinch-assist pose (index 460, thumb 540 / 104); an older
  taught pose in `calibration.json` is ignored.

### Added

- `scripts/pinch_probe.py`: labelled pinch / no-pinch recording with raw landmarks.
- `scripts/pinch_trace.py`: teleoperate and log every frame of the pinch logic.
- Camera-to-motion latency re-measured at 30 fps: 215 ms median (was 225 ms at 15.6 fps);
  processing + bus dropped from 54 to 32 ms. Both recordings are in `docs/data/`.

### Removed

- Pinch teach sliders (*Apply pinch to hand*, *Read from hand*, *Set as pinch target*).

## [0.4.0] - 2026-11-30

Measured actuator dynamics and camera-to-motion latency on the physical hand; webcam at 30 fps.

### Added

- Response-time sweep in the app (step 3): all actuators or one, at speeds 300 / 600 / 1000
  or the speed slider value. Logs a dead time / rise time table and saves raw samples as CSV.
- `inspire-teleop step --finger all --speeds ...` runs the same sweep from the command line.
- Latency benchmark in the app (step 5): times filter, processing + bus, hand motion and total
  from camera frame to measured finger motion while you open and close your hand; saves raw
  data, and `inspire-teleop latency <file>` re-analyzes it. The report includes the camera
  frame interval and the software time per frame.
- Measured camera-to-motion latency on the physical hand: 225 ms median (software 22 ms per
  frame; the rest is the 15.6 fps camera, the hand's dead time and its top speed), with raw
  data, a plot and `scripts/plot_latency.py`.
- Measured step response of all six actuators on the physical hand at speeds 300 / 600 / 1000
  (dead time ~50–70 ms, velocity saturating above speed 600, angle registers updated every
  ~18.6 ms), with raw data in `docs/data/`, a plot, and `scripts/plot_step_response.py`.

### Fixed

- The webcam ran at 15.6 fps instead of 30: a single driver frame buffer made it drop every
  other frame. Two buffers give 31 fps, still without queued (stale) frames.

### Changed

- Step dead time is the time to the first measurable motion (5 units) instead of 2 % of the
  step, so it no longer grows at low speeds.
- A step ends once the actuator holds still for 0.3 s; `--duration` is now the timeout
  (default 5 s).
- The step CSV gains `actuator` and `speed` columns.

## [0.3.0] - 2026-11-30

Better thumb tracking and a reliable thumb–index pinch.

### Added

- Pinch assist: a detected thumb–index pinch drives a fixed sequence (thumb bend 540 /
  rotate 104 with index ≥ 500, then index 560), with live phase and tip gap in the app.
  A fist does not trigger it.
- Optional pinch calibration pose (thumb tip on index tip) with three-point mapping.
- Pinch teach: set index and thumb on the real hand with sliders, lock the target, then
  record the camera pinch.
- Optional thumb_out / thumb_in calibration poses for thumb_rotate.
- Calibration hints in the app and CLI (`open`, `fist`, optional poses).
- Demo video of teleoperation on the physical hand in the README.
- End-to-end vision tests on MediaPipe sample photos, a headless app smoke test, and tests
  for the hardware routines, all CLI commands and the `run` and `calibrate` windows.
- Coverage in CI (minimum 85%, reported on Codecov) and Pyright type checking.

### Changed

- thumb_rotate follows a signed in-plane thumb swing instead of thumb elevation, so moving
  the thumb in toward the palm and out is tracked.
- Calibration requires only the open and fist poses; the other poses are optional and can
  be skipped with S in the calibrate window.
- Clearer pose instructions in the app tooltips and calibrate window.
- Driver setters accept any sized collection of numbers (including NumPy arrays).
- The emulated hand takes an injectable clock, so motion tests no longer depend on sleeps.

## [0.2.0] - 2026-11-23

First version tested on a physical Inspire RH56 hand.

### Added

- Qt desktop app (`inspire-teleop app`): camera view, per-actuator target vs. measured bars,
  live history plot, and a step-by-step sidebar for connecting, testing, calibrating and
  teleoperating.
- `TeleopSession`, shared by the app and the command-line window.
- `scripts/install_desktop.sh`: installs the app and adds an application-menu and desktop
  launcher.
- Hardware notes in [`docs/hardware.md`](docs/hardware.md), including measured Modbus latency.
- CI on Python 3.10, 3.12 and 3.13.

### Changed

- Calibration keeps the previous values for actuators whose open and fist poses are too
  similar, instead of amplifying tracking noise into full-range jumps.
- Calibration is stored in `~/.config/inspire-hand-teleop/calibration.json`.
- `check` is read-only. A missing reply prints a power and wiring checklist.

### Fixed

- Error, status and temperature registers are read as one register per actuator. The previous
  byte-splitting, taken from an existing driver, returned values for only three actuators on
  real hardware.
- Disconnecting crashed on Python 3.10–3.12 because the hand link's stop flag shadowed
  `threading.Thread._stop`.

## [0.1.0] - 2026-11-23

### Added

- Modbus RTU driver that reads responses by exact length with CRC checks.
- MediaPipe hand tracking, retargeting to the hand's 6 actuators, two-pose calibration and
  One Euro filtering.
- Fixed-rate hand link thread with deadband and CSV logging.
- Command-line tools: `ports`, `check`, `wiggle`, `calibrate`, `run`, `step`.
- Simulated hand (`--mock`) that runs the real driver over an emulated serial port.

[Unreleased]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.16.0...HEAD
[0.16.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Airuxn/inspire-hand-teleop/releases/tag/v0.1.0
