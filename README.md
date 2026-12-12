# inspire-hand-teleop

[![CI](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Airuxn/inspire-hand-teleop/graph/badge.svg)](https://codecov.io/gh/Airuxn/inspire-hand-teleop)
![Python](https://img.shields.io/badge/python-3.14-blue)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue)](LICENSE)

Real-time teleoperation of the **Inspire RH56** dexterous hand from an ordinary webcam:
MediaPipe hand tracking, retargeting of 21 human hand landmarks onto the hand's 6 actuators,
One Euro filtering, and a low-latency Modbus RTU driver. Includes a desktop app for
connecting, testing, calibrating and teleoperating the hand.

<p align="center">
  <a href="docs/images/demo.mp4">
    <img src="docs/images/demo.webp" width="300" alt="The Inspire hand following a human hand in real time">
  </a>
  <br>
  <sub>First test on the physical RH56: the hand on the desk follows the fingers shown to the
  webcam. Phone recording, 25 s; click for the video.</sub>
</p>

![The app with a simulated hand](docs/images/app.png)
<sub>The app in simulated-hand mode, fed with a MediaPipe sample image. Next to the camera, the
MuJoCo twin of the hand in the measured pose. Orange bars: target from the webcam. Green
lines: angle measured on the hand. Ring and thumb bend rest against a simulated object, so
their force (F, in grams) turns green.</sub>

## Status

Tested on a physical Inspire RH56 over a CH340 RS485 adapter: communication, finger tests,
webcam teleoperation, pinch assist, force sensor zeroing, grasp detection and gentle grip
work. Modbus latency, actuator step response, camera-to-motion latency and the force sensors
are measured ([hardware notes](docs/hardware.md#measurements)). A MuJoCo digital twin with
actuators fitted to those measurements follows recorded teleoperation with a mean error of
39–40 units out of 1000 ([digital twin](docs/twin.md)). See the [changelog](CHANGELOG.md).

## Why

Teleoperation is how most robot-learning datasets are collected: a human demonstrates, the
robot mirrors, and the (observation, action) pairs become training data for imitation
learning and vision-language-action models. This repo is the first stage of that pipeline for
a dexterous humanoid hand — the same hand family used on the Unitree G1.

## Features

- **Webcam teleoperation** at up to 60 Hz command rate, with no gloves or markers.
- **Geometric retargeting** from 3D hand landmarks to the hand's 6 actuators, with a
  open + fist calibration per user, optional thumb–index pinch pose for better opposition.
- **Low-latency driver**: about 5 ms per Modbus request instead of a fixed 200 ms wait.
- **Desktop app** with live target-vs-measured bars, a history plot and a 3D view of the
  hand, plus a command-line interface for scripting.
- **Hardware tests**: per-finger motion test, step-response measurement, error and
  temperature readout.
- **Grasp detection** from the fingertip force sensors, after zeroing them with the hand's
  own calibration routine, and an optional **gentle grip** that stops each finger at a force
  limit so soft objects are not crushed.
- **MuJoCo digital twin** of the right RH56: actuator dead time, speed and end offsets fitted
  to the measured step responses, validated against teleoperation recordings
  ([docs/twin.md](docs/twin.md)).
- **Predicted versus measured**: during teleoperation a shadow twin gets the same commands as
  the hand. The bars show where each actuator should be by now, and the app names the fingers
  that stay behind, held up by an object or another finger.
- **Demonstration recording** for imitation learning: a second camera films the robot hand,
  and each episode stores that video with the measured angles, forces and the commands sent
  to the hand, labelled success or failed. A script converts the episodes to a
  [LeRobot](https://github.com/huggingface/lerobot) dataset.
- **Simulated hand** that runs the real driver over an emulated serial port, so everything
  works without hardware and is covered by tests. With MuJoCo installed, its actuators are
  the digital twin.
- **CSV logging** of targets, measured and predicted angles and forces for analysis and
  system identification.

## Install

Requires Linux, Python 3.14 and [uv](https://docs.astral.sh/uv/); uv downloads Python 3.14
itself if it is not installed.

```bash
git clone https://github.com/Airuxn/inspire-hand-teleop
cd inspire-hand-teleop
uv sync
```

Optional: install the app with a launcher in the application menu and on the desktop.

```bash
scripts/install_desktop.sh              # or --editable to run from this checkout
```

The launcher installs the `sim` extra, so the app opens with the 3D twin view.

The MediaPipe hand model (~8 MB) is downloaded to `~/.cache/inspire-hand-teleop/` on first
run. Serial access requires membership of the `dialout` group. Wiring, power and register
details are in [docs/hardware.md](docs/hardware.md).

## Usage

### App

```bash
uv run inspire-teleop app
```

The sidebar walks through seven steps:

1. **Connect the hand.** The CH340 adapter is preselected; tick *Simulated hand* to try
   everything without hardware. With the `sim` extra installed, the simulated hand is the
   MuJoCo digital twin and a 3D view of the hand appears next to the camera (see
   [Digital twin](#digital-twin)). If the USB cable or the power drops, the hand holds its
   pose and the app shows *Connection lost*; connect again once it is back.
2. **Camera.** Starts automatically and shows which hand is tracked. The app remembers the
   tracking and the scene camera by name, so a reboot that renumbers them changes nothing.
3. **Test the hand.** One button: clears error flags, moves each finger in turn (slow, low
   force), then zeroes the force sensors (the hand moves by itself for about 15 s) and reports
   the error flags. Tick *Advanced* to measure the step response.
4. **Calibrate.** One button starts a guided flow through five poses: open hand, fist, thumb
   out, thumb in and pinch (the last three can be skipped). Instructions appear above the camera
   view; each step gives you 5 s to read (or press *I'm ready*), then records by itself after a
   3 s countdown with your hand in view. A fist or thumb-in pose that barely differs from its
   counterpart is flagged right away with *Redo* or *Keep anyway*; kept actuators retain their
   previous calibration instead of amplifying tracking noise. The result is saved at the end to
   `~/.config/inspire-hand-teleop/calibration.json`.

   ![Calibration step 2 of 5: instructions above the camera view](docs/images/calibration.png)
5. **Teleoperate.** Start/pause, open the hand, adjust speed, grip force and smoothing. Each
   teleoperation session is logged to its own CSV in `~/.config/inspire-hand-teleop/logs/`
   (`teleop_<date>_<time>.csv`, about 0.3 MB per minute of motion); the app log names the
   file, and unticking *Log each teleoperation session to CSV* turns it off. Below the pinch status the app shows which fingers touch something
   and whether the hand holds an object; contact forces turn green in the bars. *Gentle grip*
   stops each finger once its force reaches the limit you set (low for a plastic cup, high
   for heavy objects), even when you make a full fist. Blue ticks next to each bar show where
   the twin predicts the actuator should be by now; when one stays behind that, its bar turns
   red and the status line names it ([predicted versus measured](#how-it-works)).
6. **Record demonstrations** (steps 6–8 are imitation learning: the hand learns to copy
   you). Pick the second camera (aimed at the robot hand and the
   object, not at you), start it, describe the task (for example *pick up the Red Bull
   can*) and press *Start episode* while teleoperating. Perform the task, then press *Save:
   success*, *Save: failed* or *Discard*. Each episode is a folder in
   `~/.local/share/inspire-hand-teleop/demos/` (`$XDG_DATA_HOME` when set); *Folder…* picks
   another one, for example on a disk that is backed up, and the app remembers it (see
   [Demonstrations](#demonstrations)). If the
   hand disconnects or the scene camera stops, the episode is saved as failed with the
   reason in its metadata. Record one grasp per episode; a long recording with many grasps
   can be split afterwards with `inspire-teleop split`.
7. **Train a policy.** Pick a task (the list shows its successful episodes) and the number of
   steps, then press *Train*. The app exports those episodes to a LeRobot dataset and trains
   an ACT policy on the graphics card, with a progress bar, the loss curve and *Stop*. The
   app log names the folder of the trained policy (see [Training](#training)).
8. **Run a policy.** With the hand connected and the scene camera running, pick a trained
   policy and press *Run policy*: the policy drives the hand from the scene camera, the
   webcam that tracks you does nothing. Set the scene up as in the recordings, turn on
   *Gentle grip* (step 5) to limit the force, and hand the object over as you did then.
   After each try press *Try: success* or *Try: failed*; the app counts the success rate.
   *Stop policy* opens the hand (see [Running a policy](#running-a-policy)).
9. **Train in simulation** (reinforcement learning: the hand learns by trial and error in
   the MuJoCo twin, without demonstrations). Set the number of steps and press *Train in
   simulation*: the can handover trains on the graphics card in thousands of twins at once,
   with the computer kept awake, and the app shows each test on new handovers as a curve.
   *Watch in the twin* plays a run in the MuJoCo viewer. The policy uses where the can is,
   which only the simulation knows, so it does not run on the real hand yet (see
   [Training on the GPU](docs/twin.md#training-on-the-gpu)).

### Command line

```bash
inspire-teleop ports                      # list serial ports, mark the CH340 adapter
inspire-teleop check                      # read-only: id, angles, forces, temperatures, errors
inspire-teleop wiggle                     # move each actuator in turn (slow, low force)
inspire-teleop step --finger index        # step response: dead time, rise time -> CSV
inspire-teleop force-zero                 # zero the force sensors (the hand moves ~15 s)
inspire-teleop latency latency_*.csv      # analyze a latency recording saved by the app
inspire-teleop calibrate                  # open hand, fist, then optional pinch, thumb in,
                                          # thumb out (S skips an optional pose)
inspire-teleop run                        # teleoperate in a minimal keyboard-driven window
inspire-teleop run --mock                 # same, with a simulated hand
inspire-teleop run --log run.csv --record demo.mp4
inspire-teleop split <episode folder>     # one episode per grasp, found from the forces
inspire-teleop export --task "hold can"   # episodes -> LeRobot dataset (--help for options)
inspire-teleop train --dataset.repo_id=... # arguments go to lerobot-train
```

The `run` window shows the predicted angles as blue ticks and lists the actuators that stay
behind them. Keys in the `run` window: `space` pause/resume (the hand holds its pose), `o` open hand,
`r` reset filter, `q`/`esc` quit (the hand opens on exit). If the tracked hand leaves the
image, the robot hand holds its last pose.

Per-actuator values always follow the hand's order:
`little, ring, middle, index, thumb_bend, thumb_rotate`.

### Digital twin

```bash
uv sync --extra sim                                   # adds MuJoCo
uv run --extra sim inspire-teleop app                 # app with the 3D view
uv run --extra sim python scripts/view_twin.py        # replay a teleop recording in the viewer
```

With MuJoCo installed, the app shows the hand model next to the camera, posed from the
measured angles: the real hand's when connected to hardware, the twin's with *Simulated
hand*. Drag to rotate, scroll to zoom. *Simulated hand* (and `run --mock`) then runs the twin
instead of the constant-rate simulator, so fingers start after their dead time, move at the
fitted speeds and the thumb stops on closed fingers.

![The app with the 3D twin next to the camera](docs/images/app_twin.png)

![MuJoCo twin: open hand, pinch and fist](docs/images/twin.png)

`DigitalTwin` takes the same commands as the hand (angles 0–1000 and a speed) and reports
angles in the same units. Model, fit and the sim-vs-real comparison: [docs/twin.md](docs/twin.md).

### Demonstrations

An episode folder `episode_<date>_<time>/` holds:

- `scene.avi`: the scene camera at 30 fps, MJPG (every frame compressed on its own);
- `frames.csv`: per video frame its capture time, the six measured angles and six forces
  (the state) and the last six targets sent to the hand (the action), in the hand's units
  (0 closed to 1000 open, forces in grams);
- `meta.json`: task, success or failed, the reason when the app ended the episode, frame
  count, duration, measured frame rate, camera and column names.

While an episode records, the hand link reads angles and forces every cycle (60 Hz) instead
of every third, so each camera frame gets a fresh state. The webcam that tracks your hand is
not saved.

`inspire-teleop split <episode folder>` turns a recording that holds many grasps into one
episode per grasp. A grasp is at least two of the four fingers pressing with more than 150 g
for 0.5 s or longer (gaps under 0.5 s bridged); the cuts fall halfway between grasps. The
original moves to `split_originals/`, where the app and the export skip it. On an 8-minute
recording of a Red Bull can handed to the hand, this found 100 grasps of 2.6 to 8.6 s; each
part held exactly one grasp, the parts covered all 14 526 frames, and re-encoding the video
changed the frames by 1.25 / 255 on average.

`inspire-teleop export` converts the successful episodes to a LeRobot dataset (format v3.0)
with the features `observation.images.scene` (video), `observation.state` (12 values) and
`action` (6 values). LeRobot needs numpy below 2.3, which has no Python 3.14 build, so the
export and the training are scripts in `inspire_teleop/learning/` that declare their own
environment (Python 3.13, `lerobot[training]==0.7.0`); `uv run` builds it on the first run
(several GB, PyTorch included) and both reuse it:

```bash
inspire-teleop export                                   # successes only
inspire-teleop export --task "hold red bull can"        # one task
inspire-teleop export --include-failed --root ~/datasets/rh56_cans
```

The export reads episodes from the folder chosen in the app (`--demos` overrides it).
Without `--root` the dataset goes to LeRobot's cache under the `--repo-id` (default
`local/inspire_rh56_demos`). LeRobot timestamps frames as index / fps; the script warns when
an episode's measured frame rate is more than 10 % off. In a round trip with the simulated
hand (3 episodes of 89 frames, one failed), the export held the two successful episodes and
`LeRobotDataset` returned the recorded state and action exactly; the AV1-encoded images
differed from the recorded frames by 0.5 % on average.

### Training

The app's *Train* step runs two commands one after the other and reads their output for the
progress bar and the loss curve:

1. the export of the task's successful episodes to
   `~/.local/share/inspire-hand-teleop/datasets/<task>/` (rebuilt on every run, since
   LeRobot does not write into an existing dataset);
2. `lerobot-train` with an ACT policy on the GPU (`--policy.type=act --policy.device=cuda`),
   batch size 8, into `~/.local/share/inspire-hand-teleop/policies/<task>_<date>_<time>/`.
   The trained policy is in `checkpoints/last/pretrained_model`; LeRobot also keeps a
   checkpoint every 20 000 steps.

On this project's laptop (RTX 4070 laptop GPU, 8 GB), exporting 100 Red Bull episodes took
6.6 minutes, and ACT trained at about 7 steps per second with at most 3.2 GB of graphics
memory in use, so LeRobot's default of 100 000 steps takes about 4 hours. Closing the app or
pressing *Stop* ends the training; the checkpoints written so far stay. The same steps from
a terminal:

```bash
inspire-teleop export --task "hold red bull can" --repo-id local/hold_red_bull_can \
    --root ~/.local/share/inspire-hand-teleop/datasets/hold_red_bull_can
inspire-teleop train --dataset.repo_id=local/hold_red_bull_can \
    --dataset.root=$HOME/.local/share/inspire-hand-teleop/datasets/hold_red_bull_can \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --output_dir=$HOME/.local/share/inspire-hand-teleop/policies/hold_red_bull_can
```

### Running a policy

*Run policy* starts `inspire_teleop/learning/run_policy.py` in the same LeRobot environment
and loads the policy on the graphics card. For every new scene camera frame the app sends
the image (RGB, as the export stored it) and the state (six measured angles and six forces)
over a pipe, and submits the six actions it gets back to the hand, clipped to 0–1000. The
hand opens at the start; teleoperation, the hand tests and recording are off while the
policy runs. A lost connection, a stopped scene camera or a policy that exits stops the run
and opens the hand when it still answers; the log shows the policy's last output.

ACT predicts 100 actions (3.3 s) from one frame. *Look again every* sets how many of them
run before the policy looks at the camera again (LeRobot's `n_action_steps`), 10 by
default, so the hand reacts to the object every third of a second instead of every 3.3 s.

Each try is appended to `evaluation.csv` in the training run's folder: time, model, result,
duration, the highest finger force in grams, *Look again every* and the gentle grip limit
(empty when off). The app shows the count and success rate for the chosen policy.

With the Red Bull policy (ACT, 100 000 steps), the simulated hand, and a recorded episode
played back as the scene camera, the policy was ready 2.5 s after *Run policy*, answered 29.7
frames per second, and took 9 ms per prediction (171 ms for the first). It closed the index
when the can came into view and opened it again about 2.5 s later, as in the recording.
This only shows that the chain works: a policy is tested by trying it on the hand.

## How it works

```mermaid
flowchart LR
    cam[Webcam thread<br/>newest frame only] --> mp[MediaPipe<br/>HandLandmarker]
    mp -->|21 x 3D world landmarks| ret[Retargeting<br/>joint-angle features]
    ret --> cal[Per-user calibration<br/>open / fist / optional pinch]
    cal --> f[One Euro filter]
    f --> link[HandLink thread<br/>fixed rate, deadband]
    link -->|Modbus RTU 115200 baud| hand[Inspire RH56]
    hand -->|measured angles, forces| link
```

**Retargeting.** Each actuator gets one geometric feature from the 3D world landmarks:

| Actuator | Feature |
|---|---|
| little, ring, middle, index | MCP flexion (sideways spread removed) + PIP flexion; DIP is mechanically coupled on the hand |
| thumb bend | thumb MCP bend + IP bend |
| thumb rotate | signed in-plane swing (outward ↔ toward palm); optional thumb_out / thumb_in calibration |

Calibration maps each finger linearly from open (1000) to fist (0). The recorded pinch adds a
third point, so your OK gesture maps to the same pose the pinch assist uses.

**Pinch assist.** When thumb and index tips touch (held for 3 frames), the hand runs a fixed
grasp sequence: thumb to bend 540 / rotate 104 while the index stays at 500 or more, then —
once the measured thumb has been within ±25 of that pose for 3 frames — the index closes to
460. The thumb command stays 540 / 104 for the whole pinch (the real thumb settles at about
546 / 94). Only if the hand stops reporting its angles does the index close after 1.5 s
anyway. Releasing the pinch returns to webcam tracking. Toggle it under *Teleoperate*.

Touch is measured in the camera image: the thumb-tip to index-tip distance relative to the
hand's size in the image must drop below 0.20 to start a pinch and rise above 0.30 to end it,
and the index must not be curled into the palm (so a fist does not count). MediaPipe's 3D
landmarks were tried first, but touching tips read anywhere from 0.3 to 0.8 palm lengths
depending on how the hand was turned. On a labelled 40 s recording (20 s pinching while turning
the hand, 20 s other hand shapes) the image measure holds the pinch 97% of the time with 0.3%
false pinches; the 3D one recognised 4%. Record your own with `scripts/pinch_probe.py`.

**Grasp detection and gentle grip.** The fingertip force sensors are read with the angles.
After zeroing (the hand's own routine, part of *Test the hand*), a finger counts as touching
from 150 g and lets go below 100 g; the hand holds an object when thumb bend and at least one
finger touch. Closing on nothing read at most 76 g, holding a deodorant bottle 296 g or more.
With *Gentle grip* on, a finger whose force reaches the limit you set stops closing until
your hand opens past that point. The sensors cannot tell light from heavy objects, so the
limit is yours to choose.

**Predicted versus measured.** The hand link feeds every command it writes into a shadow
hand (`shadow.py`) that predicts where each actuator should be: the MuJoCo twin when the
`sim` extra is installed, otherwise the fitted actuator model alone (which does not know that
the thumb stops on the index). An actuator that stays more than 150 units further from its
target than the prediction, for at least 0.3 s, is reported as behind the prediction. It
clears once the gap drops below 75 units. On the recordings in `docs/data` the twin flags
nothing during 20 s of free teleoperation except a single thumb-bend reading, and flags all
four fingers holding a deodorant bottle, 1.3 s after the closing command at speed 300
([details](docs/twin.md#predicted-versus-measured-in-the-app)). The shadow starts from the
measured pose each time teleoperation starts; hardware routines do not go through it.

**Driver.** Each response is read by its exact expected length and its CRC is verified, so a
request takes as long as the serial transfer and the hand's reply, not a fixed delay. The
hand link runs on its own thread at a fixed rate: vision never blocks on serial I/O, and the
hand always receives the newest target.

**Session.** `TeleopSession` owns the camera, tracker, filter and hand link on a worker
thread. The Qt app and the command-line window are thin front ends over it.

## Measurements

Inspire RH56 over a CH340 RS485 adapter at 115200 baud, 200 requests each:

| Request | Median | p95 |
|---|---|---|
| Read 6 measured angles | 4.55 ms | 4.65 ms |
| Write 6 target angles | 4.92 ms | 4.99 ms |

Also measured on the hand: actuator dead time and rise time
([step response](docs/hardware.md#step-response)), camera-to-motion latency
([215 ms median at 30 fps](docs/hardware.md#camera-to-motion-latency)) and the force sensors
([force sensors](docs/hardware.md#force-sensors)). Details and method in
[docs/hardware.md](docs/hardware.md#measurements).

## Project layout

```
inspire_teleop/
  driver.py      Modbus RTU client and InspireHand API
  sim_serial.py  emulated hand for --mock and tests
  tracking.py    webcam capture and MediaPipe hand landmarks
  retarget.py    landmarks -> actuator features, calibration
  pinch.py       pinch detection and the pinch assist grasp sequence
  filters.py     One Euro filter
  link.py        fixed-rate hand link thread with CSV logging
  shadow.py      predicted angles from the sent commands, fingers behind the prediction
  demos.py       demonstration episodes: scene camera video, state and action per frame;
                 splitting a recording into one episode per grasp
  training.py    export and training commands for the app and the CLI, progress parsing
  policy.py      runs a trained policy on the hand, counts successful tries
  learning/      LeRobot export, training and policy scripts, run in their own environment
  grasp.py       contact and grasp detection from the force sensors
  session.py     camera -> tracking -> retargeting -> hand pipeline
  calibration_flow.py  guided calibration steps of the app
  routines.py    finger test, step response and force sensor zeroing
  latency.py     camera-to-motion latency recording and analysis
  app.py         Qt desktop app
  teleop.py      minimal OpenCV window for `run` and `calibrate`
  cli.py         `inspire-teleop` command line
  assets/        app icon
  twin/          digital twin: fitted actuator model, MuJoCo model, DigitalTwin, the
                 emulated serial port on the twin, the app's 3D rendering, the can
                 handover task and its GPU version (MuJoCo Warp)
scripts/         measurement probes, plots, twin build, fit and sim-vs-real comparison
tests/           unit, vision and headless app tests (no hardware or webcam needed)
docs/            hardware notes, digital twin, measured data and images
```

## Development

```bash
uv sync --extra sim
uv run pytest --cov                                   # tests + coverage (fails below 85%)
uv run ruff check . && uv run ruff format --check .   # lint and formatting
uv run pyright                                        # static type check
```

The tests need no hand and no webcam:

- **Driver and protocol**: Modbus framing, CRC, exception replies, timeouts and register
  layout, against an emulated hand (`sim_serial.py`) with a simulated clock, so motion tests
  are exact and do not depend on machine speed.
- **Vision, end to end**: real hand photos (fist, victory, pointing, thumbs-up) go through
  MediaPipe, retargeting and calibration; the test checks which actuators open and close.
- **Pipeline**: a still image stands in for the webcam and drives the emulated hand through
  the full session, including the `run` and `calibrate` windows and video recording.
- **App**: the Qt window runs headless (`QT_QPA_PLATFORM=offscreen`) and the test clicks
  through connect, hand test, step response, calibration, gentle grip, logging and
  teleoperation.
- **Force and grasp**: the recorded free-closing and bottle-grasp data are replayed through
  the grasp detector; the emulated hand runs the force zeroing routine and simulates objects
  that stop a finger, for gentle grip.
- **Digital twin**: the fitted actuator model is checked against the recorded step responses
  (RMSE below 35 units per actuator) and for dead time, speed limits and end offsets; the
  MuJoCo twin follows commands and the thumb stops on the closed fingers. The simulated
  hand runs on the twin through the session and the app, and the 3D view renders offscreen
  (EGL). Skipped without the `sim` extra. The can handover: the scripted grip holds the can,
  a thumb left out or two fingers on top do not count as a grasp, and the reward ranks them.
  The GPU twin (`tests/test_batch.py`, skipped without MuJoCo Warp and a CUDA device) matches
  the CPU twin's stop angles, forces, geometry and observation.
- **Predicted versus measured**: the teleoperation and bottle recordings are replayed through
  the shadow twin and the lag detector (nothing flagged in free motion, all four fingers on
  the bottle); a simulated object under the index is flagged through the session and the app.
- **Demonstrations**: video frames, state and action stay in step in `scene.avi` and
  `frames.csv`; failed episodes keep their label, discarded ones are deleted; a lost
  connection or stopped scene camera saves the episode as failed; the app records, saves and
  discards episodes through its buttons.
- **Splitting and training**: a recorded episode with three grasps splits into three
  episodes with identical rows and matching video frames; the export drops frames before
  the first command and rejects gaps; progress is parsed from real LeRobot output; the app
  runs export and training as processes (stand-ins for LeRobot), shows failures with their
  output, and stops them. The LeRobot scripts are checked to parse as Python 3.12.
- **Running a policy**: a stand-in process speaks the policy protocol (checked to match
  `run_policy.py`); its actions reach the emulated hand clipped to 0–1000, tries are saved
  and counted, and a crash, a disconnect, a lost connection or a stopped scene camera ends
  the run and opens the hand, through the session and through the app's buttons.
- **CLI and routines**: `ports`, `check`, `wiggle`, `step`, `force-zero`, `latency`, `run`,
  error messages and exit codes.

CI runs lint and type checks, then the tests with coverage on Python 3.14;
the coverage table is shown in each run's summary and uploaded to
[Codecov](https://codecov.io/gh/Airuxn/inspire-hand-teleop). Every Monday CI also runs
against the newest releases of all dependencies, and Dependabot opens a weekly pull request
for dependency and GitHub Actions updates.

## Roadmap

- [x] Webcam teleoperation with calibration and filtering
- [x] Desktop app and hardware test routines
- [x] Tested on a physical RH56; Modbus latency measured
- [x] Actuator step response measured on all six actuators
      ([results](docs/hardware.md#step-response))
- [x] Camera-to-motion latency benchmark: 215 ms median at 30 fps, of which 21 ms software;
      the rest is camera frame interval and the hand's dead time and top speed
      ([results](docs/hardware.md#camera-to-motion-latency))
- [x] Pinch assist: fixed thumb pose, index closes once the thumb is in place; pinch detected
      at any hand angle
- [x] Guided calibration in one flow
- [x] Force sensor zero calibration and grasp detection, thresholds from free-closing and
      object recordings ([results](docs/hardware.md#force-sensors))
- [x] MuJoCo digital twin of the hand, with actuator parameters fitted to measured step
      responses (system identification) and a sim-vs-real comparison
      ([results](docs/twin.md))
- [x] Predicted versus measured per finger during teleoperation, from a shadow twin
- [x] Record teleoperated demonstrations (scene camera, state and action per frame) and
      export them to a LeRobot dataset
- [x] Train an ACT policy from the app on the recorded demonstrations (LeRobot)
- [x] Run a trained policy on the hand from the app and count successful tries
- [x] Red Bull policy on the physical hand: 25 of 33 tries succeeded (76%); success dropped
      from 89% (first 19 tries) to 57% (last 14) while the camera position shifted and the
      can got dented
- [x] RL grasping in simulation: the can handover trains on the GPU as a pinch from a ready
      pose; after 5 million steps the policy holds 83 of 87 test handovers (80 on the CPU
      twin), dropping none ([details](docs/twin.md#training-on-the-gpu))
- [ ] RL grasp on the physical hand: a policy that works from the hand's own readings and a
      signal that the can is in the palm
- [ ] Fine-tune and polish the whole app (not started)

---

## 📄 License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) — see the [LICENSE](LICENSE) file for details. You may use, study and modify it for personal, educational and research purposes; commercial use is not permitted.

The MediaPipe hand landmarker model is downloaded on first run and remains subject to its
upstream license (see the
[model card](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)). The
sample hand images in `tests/data` come from the MediaPipe project (Apache License 2.0). The
hand meshes and kinematics in `inspire_teleop/twin/model` are converted from
[rh56dfx_description](https://github.com/ookkshirsagar/rh56dfx_description) by Omkar
Chandrakant Kshirsagar (MIT License, included in that folder).

---

## 🙏 Acknowledgments

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  — hand tracking; the screenshots use one of its sample images
- G. Casiez, N. Roussel, D. Vogel, *1€ Filter*, CHI 2012 — smoothing of the actuator targets
- [MuJoCo](https://mujoco.org/) — physics of the digital twin
- [rh56dfx_description](https://github.com/ookkshirsagar/rh56dfx_description) by Omkar
  Chandrakant Kshirsagar — RH56DFX URDF and meshes the twin is built from
- [uv](https://docs.astral.sh/uv/) — packaging and dependency management

---

## 📞 Support

For support and questions:

- Create an issue on [GitHub](https://github.com/Airuxn/inspire-hand-teleop/issues)
- Hardware setup, register map and measurements: [docs/hardware.md](docs/hardware.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)

---

**⭐ If this project helped you, please give it a star!**
