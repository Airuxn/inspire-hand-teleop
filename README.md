# inspire-hand-teleop

[![CI](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Airuxn/inspire-hand-teleop/graph/badge.svg)](https://codecov.io/gh/Airuxn/inspire-hand-teleop)
![Python](https://img.shields.io/badge/python-3.10%20|%203.12%20|%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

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
<sub>The app in simulated-hand mode, fed with a MediaPipe sample image. Orange bars: target
from the webcam. Green lines: angle measured on the hand.</sub>

## Status

Tested on a physical Inspire RH56 over a CH340 RS485 adapter: communication, finger tests and
webcam teleoperation work. Modbus latency is measured (below); actuator dynamics and
end-to-end latency are next. See the [changelog](CHANGELOG.md).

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
- **Desktop app** with live target-vs-measured bars and a history plot, plus a command-line
  interface for scripting.
- **Hardware tests**: per-finger motion test, step-response measurement, error and
  temperature readout.
- **Simulated hand** that runs the real driver over an emulated serial port, so everything
  works without hardware and is covered by tests.
- **CSV logging** of targets, measured angles and forces for analysis and system
  identification.

## Install

Requires Linux, Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Airuxn/inspire-hand-teleop
cd inspire-hand-teleop
uv sync
```

Optional: install the app with a launcher in the application menu and on the desktop.

```bash
scripts/install_desktop.sh              # or --editable to run from this checkout
```

The MediaPipe hand model (~8 MB) is downloaded to `~/.cache/inspire-hand-teleop/` on first
run. Serial access requires membership of the `dialout` group. Wiring, power and register
details are in [docs/hardware.md](docs/hardware.md).

## Usage

### App

```bash
uv run inspire-teleop app
```

The sidebar walks through five steps:

1. **Connect the hand.** The CH340 adapter is preselected; tick *Simulated hand* to try
   everything without hardware.
2. **Camera.** Starts automatically and shows which hand is tracked.
3. **Test the hand.** Moves each finger in turn (slow, low force), measures the step response,
   and clears error flags.
4. **Calibrate.** Record an open hand and a fist. Actuators whose two poses look too similar
   keep their previous calibration instead of amplifying tracking noise. Calibration is stored
   in `~/.config/inspire-hand-teleop/calibration.json`.
5. **Teleoperate.** Start/pause, open the hand, adjust speed, grip force and smoothing, and
   optionally log to CSV.

### Command line

```bash
inspire-teleop ports                      # list serial ports, mark the CH340 adapter
inspire-teleop check                      # read-only: id, angles, forces, temperatures, errors
inspire-teleop wiggle                     # move each actuator in turn (slow, low force)
inspire-teleop step --finger index        # step response: dead time, rise time -> CSV
inspire-teleop calibrate                  # open hand, fist, optional pinch (S to skip pinch)
inspire-teleop run                        # teleoperate in a minimal keyboard-driven window
inspire-teleop run --mock                 # same, with a simulated hand
inspire-teleop run --log run.csv --record demo.mp4
```

Keys in the `run` window: `space` pause/resume (the hand holds its pose), `o` open hand,
`r` reset filter, `q`/`esc` quit (the hand opens on exit). If the tracked hand leaves the
image, the robot hand holds its last pose.

Per-actuator values always follow the hand's order:
`little, ring, middle, index, thumb_bend, thumb_rotate`.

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

Calibration maps each finger linearly from open (1000) to fist (0). For pinch, set the
robot thumb with the teach sliders, **Set as pinch target**, then **Record pinch** to the
camera — teleop maps your OK gesture to those exact thumb coordinates (not fixed defaults).

**Pinch assist.** When thumb and index tips touch (tip gap below 0.30 palm lengths, index
extended out of the palm, held for 3 frames), the hand runs a fixed grasp sequence: thumb
to bend 540 / rotate 104 while the index stays at 500 or more, then — once the measured thumb
is within ±25 of that pose, or after 1.5 s — the index closes to 560. Releasing the pinch
returns to webcam tracking. A fist does not trigger it. Toggle it under *Teleoperate*.
range, so different users and camera setups work without tuning.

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

Next: actuator dead time and rise time (`inspire-teleop step`) and camera-to-motion latency.
Details and method in [docs/hardware.md](docs/hardware.md#measurements).

## Project layout

```
inspire_teleop/
  driver.py      Modbus RTU client and InspireHand API
  sim_serial.py  emulated hand for --mock and tests
  tracking.py    webcam capture and MediaPipe hand landmarks
  retarget.py    landmarks -> actuator features, calibration
  filters.py     One Euro filter
  link.py        fixed-rate hand link thread with CSV logging
  session.py     camera -> tracking -> retargeting -> hand pipeline
  routines.py    finger test and step response
  app.py         Qt desktop app
  teleop.py      minimal OpenCV window for `run` and `calibrate`
  cli.py         `inspire-teleop` command line
tests/           unit, vision and headless app tests (no hardware or webcam needed)
docs/            hardware notes and images
```

## Development

```bash
uv sync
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
  through connect, finger test, step response, calibration, logging and teleoperation.
- **CLI and routines**: `check`, `wiggle`, `step`, `run`, error messages and exit codes.

CI runs lint and type checks, then the tests with coverage on Python 3.10, 3.12 and 3.13;
the coverage table is shown in each run's summary and uploaded to
[Codecov](https://codecov.io/gh/Airuxn/inspire-hand-teleop).

## Roadmap

- [x] Webcam teleoperation with calibration and filtering
- [x] Desktop app and hardware test routines
- [x] Tested on a physical RH56; Modbus latency measured
- [x] Actuator step response measured on all six actuators
      ([results](docs/hardware.md#step-response))
- [x] Camera-to-motion latency benchmark: 215 ms median at 30 fps, of which 21 ms software;
      the rest is camera frame interval and the hand's dead time and top speed
      ([results](docs/hardware.md#camera-to-motion-latency))
- [ ] Force sensor zero calibration and grasp detection
- [ ] MuJoCo digital twin of the hand, with actuator parameters fitted to measured step
      responses (system identification) and a sim-vs-real comparison
- [ ] Record teleoperated demonstrations (camera + actions) and train imitation-learning /
      VLA grasp policies
- [ ] RL grasping in simulation, transferred to the physical hand

## Acknowledgements

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  for hand tracking; the screenshot uses one of its sample images.
- G. Casiez, N. Roussel, D. Vogel, *1€ Filter*, CHI 2012.

## License

[MIT](LICENSE)

⭐ If this project helped you, please give it a star!
