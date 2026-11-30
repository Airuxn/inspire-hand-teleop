# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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

[Unreleased]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Airuxn/inspire-hand-teleop/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Airuxn/inspire-hand-teleop/releases/tag/v0.1.0
