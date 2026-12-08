# Hardware notes

## Setup

| Part | Used here |
|---|---|
| Hand | Inspire RH56, 6 actuators (little, ring, middle, index, thumb bend, thumb rotate) |
| Interface | RS485 to USB adapter with a CH340 chip (`1a86:7523`), appears as `/dev/ttyUSB0` or another `/dev/ttyUSB*` |
| Protocol | Modbus RTU, 115200 baud, 8N1, slave id 1 (factory defaults) |
| Host | Ubuntu, Python 3.14 |

The hand needs its own power supply; the USB adapter only carries data. With the adapter
plugged in but the hand unpowered, the port opens normally and every request times out.
`inspire-teleop check` reports this with a checklist.

Linux permissions: the user must be in the `dialout` group. On Ubuntu, remove `brltty` if
the CH340 port disappears right after plugging it in.

## Register map

Addresses are byte offsets. Per-actuator 16-bit values are 2 apart (`ANGLE_SET + 2 * i`),
while the Modbus quantity field counts 16-bit values, so all six values are read or written
with a single request of quantity 6.

| Register | Address | Content |
|---|---|---|
| `FORCE_SENSOR_CALIB` | 1009 | write 1: force sensor zeroing; the hand moves ([below](#force-sensors)) |
| `ANGLE_SET` | 1486 | target angle, 0 (closed) … 1000 (open) |
| `FORCE_SET` | 1498 | force threshold 0 … 1000 |
| `SPEED_SET` | 1522 | speed 0 … 1000 |
| `ANGLE_ACT` | 1546 | measured angle |
| `FORCE_ACT` | 1582 | measured force (signed) |
| `CURRENT` | 1594 | actuator current |
| `ERROR` | 1606 | error bits per actuator |
| `STATUS` | 1612 | status per actuator |
| `TEMP` | 1618 | temperature per actuator (°C) |

`ERROR`, `STATUS` and `TEMP` are documented as one byte per actuator at consecutive
addresses. Over Modbus the hand returns them as **one register per actuator with the value in
the low byte**: reading 6 registers from `STATUS` returned six status values and none of the
`TEMP` values that start 6 addresses later. Reading three registers and splitting each into
two bytes, as some existing drivers do, yields values for only three actuators with zeros in
between.

## Measurements

Measured on the setup above with `inspire-teleop` 0.2.0, 200 requests each:

| Request | Median | p95 | Max |
|---|---|---|---|
| Read 6 measured angles | 4.55 ms | 4.65 ms | 4.79 ms |
| Write 6 target angles | 4.92 ms | 4.99 ms | 5.07 ms |

For comparison, a driver that sleeps a fixed 200 ms after every request is limited to about
5 requests per second. At the default 60 Hz control rate, one write plus a read of angles and
forces every third cycle fits within the 16.7 ms period.

### Camera-to-motion latency

Measured on 2026-11-30 with the app's latency benchmark, speed 1000, low smoothing: once with
the webcam at 15.6 fps (27 open/close movements over all six actuators), and again after the
30 fps fix below (42 movements). Raw data:
[`data/latency_2026-11-30_15fps.csv`](data/latency_2026-11-30_15fps.csv) and
[`data/latency_2026-11-30_30fps.csv`](data/latency_2026-11-30_30fps.csv); plot with
`scripts/plot_latency.py`.

![Camera angle, command and measured index finger over time, 30 fps](images/latency.png)

| Stage | 15.6 fps median (p90) | 31.2 fps median (p90) |
|---|---|---|
| filter | 3 ms (5) | 3 ms (4) |
| processing + bus | 54 ms (79) | 32 ms (46) |
| hand motion | 165 ms (210) | 171 ms (233) |
| **total** (frame capture → robot finger half-way) | **225 ms** (266) | **215 ms** (268) |
| camera frame interval | 64 ms | 32 ms |
| software per frame (capture → command written) | 22 ms | 21 ms |

- **The webcam first ran at 15.6 fps** instead of the requested 30. MediaPipe takes 7 ms per
  640×480 frame (p90 10 ms) on this machine, so processing did not limit the frame rate.
  Measured on the camera alone, the cause was `CAP_PROP_BUFFERSIZE = 1`: with a single driver
  buffer the camera delivered 15.6 fps in both MJPG and YUYV, with two or more buffers 31.2
  fps. With two buffers every read still waits for a fresh frame (no queued frames in 122
  reads).
- **Software per frame is 21–22 ms**: capture → MediaPipe → retargeting → filter → waiting for
  the 60 Hz link cycle → Modbus write. The rest of "processing + bus" is the wait for the next
  frame that shows the hand past half-way; halving the frame interval cut this stage by 22 ms.
- **Hand motion is dead time plus a speed limit.** In both recordings the robot fingers moved
  at up to ~2580 units/s (p90), the top speed measured in the step response, while the
  command changed faster. The finger starts about one dead time (50–70 ms, see above) after
  the command and then catches up at its top speed. Because the hand cannot move faster, part
  of the time saved before the command reappears in this stage: the total median dropped by
  10 ms, and the p90 did not change.

Of the 215 ms at 30 fps, the software accounts for 21 ms and the camera frame interval for
the wait up to 32 ms; the rest is the hand's dead time and top speed.

#### How the benchmark works

In the app, start teleoperation and press **Measure latency (10 s)**, then open and close your
whole hand fully about once per second. The benchmark records four signals per actuator and
times each full open/close movement at the middle of its range:

| Stage | From | To |
|---|---|---|
| filter | camera angle at frame capture | One Euro filter output |
| processing + bus | filter output (frame capture time) | Modbus write finished |
| hand motion | Modbus write finished | measured angle crosses the same level |
| total | camera angle at frame capture | measured angle crosses the same level |

During the benchmark the hand link reads the angles every cycle (60 Hz) instead of every
third. Raw data is saved to `measurements/latency_<time>.csv` next to the calibration;
`inspire-teleop latency <file>` re-runs the analysis. Camera exposure and USB transfer happen
before a frame is time-stamped and are not included.

### Step response

Measured on 2026-11-30 with the app's **Measure response times**: every actuator, steps
1000 → 200 and 200 → 1000, at speeds 300, 600 and 1000 (36 steps, force 500). Raw data:
[`data/step_response_2026-11-30.csv`](data/step_response_2026-11-30.csv); plot with
`scripts/plot_step_response.py`.

![Step response of all six actuators](images/step_response.png)

| Speed | Dead time (median, range) | 10–90 % rise, fingers | Velocity, fingers | 10–90 % rise, thumb | Velocity, thumb |
|---|---|---|---|---|---|
| 300 | 67 ms (51–85) | 767 ms | 830 units/s | 835 ms | 770 units/s |
| 600 | 58 ms (27–72) | 360 ms | 1780 units/s | 408 ms | 1590 units/s |
| 1000 | 52 ms (23–73) | 281 ms | 2280 units/s | 368 ms | 1720 units/s |

Velocity is 640 units (10–90 % of the 800-unit step) divided by the rise time. "Fingers" is
little, ring, middle and index; "thumb" is thumb_bend and thumb_rotate (medians).

- **Motion is a constant-velocity ramp.** The measured angle falls and rises almost linearly
  after a short start, so each actuator behaves like a rate limiter, not a first-order lag.
- **Velocity scales with the speed register up to 600, then saturates.** 300 → 600 doubles the
  velocity (830 → 1780 units/s); 600 → 1000 adds only 28 % for the fingers and 8 % for the
  thumb, so raising the speed register above 600 barely shortens a grasp.
- **The hand updates its measured angle about every 18.6 ms (median; 10–90 % range 13.9–26.6
  ms)**, although the bus was polled at about 180 Hz. Dead times are therefore only resolved to
  about ±19 ms, and reading the angles faster than ~54 Hz returns repeated values.
- **All steps ended within 19 units of the target.** thumb_rotate stops at 980–986 when opening
  and dips to 182–186 when closing at speeds 600 and 1000.

The [digital twin](twin.md) fits an actuator model to these steps (dead time, speed limit,
end offset per actuator) and compares it with teleoperation recordings.

### Measuring the step response

In the app, step 3 **Measure response times** (or `inspire-teleop step --finger all --speeds
300 600 1000`) steps each actuator 1000 → 200 → 1000, one at a time with the others open, and
samples the measured angle as fast as the bus allows. Per step it reports:

- **dead time**: command to first measurable motion (5 units);
- **10–90 % rise time**: the speed-dependent part, for fitting actuator models.

A step ends once the actuator has held still for 0.3 s (timeout 5 s). The app saves every
sample to `~/.config/inspire-hand-teleop/measurements/step_response_<time>.csv` with columns
`actuator, speed, target, t_since_command, angle`.

## Force sensors

Measured on 2026-12-01 with `scripts/force_probe.py` (speed 300, force 500, 74 samples/s).
Raw data in [`data/`](data/): `force_zero_2026-12-01.csv`, `force_close_free_2026-12-01.csv`,
`force_close_deodorant_2026-12-01.csv`.

**Zero offsets.** With the hand open and nothing touching, the readings were constant
(standard deviation 0 over 745 samples) but not zero:

| | little | ring | middle | index | thumb bend | thumb rotate |
|---|---|---|---|---|---|---|
| before zeroing (g) | −10 | −3 | 5 | −48 | −51 | 130 |
| after zeroing (g) | 1 | 0 | 1 | −2 | 4 | 0 |

**Zeroing moves the hand.** Writing 1 to `FORCE_SENSOR_CALIB` starts a routine of about 15 s:
the thumb rotates to about 590, the four fingers close to about 30 and reopen, the thumb bends
to about 100, then everything returns open. About 13.6 s in, the hand does not answer for
about 0.5 s (four timeouts and one frame with a bad CRC). The palm must be open with nothing
in it. `force_calibration()` in `routines.py` (app: part of *Test the hand*, CLI:
`inspire-teleop force-zero`) waits until the hand is back open for 1 s and skips the silent
period; on the hand it finished in 14.1 s.

**Free closing versus holding an object** (after zeroing, four fingers and thumb bend to 0):

| | Free closing, max \|force\| | Holding a deodorant bottle |
|---|---|---|
| little | 40 g | 296 … 321 g |
| ring | 31 g | 973 … 996 g |
| middle | 13 g | 635 … 640 g |
| index | 26 g | 833 … 844 g |
| thumb bend | 76 g | 379 … 380 g |
| thumb rotate (not moving) | 27 g | 130 … 138 g |

Grasp detection (`grasp.py`) therefore marks contact from 150 g and releases below 100 g, on
the five bending actuators; thumb rotate is left out because it reads force while standing
still. A grasp is thumb bend plus at least one finger in contact. Replaying both recordings:
no contact during free closing, a grasp in every sample while holding the bottle.

On contact the angle stops and the force rises from about 30 g to over 100 g within about
40 ms. `STATUS` never reported 3 (reached force) in these recordings: it showed 1 (grasping)
while holding and 2 (reached target) about 1 s later, so detection uses the force readings.
Readings went above the force limit setting: the ring finger reached 1048 g with `FORCE_SET`
at 500.
