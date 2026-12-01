# Tracking tuning: what was measured, what limits speed, and how to retune after the hardware upgrade

Everything below was measured on the real rig on 2026-10-03 (Uno on COM3, two mirrored tilt servos, USB LifeCam Cinema on the tilt, Model B)
unless it says "simulated". Tools are in `scripts/`; every recorded run is in `output/` (`video_*.mp4` + `trace_*.csv`).

## 1. Measured plant

| quantity | value | how |
|---|---|---|
| command -> image motion starts | **0.16 s** (fixed exposure), 0.18-0.24 s with auto-exposure | `tilt_step_test.py` |
| command -> image motion half done | ~0.21-0.24 s | `tilt_step_test.py` |
| image px per commanded degree | ~16-17 (1280x720) -> HFOV 65 deg is right | `tilt_step_test.py` |
| tilt servo top speed (with camera) | **~210 deg/s tilting down, ~280 deg/s up** | `tilt_speed_test.py` with the slew-limit-off test firmware |
| camera | LifeCam exposes **only YUY2** (no MJPG, any size); MSMF gives no frames; auto-exposure = 15-17 FPS indoors, `CAMERA_EXPOSURE=-6` = steady 30 FPS | ffmpeg `-list_options`, probes |
| how fast the rocket is moved by hand | median 6-8 deg/s, p90 56-64, p99 89-126, peaks ~170-190 deg/s, range +-40 deg | reconstructed from recorded runs |

**The camera delay is the limit.** In 0.2 s a rocket moving 100 deg/s travels 20 deg - the whole half-height of the frame - before the
loop sees anything. Gains, speed limits and prediction can only trade lag against overshoot/wobble inside that constraint.

## 2. What the control law does now (all defaults in `config/ravan.toml`, same for X and tilt)

* `SERVO_DELAY_S 0.2` - the camera pose used to place each detection in world angles is looked up 0.2 s back (a Smith-predictor-like
  delay compensation; the literature warns it only works with a measured delay - it was measured).
* `KP 2.5`, `DEADBAND 10 px` - robust in simulation for camera delays 0.11-0.20 s (0.25 s with FEEDFORWARD 1.0 is NOT robust).
* **Stationary hold** (`HOLD_*`): lock when the 0.8 s average error is < 20 px and the axis went nowhere; unlock at > 40 px or real target
  motion > 6 deg/s for 3 frames. Rig: 0.00 deg of motion in every locked period (15 locks, 30 % of a run).
* **Fast targets**: `MAX_SERVO_SPEED 200` (measured servo limit), `MAX_SERVO_ACCELERATION 3000`, feedforward scheduled by target speed
  (0.5 when slow -> `FEEDFORWARD_GAIN_FAST 1.0` above 45 deg/s), extrapolation capped at `MAX_PREDICTION_DEG 12`, `KALMAN_ACCEL_NOISE 150`
  (notices a stop sooner), `COAST_TIME_S 0.1`. Replaying the real recorded swing: lag 11.4 -> 9.5 deg RMS (simulated).
* **Exit-path pursuit** (`PURSUIT_*`, new): a target lost near the frame edge while moving outward is followed along its predicted path
  (speed decaying with 0.2 s, at most 12 deg / 0.8 s), then hold. Vanishing mid-frame (missed detection) still holds.
  Simulated rocket flying out of the frame: time out of frame 89 % -> 19-31 %. Cost: a hand flick that stops just past the edge overshoots
  ~10 deg (still inside the +-20 deg frame). **Not yet validated on the rig.**
* `KP_BOOST` (extra gain at large errors) exists but is 0: in simulation it made flick overshoot worse for no gain.

Measured history on the moving rocket (same analysis, different hand motion each run):

| run | FPS | median err | servo speed (median) | direction reversals | shake (video) | losses |
|---|---|---|---|---|---|---|
| original gains | 25 | 135 px | 53 deg/s, never still | 1.6 /s | 1.33 deg | 7 |
| delay-tuned (FF 0.5) | 19 | 35 px | 4.4 | 0.73 | 0.53 | 4 |
| + fixed exposure + averaged hold | 30 | 34 px | 2.8 | 0.63 | 0.66 | 10 |

## 3. Better methods, in order of payoff

1. **Cut the camera delay (hardware - biggest win).** A UVC camera that streams **MJPG at 60-120 FPS** (ideally global shutter, e.g. an
   OV9281/AR0234-class USB board camera) typically brings capture latency to ~30-60 ms. Rule of thumb from the simulations: the stable
   loop gain scales roughly with 1/delay, so halving the delay roughly doubles how fast the gimbal can follow without wobble. Mount it rigidly
   on the tilt plate (any flex shows up as wobble).
2. **Faster / stiffer actuators.** Measured ~210-280 deg/s. A faster digital servo (or a brushless gimbal motor with an encoder) raises the
   ceiling; backlash-free mounting matters as much as speed. If the new servo is faster, raise the firmware slew cap (`/*slew*/ 48` =
   240 deg/s in `RAVAN_Servo.ino`) to just above it.
3. **Better motion models for prediction.** Now: constant velocity + speed-scheduled feedforward + exit pursuit. Next steps:
   * an **IMM filter** (interacting multiple models: still / constant-velocity / constant-acceleration) switches cleanly between "hold"
     and "chase" instead of hand-set thresholds;
   * for real flights, a **ballistic model** (gravity in world elevation) predicts where a rocket that left the frame will be far better
     than constant velocity - the exit pursuit can then follow the parabola instead of a decaying straight line.
4. **Higher detector rate is not the bottleneck**: Model B runs 6 ms/frame; the camera is 30 FPS.

## 4. Retune after the hardware upgrade (no guessing; every value below has a script)

1. Flash `firmware/RAVAN_Servo` (X = **D6**, Y1 = D10, Y2 = D11, neutral 90/90/90). Check the handshake: `python main.py --serial-ping`.
2. `python scripts/servo_jog.py` - confirm **X direction** (`SERVO_X_DIRECTION`, the -1 default is from the old rig and NOT verified) and
   the pan centre / end stops (`SERVO_X_CENTER/MIN/MAX`).
3. `python main.py --list-cameras` (new camera = the single external one), then `--probe-camera`; set `CAMERA_EXPOSURE` (0 = auto) so the
   FPS is steady.
4. `python scripts/tilt_step_test.py --yes` -> set `SERVO_DELAY_S` to the half-done time and `CAMERA_HFOV_DEG` from px/deg.
5. Servo speed: flash a slew-off test build (copy of `RAVAN_Servo` with `/*slew*/ 1800`), run `scripts/tilt_speed_test.py --yes`, flash the
   normal firmware back; set `MAX_SERVO_SPEED` to ~90 % of the slower direction.
6. Update `PLANT` in `scripts/tune_tilt.py` with the new delay / speed and run `python scripts/tune_tilt.py` and `... fast` and `... pursuit`;
   pick the most ROBUST setting (it must not hunt when the delay is 25 % longer than measured), not the fastest nominal one.
7. Rig checks: `scripts/find_target.py`, `scripts/stationary_test.py` (hands-off: settle, overshoot, 0.00 deg while locked), then a 2-minute
   `python main.py --model b --record --enable-motion` run analysed with `scripts/analyze_run.py`.
