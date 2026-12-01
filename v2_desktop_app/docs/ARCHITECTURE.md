# Architecture

```
USB camera
   |  CameraCapture thread  (camera.py)          reads as fast as the driver delivers, keeps ONLY the newest frame
   v
LatestSlot  (concurrency.py)                      overwrite, never queue: stale frames are dropped, not processed
   |
   v   vision thread (pipeline.py)               never waits for serial or display
GPUInference (inference.py)   upload (pinned) -> GPU letterbox/normalise/FP16 -> CUDA-graph forward -> top-K -> ONE D2H copy -> NMS
   |
   v
TargetTracker (tracker.py)    OC-SORT backend + deterministic selection + state machine
   |                          SAFE_IDLE / SEARCHING / ACQUIRING / TRACKING / TARGET_LOST / REACQUIRING
   v
TargetController (controller.py)   world-angle Kalman -> P + feed-forward -> speed/accel limit -> VerticalMechanism -> ServoAngles
   |   (+ TriggerLogic, trigger.py: decision only, optional, off by default)
   v
ServoController.publish()  (servo_controller.py)   latest-command-wins slot; never blocks
   |
   v   serial-io thread
checksummed packet  M,seq,x,y1,y2*CS  --USB--> Arduino firmware (ravan_core.h) --> 3 servos
   ^                                              status / pong lines come back asynchronously, nothing waits for them
main thread: display (cv2.imshow must stay on one thread), keys, watchdogs, ordered shutdown
```

## Threads

| thread | job | blocks on |
|---|---|---|
| `camera-capture` | `cap.read()` in a loop, publish newest frame | the camera only |
| `vision` | infer -> track -> control -> publish | the newest frame (0.05 s timeout) |
| `serial-io` | send newest command, read telemetry, ping, reconnect | nothing (1 kHz poll) |
| `trigger-sequencer` | run a trigger sequence, abortable (only if enabled) | its own dwell timer |
| `gpu-monitor` / `cpu-monitor` | benchmark statistics only | - |
| main | window, keys, watchdogs, shutdown | the display slot (20 ms) |

Hand-offs are single-slot mailboxes (`LatestSlot`) or lock-guarded latest-value fields. There is no unbounded queue anywhere.

## Control law (controller.py)

1. Bounding-box centre `cx = (xmin+xmax)/2`, `cy = (ymin+ymax)/2` (the old code's Y centre was `(ymin + ymax/2)`: a precedence bug that
   biased the vertical lock by `ymin/2` px). Error = centre - frame centre, in CAMERA pixels (boxes are un-letterboxed on the GPU).
2. Pixel -> angle with a pinhole model (`CAMERA_HFOV_DEG`, atan), added to the camera's known pointing at capture time
   (`SERVO_DELAY_S` before) -> **target in world angles**.
3. Constant-velocity Kalman filter (position + velocity) with outlier gating (innovation > max(8 deg, 5 sigma) is ignored unless it persists).
4. Predict forward by (frame age + `SERVO_DELAY_S` + `PREDICTION_LEAD_S`); error vs the angle last commanded; soft deadband
   (`DEADBAND_X/Y`, no jump at the edge).
5. `velocity = KP * error + FEEDFORWARD_GAIN * target_velocity` (feed-forward only when statistically significant: after >= 5 updates and above
   1.5 sigma of its own uncertainty), then **speed limit -> acceleration limit -> integrate -> clamp**. The commanded angle is continuous:
   one bad detection changes the velocity by at most `MAX_SERVO_ACCELERATION * dt`.
6. `VerticalMechanism`: tilt is Y1; `Y2 = Y2_CENTER + s*(Y1 - Y1_CENTER) + offset` (`s = -1` mirrored, the original `180 - Y1`); tilt is limited to the
   range where BOTH servos are inside their own limits, so they cannot fight each other.

Why world angles: the camera sits on the gimbal, so image position mixes target motion and our own motion. In the world frame a P law
alone lags a constant-velocity target by `v/Kp`; the feed-forward removes that lag. Everything is time-based (dt from timestamps), so
behaviour does not change with frame rate (the original `error/200` gain was per FRAME, tuned at ~5 FPS).

**Simulation only (`tests/sim.py`, assumed plant: 80 ms measurement latency, 20 ms command latency, 60 ms servo lag, 240 deg/s slew):**
20 deg step settles in ~1.1 s with 0% overshoot at 15/30/60 FPS alike; moving target (15 deg @ 0.25 Hz) RMS error 3.1 deg with feed-forward
vs 5.5 deg without; stable with up to 250 ms measurement latency at KP = 3 (KP >= 6 oscillates there); a centred target with 4 px detector noise moves the
command < 0.1 deg. These show the algorithm behaves; the gains still have to be tuned on the real mechanism.

## Safety layers

1. Controller: velocity/acceleration limits, anti-windup clamp, non-finite input = `ControlError` (fatal, not silent).
2. `ServoController`: every angle clamped to the configured limits right before encoding, NaN/inf refused, no motion packet unless the
   handshake succeeded **and** the configured limits lie inside the firmware's reported limits.
3. Firmware: hard limits, whole-packet rejection, 240 deg/s slew limit, 1 s watchdog (hold), pre-positioned servos at boot.
4. Pipeline: motion OFF at start (`e` to enable); any camera/serial/GPU/control fault -> SAFE_IDLE (no new commands, firmware told to hold);
   fatal faults stop the program with a distinct exit code (2 camera, 3 inference, 4 control, 5 serial); ordered idempotent shutdown
   (trigger -> vision -> park/hold -> serial -> camera -> windows -> engine); normal exit parks at the neutral pose, a fault exit holds.

## Files

`main.py` CLI | `pipeline.py` orchestration | `config.py` + `config/ravan.toml` settings | `camera.py` | `inference.py` | `detections.py` |
`tracker.py` | `controller.py` | `servo_controller.py` | `protocol.py` | `mock_arduino.py` | `trigger.py` | `model_discovery.py` |
`diagnostics.py` | `benchmark.py` | `display.py` | `winutil.py` | `firmware/RAVAN_Servo/` | `scripts/` | `tests/` | `docs/`
