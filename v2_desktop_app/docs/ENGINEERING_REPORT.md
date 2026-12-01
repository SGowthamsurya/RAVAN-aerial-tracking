# RAVAN PC - engineering report

Date: 2026-10-01. Scope: refactor of `RAVAN.py`, `trig.py`, `Servo control.ino` into `E:\RAVAN\RAVAN_PC`.
**Hardware was not run: no camera, Arduino or servo was operated.** Every number below is labelled as measured, simulated or assumed.

## 1. What was wrong with the original code
Full list with line numbers: [AUDIT.md](AUDIT.md). The ones that matter most:
* Y error `(ymin + ymax/2) - H/2` (precedence bug): the vertical lock settled ~70-100 px above centre.
* `angley2` unassigned unless |error| > 35 px: `NameError` crash on the first Foe near the centre.
* Serial: 3 blocking transactions per Foe detection per frame, `while in_waiting<=0` with **no timeout** (a rejected command hangs forever),
  junk parsed as angle 0 by the Arduino (`"1abc"` moved X to 0 deg).
* Control gain `error/200` was per **frame** (tuned at ~5 FPS); at 30-40 FPS it would be 6-8x faster in real time (oscillation).
* No tracking: every Foe box in every frame drove the servos (two Foes = servo ping-pong). Trigger timer bugs (fired instantly after a Foe
  reappeared 10 s later), a 5 s blocking sweep, no cleanup (`GPIO.cleanup`, `ser.close`, camera release typo `'us b'`), no try/finally.
* Camera `cap.set()` results ignored; frame stretched to 1280x720.

## 2. Why it ran at ~5 FPS
Inference on a Raspberry Pi CPU (NCNN, 640x640) plus the blocking serial transactions, `waitKey(5)`, per-detection console prints and a
camera that was read inside the slow loop (stale frames). *Analysis from the code; the Pi was not available to measure.*

## 3. What was changed
New architecture (threads, latest-frame/latest-command mailboxes, GPU pipeline, tracker + state machine, time-based controller, checksummed
single-packet protocol, new firmware, safety layers, mock/simulation, benchmark and diagnostics): [ARCHITECTURE.md](ARCHITECTURE.md).

## 4-6. Model, format, GPU
* **Model:** `models/ravan_custom/ravan_model.pt` = copy of `E:\RAVAN\yolo\my_model4.pt` (SHA-256 `12a63ddd...acff`). It is the checkpoint behind
  `my_model3_ncnn_model` (87/87 fused conv tensors identical to the NCNN `.bin`). Not `my_model2.pt`. Classes `{0: Foe, 1: Friendly}`.
  YOLO11n detect, Ultralytics 8.3.78, trained 24 Feb 2025 (60 epochs, 640). Evidence: [../models/ravan_custom/MODEL_PROVENANCE.md](../models/ravan_custom/MODEL_PROVENANCE.md).
* **Format:** PyTorch `.pt` (the original NCNN export cannot be used by CUDA, but the original `.pt` exists, so nothing was converted or retrained).
* **GPU configuration:** `torch 2.11.0+cu128` (sm_120), FP16, CUDA-graph replay, channels_last, cuDNN benchmark, warm-up + capture before use,
  GPU letterbox/normalise, single D2H copy per frame. The pre-installed PyTorch (cu124) could not run any kernel on this GPU; a new venv fixed it.
  Network input 640x384 (chosen with data: [BENCHMARKS.md](BENCHMARKS.md) section 2).

## 7. Tracking algorithm
OC-SORT (Ultralytics >= 8.4.63) behind our own single-target state machine; ByteTrack as fallback. Chosen on synthetic evidence only:
[TRACKER_EVALUATION.md](TRACKER_EVALUATION.md). The state machine does more of the work than the backend and its bugs found by the evaluation were fixed.

## 8-9. Serial and servo-control architecture
Dedicated serial thread, latest-command-wins, one 3-servo checksummed packet (`M,seq,x,y1,y2*CS`), async telemetry/pong, optional ACK never awaited,
handshake + limit verification, reconnect with back-off, keep-alive/ping RTT: [PROTOCOL.md](PROTOCOL.md). Controller: world-angle Kalman, P + feed-forward,
soft deadband, speed/acceleration limits, anti-windup, explicit `VerticalMechanism` (mirrored Y2 = 180 - Y1 preserved and documented, jointly limited).

## 10. Camera architecture
Capture thread, newest-frame mailbox, DirectShow + MJPG default, real frame size respected, stall detection, reconnect, `winutil` 1 ms timer
(measured: `Event.wait(2 ms)` took 15.5 ms on Windows before the fix).

## 11. Safety improvements
Motion off at start; three clamp layers; fault -> SAFE_IDLE; watchdogs (camera, vision stall, link telemetry, firmware); fatal faults exit with
distinct codes; ordered idempotent shutdown; park on normal exit / hold on fault; trigger disabled by default with interlocks. Fault injection is tested
(camera loss, USB unplug/replug, transient and persistent inference errors, control fault, Ctrl+C, vision hang).

## 12. Files created
`RAVAN_PC/`: `main.py config.py camera.py inference.py tracker.py controller.py servo_controller.py pipeline.py protocol.py mock_arduino.py trigger.py
model_discovery.py diagnostics.py benchmark.py display.py detections.py concurrency.py winutil.py`, `config/ravan.toml`, `firmware/RAVAN_Servo/{RAVAN_Servo.ino,ravan_core.h}`,
`models/ravan_custom/{ravan_model.pt, ravan_model.provenance.json, MODEL_PROVENANCE.md}`, `models/fast_detector/`, `scripts/{setup_env.ps1, servo_jog.py, bench_variants.py, eval_resolution.py,
eval_trackers.py, make_wiring_pdf.py}`, `tests/` (13 files + `firmware_host/harness.cpp`), `docs/{AUDIT, ARCHITECTURE, PROTOCOL, TRIGGER, TRACKER_EVALUATION,
BENCHMARKS, ENGINEERING_REPORT}.md`, `docs/RAVAN_3_Servo_Arduino_Wiring.pdf`, `docs/data/*.json`, `docs/legacy/` (the three original files, untouched),
`requirements*.txt`, `pyproject.toml`, `README.md`. The originals in `E:\RAVAN` were not modified; the one new model file is a copy.

## 13-15. Install, run, benchmark
See [../README.md](../README.md) sections 2, 6, 7.

## 16. Expected performance
The camera sets the FPS (30 FPS typical for 720p MJPG); the software has headroom for 120+. Capture -> command latency ~3 ms plus camera exposure/USB
(not measurable by software) and servo mechanics. Smooth, stable motion depends on the real mechanism; unvalidated.

## 17. Measured performance (this PC, no camera, mock Arduino)
| | |
|---|---|
| flat-out capacity | **382.7 FPS** avg, 1% low 204.8 |
| paced 30 / 60 / 120 FPS | exactly 30.0 / 60.0 / 120.0 FPS, **0 stale frames**; 1% low 27.4 / 48.8 / 88.8 |
| `infer()` | 2.2 ms mean at 30 FPS (p99 3.2); 1.56 ms at full clocks |
| capture -> command | **2.9 ms** mean, p99 4.2, max 7.9 at 30 FPS |
| tracking / control | 0.49 ms / 0.04 ms |
| GPU / CPU at 30 FPS | 9% / 11% of one core |
| eager -> CUDA graph | forward 5.3 -> 0.94 ms; `infer()` 6.1 -> 1.56 ms |

The "30-40+ FPS" target is **met by the software with large margin on the synthetic/file source**. Whether the real camera delivers it is untested.

## 18. Remaining limitations (not hidden)
1. **No hardware validation.** Camera FPS/latency, real USB-serial latency (use `--serial-ping`), servo response, gains, limits, X/Y1/Y2 physical roles and
   direction signs are untested. Defaults are conservative guesses; motion starts disabled.
2. **Arduino board and servo models are unknown.** Firmware compiled for Uno/Nano against a stub `Servo.h` (the CLI had no Servo library); the real
   library was not available to compile against here. Wiring PDF values depending on servo models are marked `[SERVO MODEL]`.
3. **The model is weak on new photos** (held-out recall 0.26-0.57 at every size; trained on ~160 images). Retraining is out of scope.
4. **Ambiguous re-acquisition:** if the target is hidden while another Foe passes the same spot, the system follows the intruder ~17% of the time (synthetic).
   No appearance cue exists. In a one-object scene the tracker adds nothing over the continuity logic (slightly worse retention, 96.6-97.3% vs 98.5%).
5. **Tracker choice rests on synthetic data.** OC-SORT is newer in Ultralytics than ByteTrack. Camera-motion compensation (BoT-SORT/TrackTrack) was not evaluated.
6. **Controller results are simulation only**; the plant (80 ms measurement latency, 60 ms servo lag, 240 deg/s) is assumed. `CAMERA_HFOV_DEG`
   (65) and `SERVO_DELAY_S` (0.08) are assumptions to calibrate.
7. **Trigger:** what it physically actuates is unknown; shipped disabled and untested on hardware. A software "armed" flag is not a safety system.
   The optional trigger servo pin 6 is an assumption from commented-out code and is not in the 3-servo wiring.
8. Laptop GPU: it downclocks at low load (1.4 GHz at 30 FPS) and may throttle under sustained load; not tested over long runs/thermals.
9. Only one machine/OS tested; `--probe-camera`, display window and keyboard handling were not exercised interactively (the overlay was rendered to an image and inspected).

## Assumptions made
* The camera is mounted on the pan/tilt platform (eye-in-hand, closed loop): inferred from the incremental `angle -= error/200` law.
* X = pin 10 (command 1), Y1 = pin 9 (2), Y2 = pin 11 (3) from the Arduino code; their physical axes inferred from the Python code.
* Y2 = 180 - Y1 with neutrals 80/100 (original start pose) is the intended mirror mechanism.
* Original sign conventions kept (X falls when the target is right of centre; Y1 rises when below).
* PC X limits narrowed to 10-170 (original 0-180) and firmware X to 5-175 for end-stop margin; Y 25-155 kept.
* The target is `Foe`; `Friendly` (and `Friend`) never command servos and inhibit the trigger.
* Windows + Python 3.11 with DirectShow/MJPG is the right camera path for a USB webcam.
* The benchmark images (phone photos of the toy rockets) stand in for camera frames.
