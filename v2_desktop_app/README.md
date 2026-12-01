# RAVAN PC - autonomous aerial threat detection / tracking (Windows + NVIDIA CUDA)

```
USB camera -> PC -> CUDA YOLO -> tracker / controller -> USB serial -> Arduino -> 3 servos
```

Refactor of the original Raspberry Pi system (`RAVAN.py`, `trig.py`, `Servo control.ino`). The custom trained model and class mapping
are preserved; the Pi-specific parts (GPIO, Picamera2, `/dev/ttyUSB1`, NCNN-on-CPU) are gone; the Arduino remains the servo controller.
What was wrong with the old code and how each point was handled: [docs/AUDIT.md](docs/AUDIT.md).

> **Status: validated in software only.** 193 automated tests, a firmware cross-check against the compiled C++, a closed-loop simulation,
> fault-injection tests and GPU benchmarks have run. **No physical servo, camera or Arduino has been driven.** Servo gains and
> mechanical limits are unvalidated defaults: do the controlled bring-up below.

## 1. What you need

| | |
|---|---|
| OS / Python | Windows 10/11, Python 3.10-3.12 (tested 3.11.9) |
| GPU | NVIDIA with a recent driver. Tested: RTX 5070 Laptop (compute capability 12.0), driver 592.01 |
| PyTorch | **CUDA 12.8 build** (`torch 2.11.0+cu128`). RTX 50-series (Blackwell) needs >= cu128: older builds report "CUDA available" and then fail with *no kernel image is available* |
| Libraries | ultralytics 8.4.171, opencv-python 4.12, pyserial 3.5, numpy < 2.3, scipy, lapx, psutil, nvidia-ml-py (see `requirements.txt`) |
| Arduino | Uno/Nano class board (assumed), IDE with the standard `Servo` library |
| Servos | 3, powered from an **external** supply, ground shared with the Arduino: [docs/RAVAN_3_Servo_Arduino_Wiring.pdf](docs/RAVAN_3_Servo_Arduino_Wiring.pdf) |

The original machine had a `cu124` PyTorch that cannot run a single kernel on this GPU. Nothing in your global Python was touched: everything
lives in `RAVAN_PC\.venv`.

## 2. Install

```powershell
cd E:\RAVAN\RAVAN_PC
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Dev     # creates .venv, installs requirements, runs --check
```

`-Dev` adds pytest/mypy/ruff/reportlab. The PyTorch wheel is ~2.6 GB. If pip stalls on a slow link (it did here), download the wheel with a
resumable `curl -L -C - -o torch.whl https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl`
and `.venv\Scripts\python -m pip install torch.whl`, then re-run the script.

Check the environment (opens **neither** camera nor serial port):

```powershell
.venv\Scripts\python main.py --check
```

It reports CUDA availability **by launching real kernels**, GPU name, compute capability, PyTorch/CUDA/cuDNN versions, driver, model device
and dtype, FP16 availability and use, network input size and the actual inference backend (e.g. `CUDA-graph replay / channels_last / FLOAT16`).
CUDA is mandatory: with `DEVICE="cuda"` the program refuses to start rather than silently running on the CPU.

## 3. The model

**Model A** = `models/ravan_custom/ravan_model.pt` is the **same custom model** the old code used: a copy of `E:\RAVAN\yolo\my_model4.pt`, from which
`my_model3_ncnn_model` was exported (verified weight-by-weight, 87/87 convolution tensors identical; there is no `my_model3.pt`).
Classes read from the checkpoint: `{0: Foe, 1: Friendly}`. Evidence, training facts and the model files that look similar but are *not*
the one: [models/ravan_custom/MODEL_PROVENANCE.md](models/ravan_custom/MODEL_PROVENANCE.md).
**Model B** (a separate fast detector, detection-test only) lives in `models/fast_detector/`; the two folders never share files ([models/fast_detector/PROVENANCE.md](models/fast_detector/PROVENANCE.md)).

Find and identify model files (never picks one silently, never copies/overwrites anything):

```powershell
.venv\Scripts\python main.py --discover-models [--search D:\other\folder]
.venv\Scripts\python main.py --adopt-model path\to\best.pt      # copies to models\ravan_custom\ravan_model.pt, refuses to overwrite
```

If `MODEL_PATH` is missing the program lists the candidates and stops. Metadata is read without executing any code from the file.

## 4. Configure

Everything is in [config/ravan.toml](config/ravan.toml); relative paths are relative to the project folder. Keys are upper-case
(`MODEL_PATH`, `CAMERA_INDEX`, `INFERENCE_WIDTH`, `SERIAL_PORT`, `KP_X`, `DEADBAND_X`, `MAX_SERVO_SPEED`, `TRACKER_TYPE`, ...).
Unknown keys, wrong types and inconsistent values are reported together, e.g. `python main.py --set KP_X=2.0 --set SERIAL_PORT=COM5`.

* **Camera:** `CAMERA_INDEX = -1` (default) means *auto: the integrated webcam*. It is identified by device name + USB VID/PID + the Windows
  removal policy (built-in vs removable), never by guessing an index, so a plugged-in external webcam or a virtual camera (OBS, Smart Connect)
  can no longer be picked by accident; if no single integrated camera is found it stops with a list instead of choosing. Set a number to force
  one. `python main.py --list-cameras` shows every camera and what auto would pick (**opens nothing**).
  `CAMERA_BACKEND = "msmf"` (default; `dshow`, `any`): on this PC's webcam MSMF + MJPG delivers 30.1 FPS and DirectShow only 20-25.
  `CAMERA_FOURCC=MJPG`, 1280x720 @ 30. If the camera delivers another size, the real size is used (no stretching, unlike the old code).
  Measure what your camera really delivers: `python main.py --probe-camera` (**turns the camera on**).
* **COM port:** `SERIAL_PORT="auto"` picks the single Arduino-like USB-serial port (Bluetooth ports are ignored) or fails with a list;
  or set `COM5`. `python main.py --list-ports`. Close the Arduino IDE serial monitor first.
* **Lens:** `CAMERA_HFOV_DEG` (assumed 65) only scales the loop gain; set it to your lens for correct angles.

## 5. Arduino

1. Open `firmware/RAVAN_Servo/RAVAN_Servo.ino` in the Arduino IDE (it includes `ravan_core.h`), select your board, flash.
   Compiles for Uno and Nano (6.7 KB flash, 0.5 KB RAM, checked with `arduino-cli`). **Do not** flash the old `Servo control.ino`: the PC
   program refuses to start without the RAVAN handshake.
2. Wire per the PDF. Pins: **X = D10, Y1 = D9, Y2 = D11** (as in the original sketch). The X/Y1/Y2 *roles* are inferred from how the
   original Python drove them; confirm them physically (section 8).
3. Protocol and firmware behaviour: [docs/PROTOCOL.md](docs/PROTOCOL.md). The firmware also still accepts the old `1<deg>\a` commands.
4. **Opening the serial port resets the Arduino, which moves the servos to the neutral pose (X 100, Y1 80, Y2 100).** Keep the mechanism clear.

Safe latency test (sends only PING packets, cannot move servos): `python main.py --serial-ping`.

## 6. Run

| command | what it does |
|---|---|
| `python main.py --mock` | full pipeline on recorded images + a **mock Arduino**. Nothing real is touched. Good first run |
| `python main.py --mock-serial` | **real camera**, mock Arduino: test detection/tracking with zero risk to hardware |
| `python main.py --no-serial` | real camera, no serial port opened at all (vision only) |
| `python main.py` | real camera + real Arduino. Servos stay still until you press **e** |
| `python main.py --enable-motion` | starts with motion already enabled (use only after calibration) |
| `python main.py --debug` | debug overlay: FPS (pipeline/camera/display), GPU, latencies, serial rate/latency, target class/conf/id/centre, X/Y1/Y2 angles, resolutions |
| `python main.py --trace` | per-frame CSV in `output/` (target, error, angles, latencies) for tuning |
| `python main.py --no-display` | headless |

Window keys: **e** enable/disable servo motion (disabling stops immediately) | **h** return to centre | **d** debug overlay |
**m** manual control on/off | **f** fire | **r** reload | **a** automatic shooting on/off | **ENTER** trigger toggle | **p** snapshot | **q** / Esc quit.

* **M - manual control.** Automatic tracking and automatic shooting stop; the **arrow keys** turn the gimbal (tap = 0.5 deg,
  hold = 30 deg/s after 0.25 s, **SHIFT** = fine: 0.1 deg / 6 deg/s). Detections stay on screen, plus the point where a shot would
  land at the target's measured range, an arrow from it to the target, the arrow keys to press lit around the reticle and the turn in
  degrees (`RIGHT 3.2  DOWN 1.1`). Within 0.75 deg on both axes with the gimbal still it reads **ON TARGET - PRESS F**.
  Arrows are ignored while a round is being loaded. M again = back to automatic tracking.
* **F - fire.** Trigger 40 -> 90 (release) if it is locked, in any mode. Pan / tilt do not move and nothing reloads: the trigger stays
  at 90 until R. F with an empty trigger does nothing.
* **R - reload.** Pan / tilt -> 90, trigger 90 (load) for **6 s** with detection off, then locks at 40. If a target was measured within
  3 s before R, the gimbal then drives back to the pose it was tracked from. R while the trigger is **locked** would release the
  round, so it needs a second R within 2 s (`RELOAD_CONFIRM_WHEN_LOADED`).

Settings: `TRIGGER_STARTUP_HOLD_S` (reload time), `RELOAD_*`, `MANUAL_*` in `config/ravan.toml`.
Ctrl+C also shuts down cleanly. Logs go to `logs/`.

States shown on screen: SAFE_IDLE (a fault is active: no motion), SEARCHING, ACQUIRING (candidate seen, servos still do **not** move),
TRACKING, TARGET_LOST (servos hold, looking near the last position), REACQUIRING.

## 7. Benchmark mode

```powershell
.venv\Scripts\python main.py --benchmark --bench-seconds 20 --bench-fps 30     # files + mock Arduino: nothing can move
.venv\Scripts\python main.py --benchmark --source camera                       # real camera capture FPS (opens the camera, still mock serial)
```

Reports average FPS, 1% / 0.1% low, camera/capture FPS, preprocessing / inference / postprocessing / tracking / control / servo-command /
end-to-end latency (mean, p50, p95, p99, max), GPU utilisation, clocks, power (NVML) and CPU. Model load and CUDA warm-up are excluded.
Results measured on this PC: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (about 380 FPS flat out; 30/60/120 FPS sustained with zero stale
frames; capture->command ~2.9 ms at 30 FPS). The camera, not the software, limits FPS. Real camera and real USB-serial numbers
have **not** been measured.

### Detection-only webcam test (no Arduino, no serial, no servos)

```powershell
.venv\Scripts\python detection_test.py            # finds the INTEGRATED webcam, tests 3 inference sizes (~4 min), Q stops
.venv\Scripts\python detection_test.py --list-cameras   # opens nothing
```

It imports no serial/servo/GPIO/trigger code (verified by a built-in scan at start-up and at exit) and uses only the custom model on CUDA.

**Two detectors, switched at run time (still no Arduino/serial/servo):**

```powershell
.venv\Scripts\python detection_test.py --live        # window: ENTER = switch Model A <-> Model B, Q = quit; both models are preloaded on the GPU
.venv\Scripts\python detection_test.py --benchmark   # measures each model independently on the same camera / resolution / durations
```

Model A = the custom RAVAN detector (untouched). **RAVAN-trained Model B (RF-DETR-Small, 2026-10-02): `models/model_b/ravan_model_b.pth`, run from `.venv_train` with `--model-b models\model_b\ravan_model_b.pth`; see [docs/model_b/RUNNING_MODEL_B.md](docs/model_b/RUNNING_MODEL_B.md) and [docs/model_b/MODEL_B_REPORT.md](docs/model_b/MODEL_B_REPORT.md).** Without `--model-b`, Model B = a separate fast detector, by default a **generic COCO** model labelled `FAST GENERIC DETECTOR`
(it does not know Foe/Friendly). Both return the same `Detection` records. Method, measurements, the Model-B research and what must happen before this
touches the servos: [docs/TWO_MODEL_DETECTION.md](docs/TWO_MODEL_DETECTION.md).

Measured results and the main finding (the webcam, not the GPU, is the bottleneck; MSMF beats DirectShow on this camera): [docs/DETECTION_TEST.md](docs/DETECTION_TEST.md).

Hardware survey (`python main.py --check`: CPU topology, the firmware-vs-OS core-count warning, GPU/PCIe/power) and two measured experiments in using spare
capacity (a Windows scheduling profile and flip/multi-scale test-time augmentation; neither helped, so neither is enabled): [docs/HARDWARE_TUNING.md](docs/HARDWARE_TUNING.md).

## 8. Controlled hardware bring-up (do this in order)

1. `--check`, then `--mock` (watch the overlay, press `d`).
2. Flash the firmware, wire the servos **with horns/linkages removed**, power the servo supply after USB.
3. `--serial-ping` (no motion), then `scripts\servo_jog.py` (**moves servos**, asks for a typed `YES`, slow, bounded): confirm which servo is
   X / Y1 / Y2, set `SERVO_X_DIRECTION` (default -1: angle falls when the target is right of centre), `SERVO_Y_DIRECTION` (default +1),
   `SERVO_Y2_INVERT/OFFSET_DEG`, and the real end stops (`SERVO_*_MIN/MAX`, a few degrees inside them). The firmware limits are X 5-175,
   Y1/Y2 25-155; the PC refuses to start if its limits are wider.
4. `python main.py --mock-serial` with the real camera; check detections and the Foe lock.
5. `python main.py`, press **e** with a target in view. Start with `--set KP_X=1.5 --set KP_Y=1.5 --set MAX_SERVO_SPEED=40`, raise gradually. Guidance
   from simulation (assumed plant): KP 3 stays stable up to ~250 ms of measurement latency, KP >= 6 starts oscillating there. If it oscillates, lower
   `KP_*` first, then `SERVO_DELAY_S`/`FEEDFORWARD_GAIN`. `--trace` gives the data.

Safety limits and layers: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#safety-layers). Software cannot replace a hardware cut-off: put a physical
switch in the servo supply line if anything could be hurt.

## 9. Troubleshooting

| symptom | cause / fix |
|---|---|
| `CUDA is not usable ... no kernel image is available` | PyTorch without sm_120 kernels. Use the cu128 build (section 2) |
| `no Arduino-like serial port` / `ambiguous` | plug it in, or set `SERIAL_PORT=COMx` (`--list-ports`); Bluetooth COM ports are not Arduinos |
| `no RAVAN firmware answered` | wrong sketch flashed, serial monitor open, wrong port, wrong baud |
| `configured SERVO_X limits exceed the firmware hard limits` | narrow the PC limits or edit the limits in `RAVAN_Servo.ino` and re-flash |
| camera opens but is slow (5-15 FPS) | low light (webcam auto-exposure lowers its frame rate), YUY2 instead of MJPG, wrong backend: `--probe-camera`, try `CAMERA_BACKEND=dshow` |
| `CAMERA_INDEX=-1 (auto) could not identify the integrated webcam` | `python main.py --list-cameras` shows what was seen; set `CAMERA_INDEX` to a number to choose explicitly (auto never guesses) |
| `cannot open camera index N` | another program uses the camera (Teams, browser, OBS), or pick another `CAMERA_INDEX` |
| servo jitters / buzzes at rest | raise `DEADBAND_*`, check the common ground and the supply capacity |
| servo hunts / oscillates while tracking | lower `KP_*`, check `SERVO_DELAY_S` vs the real latency, mechanical backlash |
| moves the wrong way | flip `SERVO_X_DIRECTION` / `SERVO_Y_DIRECTION` |
| Y1 and Y2 push against each other | fix `SERVO_Y2_INVERT` / `SERVO_Y2_OFFSET_DEG`, mechanical linkage |
| target keeps switching | see [docs/TRACKER_EVALUATION.md](docs/TRACKER_EVALUATION.md); try `TRACKER_TYPE=bytetrack`; raise `ACQUIRE_HITS` / `RELABEL_CONFIRM_FRAMES` |
| detections weak / missed | the trained model is small (held-out recall ~0.4); it is a model limit, not a pipeline one |
| SAFE_IDLE on screen | the log line says why (camera stall, serial link, inference error) |

## 10. Tests and checks

```powershell
.venv\Scripts\python -m pytest tests -q        # 193 tests: protocol, firmware (compiled C++ vs Python mock + fuzz), controller + closed-loop sim,
                                               # tracker, trigger, serial with fault injection, GPU inference vs Ultralytics, full-pipeline faults
.venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m mypy <modules>
```

Other scripts: `scripts/bench_variants.py`, `scripts/eval_resolution.py`, `scripts/eval_trackers.py`, `scripts/make_wiring_pdf.py`,
`scripts/servo_jog.py`.

## 11. Known limits

See the final section of [docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md). The important ones: no hardware validation; the trained model's
recall on new photos is low; ambiguity when the target is hidden while another Foe passes the same spot; camera exposure/USB latency
and real serial latency not measured; the servo plant parameters used in simulation are assumptions.
