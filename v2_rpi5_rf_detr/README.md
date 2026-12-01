# RAVAN RF-DETR on Raspberry Pi 5

The RAVAN app's vision path (RAVAN_App `main.py --model b`) ported to a Raspberry Pi 5. It runs the same RF-DETR model, the same
colour-resolved Foe/Friendly classes and the same 0.80 confidence rule. It uses the same OC-SORT target state machine, the same HUD and
the image-space path prediction (+100/+200/+300 ms). No Arduino, serial, servo, trigger or other hardware code is included.

## 1. Requirements
* Raspberry Pi 5 (4 GB is enough: the app peaks around 360 MB), **64-bit** Raspberry Pi OS (Bookworm or Trixie), internet for the first setup.
* Active cooler strongly recommended: inference keeps all 4 cores busy, and a throttled Pi gets slower.
* Python 3.11+ (preinstalled). No CUDA, no PyTorch. `setup.sh` installs onnxruntime, opencv-python, numpy and lapx from prebuilt aarch64 wheels.

## 2. One-time setup
```bash
cd rpi5_rf_detr
chmod +x setup.sh
./setup.sh
```
It creates `.venv/` inside this folder, verifies the model file's SHA-256 and ends with `SELFTEST PASSED`. The selftest compares the
detections on 6 bundled held-out frames with those of the current PC app. It may ask for `sudo` once if `python3-venv`, `libgl1` or
`libglib2.0-0` are missing (Pi OS Lite).

## 3. Run
```bash
./run.sh                    # camera + window.  R reset tracker, D debug overlay, P snapshot, Q quit
./run.sh --no-display       # headless (automatic over SSH / without a desktop)
./run.sh --benchmark        # MEASURED speed on your Pi -> output/benchmark_*.json
./run.sh --source clip.mp4  # replay a video instead of the camera
```
Settings live in `config/ravan.toml`, or use `--set KEY=VALUE`. All paths are relative to this folder, so it works for any user and any location.

## 4. Camera
* **USB webcam** (default, as on the PC): `CAMERA_BACKEND = "v4l2"`, `CAMERA_INDEX = -1` picks the single USB webcam and refuses to guess
  if there are several (`./run.sh --list-cameras`). Requested mode: 1280x720 @ 30, MJPG, fixed exposure 1/64 s (same as the PC).
* **Raspberry Pi camera module (CSI)**: set `CAMERA_BACKEND = "rpicam"`. Frames come from `rpicam-vid` (preinstalled), with the same size, FPS and exposure.

## 5. Expected behaviour
Same as the PC app's camera view: boxes with class and confidence, the locked target (ACQUIRING / TRACKING / TARGET_LOST / REACQUIRING),
the body centroid, the predicted path, and the **measured** pipeline FPS (never a fixed number). Only detections >= 0.80 are tracked.
The difference is speed. See 6 and 7.

## 6. Accuracy and benchmark results
**Not yet run on a real Raspberry Pi.** Everything below was measured on the development PC (Windows, Intel Core Ultra 9 275HX CPU,
GPU unused). The Pi numbers are estimates. Run `./run.sh --benchmark` on the Pi to get the real ones.

**Accuracy.** 2,452 distinct held-out webcam images (session 1, take 2: still / slow / fast / empty, bright / dim; never trained on),
scored at the app's 0.80 threshold against the hand labels and against the current PC app (CUDA FP16):

| variant | recall | empty-scene false alarms | same detections as PC | only PC / only this | max conf diff | PC CPU ms (4 thr) |
|---|---|---|---|---|---|---|
| **PC app (CUDA FP16)**: reference | 0.684 | 0 / 614 | 959 | - | - | 5.8 (GPU) |
| **Pi default: FP32 @ 512** | **0.684** | **0 / 614** | **958** | 1 / 0 | 0.007 | 179 |
| opt-in: INT8 @ 512 | 0.691 | 0 / 614 | 944 | 15 / 17 | 0.079 | 90 |
| not shipped: FP32 @ 448 / @ 384 | 0.677 / 0.679 | 0 | 924 / 916 | 35-43 / 30-31 | 0.08-0.12 | 138 / 101 |
| not shipped: INT8 @ 448 / @ 384 | 0.663 / 0.672 | 0 | 914 / 905 | 45-54 / 30 | 0.09-0.11 | 67 / 49 |

* The default (FP32 @ 512) is the PC model. Recall, false alarms and box positions are the same: 958 of 959 detections match, and the
  one difference sits at the 0.80 threshold. Selftest: max confidence difference 0.0002.
* INT8 halves the compute. Recall and false alarms stay the same overall, but about 3 % of individual detections differ from the PC (one
  Foe/Friendly flip). It is not the default because it changes behaviour. Use it with `./run.sh --set 'MODEL_PATH="models/ravan_model_b_int8.onnx"'`.
* Smaller input sizes (448 / 384) change 4-6 % of detections and lose recall. They are not included.
* The tracker, path prediction and HUD give byte-identical results to the PC on the same detections.

**Speed (estimate).** The model costs 6.5x YOLOv8n on the same CPU. Scaled by the published Pi 5 time for YOLOv8n through ONNX
(about 173 ms):

| | per frame on Pi 5 (est.) | FPS on Pi 5 (est.) |
|---|---|---|
| FP32 @ 512 (default) | ~1.1 s | **~0.9** |
| INT8 @ 512 (opt-in) | ~0.6 s | ~1.8 |

Memory: peak RSS 360 MB (FP32) / 280 MB (INT8), well inside 4 GB. The camera still runs at 30 FPS. The pipeline always takes the newest frame
(no queue), so latency is one inference, not a backlog.

## 7. Limitations (unavoidable)
* **30 FPS is not reachable with this model on a Pi 5.** RF-DETR Small at 512 is a transformer at about 6.5x YOLOv8n's compute. The
  Pi's 4 Cortex-A76 cores need about 1 s for it, so 30 FPS would need about 34x more speed. Even INT8 at 384 (which changes detections)
  is estimated at about 3 FPS. The limit is CPU compute for the network itself: pre-processing, post-processing and tracking take under 5 % of each frame.
  30 FPS would need an accelerator such as the Raspberry Pi AI HAT+ (Hailo-8, which needs a model conversion) or a much smaller detector.
  Both are model changes and were deliberately not made.
* **Tracking is tuned for 30 FPS.** The same logic at about 1 FPS behaves differently. A target is confirmed after 3 of 5 processed frames
  (about 3 s here, 0.1 s on the PC). It is dropped after 0.5 s without a detection, which is one missed frame here. A moving rocket also
  jumps further between frames than the gates allow. Still or slow targets are tracked; fast ones mostly show as detections without a lock.
  `COAST_TIME_S` and `ACQUIRE_HITS` / `ACQUIRE_WINDOW` in `config/ravan.toml` can be relaxed, but that changes behaviour, so the PC values are kept.
* The predicted path and its speed are computed from frames about 1 s apart, so they are coarse.
* A Pi without active cooling throttles under this load and gets slower. `./run.sh --benchmark` reports the temperature and throttle flags.

## Files
`main.py`, `pipeline.py`, `tracker.py`, `camera.py`, `config.py`, `detr_inference.py`, `diagnostics.py`, `aiming.py` are ports of the PC modules,
with the hardware parts removed and CUDA replaced by ONNX Runtime.
`hud.py`, `display.py`, `path_prediction.py`, `concurrency.py` and `detections.py` are unchanged copies. `ocsort/` holds Ultralytics 8.4.171's
OC-SORT, vendored without PyTorch. Replaying 4,904 tracker observations gave byte-identical results to the PC. `models/` holds the ONNX export of
`models/model_b/ravan_model_b.pth` (source SHA-256 `49cab635…`) plus its metadata. `tools/` contains PC-side scripts only: the export and
the accuracy comparison.
