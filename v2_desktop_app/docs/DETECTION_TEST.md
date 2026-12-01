# Detection-only baseline (integrated webcam -> CUDA YOLO -> boxes -> window)

Run it: `.venv\Scripts\python detection_test.py` (about 4 minutes; press **Q** in the window to stop; `--list-cameras` opens nothing;
`--frames 0 --tests live --sizes 640x384` runs the live window until you press Q).
Measured 2026-10-01 on the RTX 5070 Laptop GPU. Raw data: `docs/data/detection_test_run1.json`, `detection_test_run2.json`.

## Physically safe by construction
`detection_test.py` and every project module it imports (camera, inference, model_discovery, monitors, config, concurrency, detections, winutil and the
`scripts/eval_resolution.py` it lazily imports) contain **no serial / Arduino / servo / GPIO / trigger / tracker / controller code**. At start-up the test
statically scans that whole import graph and refuses to run on any hit (tested against a deliberately unsafe file: it caught `import serial`,
`import servo_controller`, `import RPi`, `Serial()`, `ser.write()`, `GPIO.setmode()`); at exit it re-checks `sys.modules`. Result of both runs: *none loaded*.

## What was used
| | |
|---|---|
| Webcam | **Integrated Camera** (USB VID 174F / PID 11B5, Windows removal policy 1 = built-in), OpenCV index 0. Identified by name + VID/PID + removal policy, **not guessed**. The external *Microsoft LifeCam Cinema* (index 2) and the virtual *Smart Connect Camera* (1) / *OBS Virtual Camera* (3) were never opened |
| Capture | MSMF + MJPG, 1280x720, newest-frame capture thread, buffer size 1 |
| Model | `E:\RAVAN\RAVAN_PC\models\ravan_custom\ravan_model.pt` (moved there from `models\ravan_model.pt` when the two-model layout was introduced; hash re-verified), SHA-256 verified = `my_model4.pt` (source of `my_model3_ncnn_model`); PyTorch `.pt` (Ultralytics 8.3.78 YOLO11n detect); classes `{0: Foe, 1: Friendly}`; no substitute model exists in the code path |
| GPU | NVIDIA GeForce RTX 5070 **Laptop** GPU, PyTorch 2.11.0+cu128, compute capability 12.0, real kernel launch OK, `cuda:0`, FP16 (model dtype float16 verified), CUDA-graph + channels_last |

## Results (640x384 unless stated)
| metric | value |
|---|---|
| Camera capture FPS (MSMF MJPG) | 30.0 average, but **intermittently drops to 14.7 FPS** (see below); ~1 dropped frame every few seconds (65 ms gaps), so 1% low is ~15 even at 30 |
| Inference latency in the live pipeline | **2.2 ms** mean (min 1.7, max 6.8): preprocess 1.1 (CPU copy + H2D + GPU letterbox) + YOLO forward 1.05 (GPU) + postprocess 0.25 |
| Capture -> detections (TEST 2) | **2.3 ms** mean; frame age at pick-up 0.15 ms mean / 0.32 ms p99; **0 stale frames, no queue**; loop idle 94% (waiting for the camera) |
| **Inference ceiling** (same frame back-to-back, not camera-limited) | **549 FPS** at 640x384 (672 at 512x288, 489 at 640x640); 1.8 ms/frame, GPU ~70-78% at 2.3-2.4 GHz, CPU ~80-96% of one core (single Python thread) |
| TEST 2 minimal (no drawing, no window) | 30.0 FPS, camera-limited; CPU ~10% of a core, GPU ~10% (1.35 GHz) |
| TEST 1 live window, camera at 30 FPS (run 1) | **30.0 FPS** (640x384 and 640x640), draw + imshow + waitKey = 2.3 ms/frame |
| TEST 1 live window, camera at 14.7 FPS (run 2) | 14.7 FPS, camera-limited (see below) |
| Display ceiling (inference + boxes + imshow back-to-back) | **~76 FPS** (75.2-76.7 at the three sizes); `waitKey(1)` is ~10 ms of the ~13 ms loop, drawing 0.4 ms, `imshow` 0.5 ms |

| input | ceiling FPS | infer ms (avg/min/max) | TEST2 FPS (cam) | detection AP50 recorded images train / held-out |
|---|---:|---|---|---|
| 512x288 | 672 | 1.48 / 1.29 / 2.55 | 30.0 (30.0) | 0.93 / 0.43 |
| **640x384** | **549** | 1.82 / 1.48 / 21.7 | 30.0 (30.0) | 0.91 / **0.61** |
| 640x640 | 489 | 2.04 / 1.72 / 3.19 | 30.0 (30.0) | 0.91 / 0.56 |

Detection correctness is checked per size on the labelled project images in the same run; 640x384 keeps the best held-out AP50 and is recommended
(same conclusion as `docs/BENCHMARKS.md`). The 23-box held-out set is small: differences between sizes are within noise.

## The main bottleneck is the webcam, not the GPU
* Inference + postprocessing use ~2.3 ms of a 33 ms frame (7%). The RTX 5070 can run this detector at ~550 FPS; the webcam supplies 30 (or 14.7).
* **Backend matters:** on this webcam MSMF + MJPG delivers **30.1 FPS**, DirectShow only **20.5-25.5 FPS** (YUY2 20.6). `config/ravan.toml` therefore now
  defaults to `CAMERA_BACKEND = "msmf"` (it was `dshow` when this baseline was measured), and `CAMERA_INDEX = -1` makes the main program pick the
  integrated webcam with the same name/VID/PID/removal-policy logic as this test (`camera_discovery.py`).
* **Intermittent 30 <-> 14.7 FPS state.** In run 1 the camera delivered 15 FPS for ~75 s and then 30; in run 2 it delivered 30 in every window-less test and
  14.7 in every live-window test. I could **not** establish the trigger. Ruled out by direct experiments: GPU/CPU load (30 FPS under flat-out inference), a window
  by itself (static or live window: 30 FPS), single-loop vs inference-thread + display-thread structure (30 FPS both), Python GIL starvation by `imshow`/`waitKey`
  (other-thread wake lateness 0.5 ms, same as no window), other apps using the camera (Windows records none), light while idle (brightness steady ~126 and 30 FPS for
  100 s), power state (AC, High performance plan, 100% DPI). Webcam low-light frame-rate fallback is the usual cause of this behaviour but is **not proven here**.
  Every test therefore prints the camera's own FPS *during that test* and tags camera-limited results.
* **Does OpenCV rendering limit performance?** Not at 30 FPS: when the camera was at 30 FPS the live window ran 30.0 FPS (2.3 ms/frame of UI work). In a back-to-back
  test the window loop tops out at ~76 FPS because of `waitKey(1)` (~10 ms), which would cap a 90-120 FPS camera. For the real RAVAN pipeline the display runs on the
  main thread while inference runs on its own thread, so UI cost never delays inference or servo commands.

## Camera/display facts worth knowing
Display panel: 2560x1600 @ 165 Hz driven by the NVIDIA GPU. The laptop was on AC, High performance plan.
