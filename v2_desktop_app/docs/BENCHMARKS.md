# Benchmarks (measured on this PC, 2026-10-01)

Hardware: **NVIDIA GeForce RTX 5070 Laptop GPU** (compute capability 12.0, 8 GB, 36 SMs, driver 592.01), Windows 11, Python 3.11.9,
PyTorch 2.11.0+cu128, Ultralytics 8.4.171, OpenCV 4.12. Model: `models/ravan_custom/ravan_model.pt` (YOLO11n, FP16).
Raw data: `docs/data/*.json` (and `python main.py --benchmark` writes new ones to `diagnostics/`).

**What was NOT measured (no hardware was run): real camera capture FPS and exposure/USB latency, real Arduino/USB-serial latency,
servo motion.** All "latency" below starts when the frame arrives in the capture thread; everything before that (sensor exposure,
USB transfer, driver) is invisible to software and is typically tens of milliseconds on webcams.

## 1. Where the time went, and what fixed it (`scripts/bench_variants.py`, 640x384, 400 frames)

| variant | `infer()` ms | p99 | FPS capacity | forward (GPU) ms |
|---|---:|---:|---:|---:|
| FP32 eager | 6.36 | 10.5 | 157 | 5.48 |
| FP32 eager, channels_last | 6.35 | 11.0 | 158 | 5.51 |
| FP16 eager | 6.41 | 11.4 | 156 | 5.56 |
| FP16 eager, channels_last | 6.12 | 10.4 | 163 | 5.29 |
| FP16 CUDA graph | 1.74 | 2.45 | 575 | 1.09 |
| **FP16 CUDA graph, channels_last** (default) | **1.56** | **1.98** | **643** | **0.94** |

YOLO11n is tiny (6.3 GFLOPs), so in eager mode it is **launch-overhead bound**: ~300 small kernels, ~5 ms of mostly gaps. FP16 alone
changes nothing; replaying the forward as a CUDA graph is a 4x win. `infer()` includes upload, GPU letterbox/normalise, forward,
candidate selection, the single device-to-host copy and NMS.

## 2. Network input size (`scripts/eval_resolution.py`)

Real labelled project images letterboxed into a 1280x720 frame, run through the real pipeline.
`d1.zip` (85 landscape images) is probably the model's *training* data (optimistic); `data.zip` (23 Foe boxes) is newer and held out.

| input | ms | FPS | d1 AP50 | d1 rec/prec @0.5 | held-out AP50 | held-out rec/prec | held-out centre err |
|---|---:|---:|---:|---:|---:|---:|---:|
| 320x192 | 1.42 | 705 | 0.867 | 0.82 / 0.97 | 0.536 | 0.39 / 0.75 | 33.8 px |
| 384x224 | 1.42 | 704 | 0.883 | 0.87 / 0.97 | 0.659 | 0.57 / 0.87 | 23.4 px |
| 512x288 | 1.44 | 694 | 0.933 | 0.88 / 0.96 | 0.434 | 0.43 / 0.67 | 32.1 px |
| 576x320 | 1.64 | 609 | 0.928 | 0.88 / 0.93 | 0.501 | 0.35 / 0.73 | 40.6 px |
| **640x384** (default) | 1.66 | 603 | 0.909 | 0.88 / 0.92 | 0.606 | 0.43 / 0.91 | 22.6 px |
| 640x640 | 1.90 | 527 | 0.910 | 0.90 / 0.95 | 0.562 | 0.35 / 0.89 | 9.0 px |
| 768x448 | 1.95 | 513 | 0.931 | 0.87 / 0.92 | 0.366 | 0.26 / 0.67 | 10.7 px |
| 1024x576 | 2.17 | 460 | 0.873 | 0.85 / 0.86 | 0.242 | 0.22 / 0.71 | 9.8 px |
| 1280x736 | 3.07 | 326 | 0.711 | 0.77 / 0.71 | 0.155 | 0.09 / 0.29 | 7.8 px |

Reading it honestly: speed is irrelevant to the choice (every size is >= 326 FPS). Quality is flat-to-noisy between 384 and 640 and
**degrades above ~768 because the model was trained at 640 on the long side** (larger inputs show objects bigger than it ever saw).
640x384 has the best held-out AP50 and precision with the 16:9 aspect preserved (a square 640x640 costs 14% more for no gain). With only
23 held-out boxes the differences between sizes inside 384-640 are within noise. The striking number is the held-out **recall of
0.26-0.57 at every size: that is a limit of the trained model itself** (small training set), not of the pipeline.

## 3. Whole pipeline, final code (`python main.py --benchmark --bench-seconds 20`)

Real pipeline: camera thread -> CUDA inference -> OC-SORT + state machine -> controller -> serial thread (MOCK Arduino), 1280x720
frames of real project images in which the model finds a Foe. Warm-up/graph capture excluded.

| | capacity (unthrottled) | paced 30 FPS | paced 60 FPS | paced 120 FPS |
|---|---:|---:|---:|---:|
| pipeline FPS avg | **382.7** | **30.0** | **60.0** | **120.0** |
| 1% low FPS | 204.8 | 27.4 | 48.8 | 88.8 |
| frames dropped (stale) | (flat out) | 0 | 0 | 0 |
| preprocessing ms (copy + GPU) | 0.84 | 0.99 | 0.97 | 0.90 |
| inference ms (GPU forward) | 1.04 | 1.08 | 1.07 | 1.07 |
| postprocessing ms (candidates + D2H + NMS) | 1.10 | 1.26 | 1.23 | 1.32 |
| `infer()` total ms (p99) | 1.96 (2.99) | 2.23 (3.23) | 2.16 (3.46) | 2.08 (3.29) |
| tracking + state machine ms | 0.49 | 0.49 | 0.47 | 0.40 |
| control law ms | 0.03 | 0.04 | 0.04 | 0.03 |
| **end-to-end capture -> command** ms mean (p99, max) | 3.38 (4.96, 7.6) | **2.92 (4.19, 7.9)** | 2.82 (4.43, 10.6) | 2.65 (3.96, 9.3) |
| serial publish -> write ms | 1.28 | 0.42 | 8.05* | 3.83* |
| GPU utilisation (mean) / SM clock | 53% / 2694 MHz | 9% / 1400 MHz | 13% / 1515 MHz | 21% / 1696 MHz |
| CPU, this process (of one core) | 156% | 11% | 22% | 36% |

\* by design: commands are rate-limited to 50/s and the *newest* wins; at 60-120 FPS a published command may wait for the next
20 ms send slot and older ones are dropped (latest-wins), so this figure is a queueing delay, not a slow link.

Conclusions:
* **The software sustains ~380 FPS flat out, and exactly the offered rate at 30, 60 and 120 FPS with zero stale frames. The camera,
  not the pipeline, sets the FPS.** The "FPS" shown on screen is the real processed-frame rate (and the camera's rate next to it).
* At 30 FPS the compute path from "frame arrived" to "command handed to the serial thread" is **~2.9 ms** (p99 4.2 ms), i.e. ~9% of a
  frame period. At low load the laptop GPU downclocks (1.4 GHz) which is why per-frame GPU time is a little higher at 30 FPS than flat out.
* The 1% low at paced rates (27 of 30) reflects emulated-camera pacing jitter (the first version showed 20 because `Event.wait` on Windows
  has a 15.6 ms granularity; fixed with a 1 ms timer request and `time.sleep` slices, see `winutil.py`).
* The mock "ping RTT" (~2.3 ms) is the software floor of the serial thread (1 kHz polling) + mock; **real USB-serial latency must be measured
  with `python main.py --serial-ping`** (it sends ping packets only and cannot move servos).
* Real-camera numbers: run `python main.py --probe-camera` and `python main.py --benchmark --source camera`. Webcams commonly deliver
  30 FPS at 1280x720 only in MJPG and only with enough light (auto-exposure drops to 7-15 FPS indoors).

## 4. The original system, for comparison

Not measurable here (no Raspberry Pi). By construction: NCNN on a Pi CPU for 640x640 inference plus three blocking serial round trips
per Foe detection per frame; see `docs/AUDIT.md` section 2.2. The reported ~5 FPS is consistent with that. The split between
inference and serial on the Pi is an inference from the code, not a measurement.
