# Two detectors in one detection-only application (Model A custom RAVAN + Model B fast detector)

> **Update 2026-10-02:** the RAVAN-trained Model B is now an RF-DETR-Small detector, `models/model_b/ravan_model_b.pth`, started with `--model-b models\model_b\ravan_model_b.pth` from `.venv_train` (see `docs/model_b/RUNNING_MODEL_B.md` and `docs/model_b/MODEL_B_REPORT.md`). The generic-COCO measurements below are kept for the record; the default `FAST_MODEL_PATH` is unchanged so the production `.venv` (which has no `rfdetr`) keeps working.

Measured 2026-10-01 on the RTX 5070 Laptop GPU, integrated webcam (MSMF, 1280x720, 30 FPS). **No Arduino, serial, servo, GPIO, trigger or tracking code is
imported or run** (the start-up scan and the exit re-check both pass). Raw data: `docs/data/two_model_benchmark.json`, `docs/data/candidate_benchmark.json`.

```
python detection_test.py --live        # ENTER = switch Model A <-> Model B (Q = quit)
python detection_test.py --benchmark   # both models, independently, same camera / resolution / durations
python detection_test.py --candidates models/fast_detector/yolov8n_coco.pt,...   # extra Model-B candidates vs Model A (ceiling + class check)
```

## How it is built
```
Camera (one capture thread, integrated webcam, MSMF)
   -> latest-frame buffer (newest frame only; older frames overwritten, never queued)
   -> ModelManager.active   (Model A or Model B; both already resident on the GPU, warmed up)
   -> FrameResult { detections: [Detection(class_id, class_name, confidence, x1, y1, x2, y2, center_x, center_y)], timing }
   -> overlay / window
```
* `detectors.py`: the standard `Detection` record (immutable, identical for both models), `Detector`, `ModelManager`, `load_models` (loads + warms both models,
  VRAM guard). `fast_detector.py`: Model B's engine (same CUDA path as Model A; any class list; YOLOv8/11-style and NMS-free YOLOv10/YOLO26 heads).
  `hotkeys.py`: non-blocking ENTER/Q. `dual_detection.py`: overlay, live loop, benchmark.
* **Model A's code path and files are unchanged.** `GPUInference` got two additive hooks (`REQUIRE_TARGET`, `reset_state()`); Model A still *requires* Foe and the
  recorded SHA-256, tested. The weights file only moved folders (hash identical before/after and equal to `E:\RAVAN\yolo\my_model4.pt`, which is untouched).
* **Switching.** `request_switch()` (any thread) only increments a counter. The inference loop calls `apply_pending()` between two frames, so a flip can never
  overlap an inference. It then calls `reset_state()` on the new model (neutral letterbox canvas), notifies listeners (a future tracker resets its tracks here) and
  continues with the next frame. Nothing is loaded, allocated or synchronised. Two presses before the next frame cancel out; holding ENTER counts once (debounce 250 ms).
* **Keys without blocking:** `cv2.waitKey(1)` (window focused) and, when started from a console, `msvcrt.kbhit()` (only reads when a key is already waiting).
* **VRAM guard.** If Model B would leave less than `VRAM_HEADROOM_MB` (1024) free it is not preloaded: a background thread loads it while Model A keeps running and
  ENTER takes effect once it is ready (tested with a fake slow loader). Here it never triggers: both models together use ~212 MiB of the 8 GB.
* **Overlay:** `MODEL: <label>` (coloured per model), FPS, latency, detection count, every box as `class confidence`, a 1.6 s "Switched to ..." banner, and for a
  model without the RAVAN classes the line "GENERIC classes - no Foe/Friendly".

## Model A, verified (read from the file and the loaded engine, not assumed)
| | |
|---|---|
| path | `E:\RAVAN\RAVAN_PC\models\ravan_custom\ravan_model.pt` |
| format | `.pt` PyTorch checkpoint (Ultralytics 8.3.78, detect, trained from `yolo11n.pt`), 5.22 MB |
| identity | SHA-256 `12a63ddd518711f3adc70cde7fb715b1ebdb24ae5037fbfd585ebf4cc738acff` = recorded provenance = `E:\RAVAN\yolo\my_model4.pt` |
| classes | `{0: 'Foe', 1: 'Friendly'}` |
| input | 640x384, letterboxed, stride 32 (trained at 640) |
| device / precision | `cuda:0` (RTX 5070 Laptop), model dtype float16 (FP16 verified on the parameters) |
| backend | PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19 / CUDA-graph replay / channels_last / FP16 (2,582,542 parameters) |

## Model B today: a GENERIC COCO detector (not a RAVAN detector)
`models/fast_detector/yolo11n_coco.pt` (copy of your `E:\RAVAN\yolo\yolo11n.pt`, official Ultralytics YOLO11n, 80 COCO classes, same input 640x384, FP16, `cuda:0`).
It has **no Foe and no Friendly class**, so it is labelled **FAST GENERIC DETECTOR**. See `models/fast_detector/PROVENANCE.md`.

## Measured performance (same camera, same 640x384 input, same durations, windows interleaved A B / B A / A B)
"Ceiling" = 90 real camera frames pushed through the detector back-to-back (not limited by the camera); "live" = the real pipeline with the webcam.

| | Model A: RAVAN CUSTOM | Model B: FAST GENERIC (YOLO11n COCO) |
|---|---|---|
| **FPS** (ceiling, 6.8k / 6.5k frames) | **570.5** (windows 575 / 563 / 574) | **541.0** (544 / 537 / 542) |
| **Latency** (mean, p50, p99) | **1.74 ms** (1.66, 2.46) | **1.83 ms** (1.75, 2.53) |
| stage split (pre + forward + post) | 0.67 + 1.03 + 0.22 ms | 0.68 + 1.07 + 0.26 ms |
| GPU / precision | RTX 5070 Laptop, FP16 (74% util, 2.56 GHz, 45 W flat out) | RTX 5070 Laptop, FP16 (72%, 2.51 GHz, 45 W) |
| live FPS with the webcam | 30.0 (camera 30.0: **camera-limited**) | 30.1 (camera 30.1: camera-limited) |
| live inference / capture->detections | 2.19 ms / 2.37 ms | 2.34 ms / 2.56 ms |
| stale frames dropped / frame age at pick-up | 0 / 0.16 ms | 0 / 0.19 ms |

* **Model B (YOLO11n COCO) is not faster; it is ~5% slower** (0.95x FPS, 1.05x latency): same architecture, bigger class head. An earlier run of the same
  benchmark (its quality step crashed afterwards, since fixed) gave 552-559 FPS for A and 530-534 for B; Model A's own window-to-window spread is about +-3%.
* Candidate comparison (`--candidates`, identical frames, interleaved, ceiling test; three runs, each with Model A measured in the same run):

  | candidate (all generic COCO, all FP16, 640x384) | FPS | latency | forward / post | vs Model A in the same run |
  |---|---|---|---|---|
  | Model A RAVAN CUSTOM | 569.1 | 1.75 ms | 1.05 / 0.21 ms | 1.00x |
  | YOLOv8n | 563.2 (earlier runs: 585.9, 564.3) | 1.75 ms | 0.95 / 0.29 ms | 0.99x (earlier runs 1.05x, 1.02x) = **equal within spread** |
  | YOLO11n (the default Model B) | 541.0 (earlier: 528.0) | 1.83 ms | 1.07 / 0.26 ms | 0.95x |
  | YOLO26n, NMS-free end-to-end head | 531.6 | 1.86 ms | 1.24 / 0.13 ms | 0.93x |
  | YOLO26n, classic head + CPU NMS | 510.1 (earlier: 508.9) | 1.94 ms | 1.14 / 0.29 ms | 0.90x |

  **No generic candidate is meaningfully faster than Model A on this GPU with PyTorch FP16 + CUDA graphs.** The NMS-free head does cut postprocessing
  (0.29 -> 0.13 ms) but its forward pass is ~0.1 ms longer, so it nets out slower than Model A. NMS-free matters mostly on CPU/edge devices, which is where the vendor's
  headline numbers come from. Model A's own run-to-run spread is about +-3%.
* With the webcam (30 FPS) **both models run at the camera's rate**; the user-visible FPS does not depend on the model. Using ~2 ms of a 33 ms frame, the GPU
  is idle ~94% of the time in live mode either way.
* Live inference is ~0.45 ms slower than the ceiling number (2.19 vs 1.74 ms). In live mode the GPU is only ~9% utilised and idles between frames; the earlier
  baseline (`docs/DETECTION_TEST.md`) measured its clock at ~1.35 GHz at 30 FPS against ~2.5 GHz flat out, which is the likely reason (not isolated here).

### Switching (30 switches requested every ~0.4 s from a second thread while frames flowed)
30 applied / 30 requested; the flip itself **115 us** mean (77-166 us); extra latency of the first 3 frames after a switch +0.16 ms mean (max +3.96 ms, within the
normal p99 spread); frame gap at a switch 32.9 ms mean / 47.7 ms max against a 33.3 ms camera interval; the model objects were the same before and after
(nothing reloaded) and the process read **0 bytes from disk** during the test. Real window path verified by posting Enter to the program's own OpenCV window:
`cv2.waitKey` -> `HotKeys` -> `ModelManager`, flips of 111-145 us, `q` quit. (A physical key press on your keyboard was not part of the automated check.)

### GPU memory (driver view, 8151 MiB total)
Before loading 1218 MiB used (display + CUDA context) -> after Model A +146 MiB -> after Model B +66 MiB = **1430 MiB with both resident, 6720 MiB free**
(PyTorch allocator reserved 208 MiB). Load + warm-up: 12.1 s (A, includes cuDNN autotune) and 2.5 s (B), all before measuring or displaying.

### Can Model B detect the RAVAN targets? **No.**
Labelled Foe boxes in the project images, counting a Foe box as "covered" when ANY detection (any class) with confidence >= 0.25 overlaps it at IoU >= 0.5:

| | d1.zip (probable training images, 78 Foe boxes) | data.zip (held-out, 23 Foe boxes) |
|---|---|---|
| Model A, as `Foe` | AP50 0.909, recall 0.88, precision 0.93 | AP50 0.606, recall 0.43, precision 0.91 |
| Model A, any class (reference) | 94% covered | 65% covered |
| Model B YOLO11n COCO | **27% covered**, 1.53 other boxes/image, classes: scissors, bottle, kite, toothbrush... | **17% covered**, 2.74 other boxes/image, classes: dining table, knife, scissors |
| YOLOv8n COCO | 21% covered, 1.58 other boxes/image | 13% covered, 3.35 other boxes/image |
| YOLO26n COCO (NMS-free / classic) | 15% / 21% covered, 1.15 / 1.44 other boxes/image | 9% / 9% covered, 2.78 / 3.09 other boxes/image |

The generic models overlap a minority of the targets, with unrelated class names, and add 1.5-3.4 spurious boxes per image. That is not a Foe detector, and no
accuracy figure can be given for "Foe" because the class does not exist in it. **Accuracy trade-off: not measurable for Model B until a RAVAN-trained fast detector exists.**

## Research: which fast detector should Model B become? (sources at the end)
| option | what the sources say | fit for this PC / RAVAN |
|---|---|---|
| **YOLO26n** (Ultralytics) | NMS-free end-to-end head, "small-target-aware label assignment" and ProgLoss aimed at small objects, 40.9 COCO mAP, 1.7 ms on a T4 with TensorRT 10 (their number), AGPL-3.0. Supported by the installed Ultralytics 8.4.171 (`yolo26.yaml`) | **Best candidate to TRAIN as Model B** (same toolchain and workflow that produced Model A; its small-object training features are about training, which has not been done). **Downloaded with your approval and benchmarked above**: generic COCO, 0.90-0.93x of Model A's speed here; the NMS-free head is implemented and verified (`yolo26n.pt:e2e`: every confident box matches the classic head at IoU > 0.8, median 0.989) |
| YOLOv10n / YOLO12n | also NMS-free (v10) / attention-based (12); supported by Ultralytics | worth a quick benchmark once downloaded; attention models are often slower at batch 1 |
| RF-DETR Nano (Roboflow) | 48.4 COCO AP, 2.3 ms on a T4 with TensorRT FP16 (their number), Apache-2.0 for N-L | strong accuracy, but a transformer with its own package (`pip install rfdetr`, extra dependencies) and heavier; not benchmarked |
| NVIDIA TAO Toolkit | detection set in TAO 7.2.0: DINO, Deformable DETR, Grounding DINO, RT-DETR, Co-DETR; docker/NGC based (CUDA 13.2 stack) | no nano-class model; the documented workflows are container-based, not native Windows |
| NVIDIA DeepStream 8.0 | x86 requires Ubuntu 24.04 (or WSL2), driver 595.58, TensorRT 10.16, CUDA 13.2; no native-Windows support listed | not applicable to this Windows 11 setup without WSL2/Docker; it deploys TensorRT engines, which can be used directly instead |
| TensorRT (FP16 engine) | Windows 10/11 x64 supported; Blackwell support since TensorRT 10.8; PyPI has 11.3.0 for CUDA 12 builds; engines are specific to the GPU and the TensorRT/CUDA version | possible speed-up for **Model B only** (never Model A). **Not installed: you chose "not now"**. Even a 2x faster forward pass would save only ~0.5 ms of the 1.75 ms (the rest is preprocessing and postprocessing), so it is not worth the install until a RAVAN-trained Model B exists |

None of these was chosen "because it is NVIDIA's". Downloads actually made: **only `yolo26n.pt`** (5,544,453 bytes, SHA-256 equal to GitHub's published digest); YOLOv10n, YOLO12n, RF-DETR and TensorRT were not
downloaded/installed. The decision rule from the measurements above: **speed is not Model B's problem** (the RAVAN detector already needs
1.7 ms of a 33 ms camera frame). The missing ingredient is a detector that knows Foe/Friendly and is more accurate on small, fast objects; speed gains matter only
if the camera gets faster than 30 FPS.

### If a TensorRT engine is built later (documented requirements, nothing generated yet)
Record for every engine: source weights + SHA-256, TensorRT version, CUDA version, driver, GPU (RTX 5070 Laptop, sm_120), precision (FP16), input shape (1x3x384x640).
An engine built here is valid only for this GPU model and TensorRT/CUDA/driver combination and must be rebuilt after changing any of them (NVIDIA documents this).
The PyTorch FP16 -> ONNX -> TensorRT FP16 path (Ultralytics `export(format="engine")`) applies to Model B; Model A is never exported.

## Suitability for the later tracker/controller (ByteTrack -> Kalman -> prediction -> servo)
* **Interface: ready.** Both models yield the same `Detection` records; `ModelManager.add_listener` is the hook where a tracker drops its tracks on a switch.
* **Model B (generic COCO): not suitable** as a source of Foe/Friendly targets (see above). It must not command servos.
* **Before connecting any detector to the servo system:**
  1. Train/fine-tune a fast detector on the RAVAN dataset with the same class names (needs your explicit authorization) and evaluate it on a *held-out* set larger than
     the current 23 Foe boxes (Model A's held-out recall is only 0.43).
  2. Gate servo commands on `Detector.ravan_compatible` (never accept detections from a generic model) and make a model switch force a servo hold + tracker reset
     (switching while the mechanism is moving is unsafe); switching should be disabled while motion is enabled unless deliberately allowed.
  3. Re-measure latency with the full tracker + controller; confirm the 30 FPS camera (not the model) remains the limit.
  4. Complete the physical bring-up in README section 8 (still unvalidated on hardware).

## Sources consulted (2026-10-01)
* [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/) · [YOLO26 analysis, arXiv 2601.12882](https://arxiv.org/pdf/2601.12882) · [YOLO26 vs RT-DETRv2](https://docs.ultralytics.com/compare/yolo26-vs-rtdetr)
* [RF-DETR repository](https://github.com/roboflow/rf-detr) · [RF-DETR paper, arXiv 2511.09554](https://arxiv.org/pdf/2511.09554)
* [NVIDIA TAO release notes](https://docs.nvidia.com/tao/tao-toolkit/latest/text/release_notes.html) · [TAO RT-DETR](https://docs.nvidia.com/tao/tao-toolkit/latest/text/cv_finetuning/pytorch/object_detection/rt_detr.html)
* [DeepStream 8.0 release notes](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Release_notes.html) · [DeepStream 8.0 platforms](https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Platforms.html)
* [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) · [CUDA 12.8 / TensorRT 10.8 for RTX 50 series](https://developer.nvidia.com/blog/new-ai-sdks-and-tools-released-for-nvidia-blackwell-geforce-rtx-50-series-gpus/)
Latency figures in the research table are the vendors' own numbers on a T4 GPU, not measurements on this PC; they are listed to compare candidates, never as RAVAN results.
