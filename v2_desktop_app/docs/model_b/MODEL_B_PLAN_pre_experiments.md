# (ARCHIVE, written BEFORE any experiment; superseded by MODEL_B_REPORT.md) Model B: revised plan and research report

Date 2026-10-02 · Machine: RTX 5070 Laptop (sm_120, 8 GB, driver 592.01), Windows 11, torch 2.11.0+cu128

**Status in one paragraph.** Model B is now defined as you specified: *a different detection architecture, trained on the RAVAN dataset, for the same
Foe/Friendly task*. Research, dataset forensics, the isolated workspace and the benchmark harness are done and tested. **No Model B has been trained
or timed yet**, for two concrete reasons: (1) the GPU was fully occupied by F1 25 (7.4 of 8 GB VRAM, 99 % utilisation) so no latency would be valid, and (2) every
weight/package download needs your explicit yes (list in section 8). Model A and the original dataset are untouched (hashes in section 0).

Legend used below: **[measured]** on this PC · **[published]** vendor/paper number, other hardware · **[estimate]** my reasoning, not measured · **[not done]**.

---

## 0. Findings that change the plan (read this first)

1. **There is almost no data.** 254 labelled photos, 310 boxes, three scenes, **no video anywhere in the project**. 85 % (d1) and 95 % (data.zip) of consecutive photos are adjacent
   frames (photo-id gap = 1), so a random train/validation split leaks near-duplicates. Every split below holds out a *whole scene*. Video-style metrics can only
   be measured on synthetic clips (known ground truth) until real footage exists.
2. **Speed headroom over Model A is essentially nil, and it is not the system's bottleneck.** Model A (YOLO11n) costs **1.56 ms per frame end-to-end, 0.94 ms of GPU
   forward** [measured, `docs/BENCHMARKS.md`] = ~640 FPS capacity, while the webcam delivers 30 FPS. Published T4/TensorRT numbers (same hardware, same method) put YOLO11n at
   1.5 ms, YOLO26n at **1.7 ms (slower)**, D-FINE-N at 2.12 ms, RF-DETR-N at 2.3 ms [published]. Only the sub-2 M-parameter DEIMv2 Atto/Femto models (23.8 / 31.0 COCO AP)
   are faster on paper (1.10 / 1.45 ms), and not by a margin that matters at 30 FPS. A 2.6 M-parameter network at 640x384 is *launch-overhead bound*: shrinking it further buys
   little. **I expect the honest outcome to be "no candidate is substantially faster than Model A"**; your own rule then applies (a model that is only slightly faster and loses
   recall is rejected). What a different architecture can plausibly offer is *quality at similar cost* (see 3) and *NMS-free, deterministic post-processing* (no variable-time NMS).
3. **The real weakness of Model A is generalisation, not speed:** held-out recall is 0.26-0.57 at every input size [measured, `docs/BENCHMARKS.md`]. That points at the training set (159
   photos of two toy rockets) rather than compute. It is also where a different architecture with stronger pretrained features (RF-DETR's DINOv2 backbone) has published evidence
   of helping: RF-DETR-L 62.2 vs YOLO11-X 56.2 and YOLO26-X 60.0 AP50:95 on RF100-VL, a 100-dataset fine-tuning benchmark run by RF-DETR's own vendor (so a +2 gap over the newest YOLO is modest and not independent) [published]. That is a hypothesis to test, not a result.
4. **The dataset contains no small targets.** Median box side at the 640-px network input is 114 px (S1/S2) and 235 px (S3); only 13 of 215 d1 boxes are under 32 px and none in
   data.zip. "Small, distant, fast" is therefore *not represented in the training or test photos*. It can only be probed with synthetic zoom-out clips, and Model B must be trained with scale augmentation to cover it.
5. **NVIDIA TAO is not usable on this machine**: TAO 7.0.1 requires Ubuntu + Docker 24 + NVIDIA Container Toolkit and a minimum of **16 GB VRAM**; this laptop is Windows with 8 GB [published]. TAO's
   detection list (DINO, Deformable DETR, Grounding DINO, RT-DETR, EfficientDet) is also heavier than the shortlist below. Excluded; the same RT-DETR/DETR ideas are reachable without it.
6. **Never benchmark while another program uses the GPU.** With F1 25 running, YOLO11n measured **25.8 ms** versus 0.94 ms idle (27x). `scripts/model_b/ravan_bench.py` now refuses to run when GPU
   utilisation > 15 % or free VRAM < 3 GB.

Integrity checks (re-run this session):

| item | SHA-256 | state |
|---|---|---|
| Model A `models/ravan_custom/ravan_model.pt` | `12a63ddd…acff` | **unchanged** |
| original `Model/Yolo/d1.zip` | `30152648…46fc` | unchanged (only read) |
| original `Model/Yolo/data.zip` | `05c4e7c6…ff22` | unchanged (only read) |
| `models/fast_detector/yolo26n.pt` (+ the two generic COCO files) | | untouched, not deleted, **not** Model B (still generic COCO, `ravan_compatible = False`) |

---

## 1. Existing Model A architecture [measured: checkpoint read, nothing written]

YOLO11n `DetectionModel`, Ultralytics 8.3.78 checkpoint, **2,590,230 parameters** (2.58 M fused), **6.5 GFLOPs @640**, strides 8/16/32, anchor-free decoupled `Detect` head with DFL
(`reg_max = 16`), **not end-to-end (needs NMS)**. Trained 60 epochs at imgsz 640, batch 16, from `yolo11n.pt`, Google Colab, 2025-02-24 (mosaic 1.0, scale 0.5, fliplr 0.5, hsv, close_mosaic 10).
Final-epoch validation recorded in the checkpoint: P 0.847, R 0.700, mAP50 0.803, mAP50-95 0.536 (on its own validation split, whose composition is unknown).
Production path: FP16 + channels_last + CUDA graph, 640x384 letterbox, 1.56 ms/frame.

## 2. Existing Model A class mapping [measured]

`{0: "Foe", 1: "Friendly"}`. Verified from the checkpoint, not assumed. (The legacy code's `["Friend", "Foe"]` list had both the order and a name wrong.)
Model B uses exactly these ids and names.

## 3. RAVAN dataset discovered [measured]

| | `d1.zip` (Feb 2025) | `data.zip` (Apr 2025) |
|---|---|---|
| format | Label Studio export: `images/`, `labels/` (YOLO txt), `classes.txt`, `notes.json`; **no train/val split** | same |
| images / boxes | 159 / 215 | 95 / 95 |
| classes | Foe 149, Friendly 66 (`classes.txt`: Foe, Friendly) | Foe 95, Friendly 0 (`classes.txt`: Foe, **Friend**) |
| resolution | 1280x720 (84+1), 720x1280 (69), 723x1280 (5) | 720x1280 (72), 1280x720 (23) |
| boxes/image | 1 (103), 2 (56) | 1 |
| box side @640 input | median 114 px, p10 41 px | median 235 px, p10 130 px |
| scenes (photo-id prefix) | **S1** (86 img, shelves/stairs), **S2** (73 img, table/steps) | **S3** (95 img, a *different*, flame-decal rocket, held in hand / on a laptop) |
| EXIF orientation | all 1 (no rotation traps) | all 1 |

* **Was Model A trained on d1?** Almost certainly: d1 contains exactly 149 Foe + 66 Friendly boxes, the figure recorded in `MODEL_PROVENANCE.md`, and d1's date matches the Colab run. `data.zip` is newer and **held out** for Model A.
* Targets are red (Foe) and green (Friendly) foam rockets, photographed indoors; **these are stills, not motion footage**. No overlap between the two sets' photo ids.
* The original data is extracted read-only to `datasets/ravan_original/` with a per-file SHA-256 manifest; the zips were only read.

### Model B dataset (`datasets/ravan_model_b/`, built by `scripts/model_b/prepare_dataset.py`)

Renamed copies, canonical classes (`Friend` → `Friendly`), YOLO labels, `meta.json`, and four **scene-held-out protocols** (validation = contiguous tail of each training scene with a 4-frame buffer, never random frames):

| protocol | train | val | test (held-out scene) | purpose |
|---|---|---|---|---|
| `holdout_S3` | 127 img / 175 box (S1+S2) | 24 / 28 | **95 / 95 (S3)** | **headline**: same training source as Model A, test on data A never saw |
| `holdout_S1` | 135 / 181 (S2+S3) | 25 / 29 | 86 / 88 (S1) | scene-generalisation, Model B/controls only |
| `holdout_S2` | 146 / 148 (S1+S3) | 27 / 27 | 73 / 127 (S2) | scene-generalisation, Model B/controls only |
| `deploy_all` | 204 / 252 | 38 / 42 | none | final deployable weights after the architecture is chosen |

Honest limits: the headline test set is 95 correlated photos of one scene with one class; intervals are wide (the harness reports block-bootstrap 95 % CIs) and **differences under ~10 recall points should be treated as noise**.
A fair A-vs-B comparison also needs a *controlled replicate*: a fresh YOLO11n trained under the same protocol (new file, not Model A) so that "architecture" is separated from "trained on 127 vs 159 photos".

---

## 4. Candidate Model B architectures

Numbers: COCO AP and latency are **[published]**, latency = single T4, TensorRT, FP16, batch 1 unless noted; they are *not* RTX 5070 numbers. Params/GFLOPs for YOLO11n are also [measured] and agree with the vendor table.

| candidate | params | GFLOPs | input | pretrained on | COCO AP | latency (published) | licence | custom training | TensorRT / FP16 | small-object notes |
|---|---:|---:|---|---|---:|---:|---|---|---|---|
| *reference:* YOLO11n (= Model A architecture) | 2.6 M | 6.5 | 640 | COCO | 39.5 | 1.5 ms | AGPL-3.0 | done | Ultralytics export | P3 (stride 8) smallest |
| YOLO26n (control) | 2.4 M | 5.5 | 640 | COCO | 40.9 | **1.7 ms** | AGPL-3.0 | Ultralytics, installed | yes; NMS-free end-to-end | `yolo26-p2.yaml` adds a stride-4 head |
| YOLO26s | 9.5 M | 20.9 | 640 | COCO | 48.6 | 2.5 ms | AGPL-3.0 | installed | yes | |
| **D-FINE-N** | **4 M** | 7 | 640 | COCO | 42.8 | 2.12 ms | **Apache-2.0** | repo + COCO-format json | official ONNX → `trtexec --fp16` | DETR decoder + fine-grained distribution refinement; HGNetv2 backbone |
| D-FINE-S | 10 M | 25 | 640 | Objects365 → COCO | 48.5 | 3.49 ms | Apache-2.0 | same | same | |
| **RF-DETR-S** | 32.1 M | n/a | 512 | COCO, DINOv2 backbone | 53.0 | 3.5 ms | **Apache-2.0** (N-L) | `pip install rfdetr`, COCO or YOLO format | built-in `export(format="tensorrt")` | DINOv2 ViT backbone; N runs at only 384 px (weak for small targets); S at 512 |
| RF-DETR-N | 30.5 M | n/a | 384 | COCO, DINOv2 | 48.4 | 2.3 ms | Apache-2.0 | same | same | resolution is the limit |
| DEIMv2-Pico / N | 1.5 M / 3.6 M | 5.2 / 6.8 | 640 | COCO | 38.5 / 43.0 | 2.13 / 2.32 ms* | **custom "DEIMv2 License"** | repo, D-FINE-style | needs TensorRT ≥ 10.6 for correct FP16 | D-FINE codebase + better matching |
| DEIMv2-Atto / Femto | 0.5 M / 1.0 M | 0.8 / 1.7 | 640 | COCO | 23.8 / 31.0 | 1.10 / 1.45 ms* | custom | same | same | too weak for a 2-class small-data task |
| RT-DETR-R18 (Baidu) | 20 M | 60 | 640 | Objects365 → COCO | 46.5 | 4.6 ms | Apache-2.0 | repo | yes | heavy for its AP |
| RT-DETR-L (Ultralytics) | 32 M | ~103 | 640 | COCO | 53.0 | ~9 ms | AGPL-3.0 | installed | yes | far heavier than A |
| RTMDet-tiny | 4.8 M | 8.1 | 640 | COCO | 41.1 | n/a | Apache-2.0 | needs `mmdet` + `mmcv` | via mmdeploy | see rejection |
| PP-YOLOE+-s | 7.9 M | 17.4 | 640 | Objects365 → COCO | 43.7 | n/a | Apache-2.0 | PaddleDetection | Paddle → ONNX → TRT | see rejection |
| YOLOX-Nano / Tiny | 0.91 M / 5.06 M | 1.08 / 6.45 | 416 | COCO | 25.8 / 32.8 | n/a | Apache-2.0 | Megvii repo (2021-22) | demo only | |
| EfficientDet-D0 | 3.9 M | 2.5 | 512-640 | COCO | 34.6 | 3.92 ms | Apache-2.0 | TAO / TF | yes | depthwise BiFPN, poor on GPUs |
| SSDLite-MobileNetV3 | ~3.4 M | ~0.6 | 320 | COCO | ~21 | very fast | BSD | torchvision | yes | too inaccurate (my recollection, not re-checked) |
| NVIDIA TAO RT-DETR (R18-R50 / ConvNeXt / EfficientViT / C-RADIO) | 20 M+ | n/a | 640 | NGC | n/a | not published | NVIDIA | TAO 7.0.1 + Docker | TAO `gen_trt_engine` | excluded, see 6 |

\* DEIMv2's table gives no GPU/precision for its latency column. Rows for RT-DETR-L (Ultralytics), SSDLite and the "licence" column of the eliminated detectors are from my recollection of the vendor tables and were **not re-fetched this session**; they only support eliminations that stand on other, verified grounds (size, install, maintenance).

## 5. Why each was considered

* **D-FINE-N / S**: the DETR family removes NMS (a data-dependent step) and reasons globally about the image, which is a real architectural change from Model A. N sits in Model A's size class (4 M vs 2.6 M parameters), is pure PyTorch, Apache-2.0, with an ONNX → TensorRT path in the repository.
* **RF-DETR-S/N**: foundation-model (DINOv2) features are the strongest published lever for tiny custom datasets, which is exactly the RAVAN situation (Model A's problem is generalisation). Slower than Model A on paper; included as the *quality challenger*.
* **YOLO26n and a YOLO11n replicate**: *controls*, not candidates for the title of Model B. They isolate "different architecture" from "different training recipe/data amount", and they run on tooling already installed.
* **DEIMv2-Pico/N**: newest ultra-light DETR; kept in reserve (see licence and TensorRT caveats).
* **RT-DETR-R18/L, TAO RT-DETR**: the reference real-time DETR; considered because you named them.
* **RTMDet, PP-YOLOE+, YOLOX, EfficientDet, SSD-MobileNet, YOLO-NAS**: named in your brief or the usual lightweight field.

## 6. Eliminated before any training, and why

| candidate | reason (specific to this PC and task) |
|---|---|
| **NVIDIA TAO (all detectors)** | TAO 7.0.1: Ubuntu + Docker + Container Toolkit, ≥ 16 GB VRAM, NGC key; this is Windows/8 GB. Its detectors (RT-DETR R50, DINO, Deformable DETR) are 20-50 M-parameter models, slower than the shortlist. Pruning/distillation/DeepStream are valuable on Jetson/server, not for one Python app on a laptop. Reconsider only if you move to a Linux/Jetson target. |
| **RT-DETR-L / R50 (Ultralytics)** | ~32 M params, ~103 GFLOPs, ~9 ms published on T4: roughly 6x Model A's cost for no demonstrated RAVAN benefit. |
| **RT-DETR-R18 (original repo)** | 4.6 ms, 20 M params; D-FINE-S (3.49 ms, better AP, same codebase lineage) dominates it. |
| **RTMDet** | Needs `mmdet`+`mmcv`; the newest `mmcv` wheel (April 2024) ships binaries only up to torch 2.4/CUDA 12.1, so on torch 2.11/cu128/sm_120 it must be compiled from source (MSVC + CUDA toolkit; none installed). Project effectively unmaintained. High risk of breaking this PC's working CUDA environment for no architectural edge over D-FINE-N. |
| **PP-YOLOE+** | Requires the whole PaddlePaddle stack (second deep-learning framework, large install), no Blackwell evidence found, Paddle → ONNX → TensorRT chain. Its AP/latency does not beat D-FINE-S. |
| **YOLOX** | 2021-22 design; same anchor-free decoupled-head family as Model A with *lower* AP at equal size (Tiny 32.8 vs YOLO11n 39.5); no NMS-free advantage. |
| **EfficientDet-D0** | Depthwise BiFPN is memory-bound on GPUs: 3.92 ms for 34.6 AP vs 1.5 ms for 39.5 AP (YOLO11n). |
| **SSD/MobileNet** | ~21 AP and poor small-object behaviour: unsuitable for a target that can be small. |
| **YOLO-NAS** | Weights under a non-commercial licence; `super-gradients` effectively unmaintained. |
| **DEIMv2-Atto/Femto** | 23.8 / 31.0 AP: too little capacity margin for a 2-class task that must separate red from green rockets in clutter, and their speed advantage is irrelevant at 30 FPS. |
| **DEIMv2-Pico/N (for now)** | Custom licence (not Apache-2.0: read the terms before use), TensorRT ≥ 10.6 required for correct FP16, same codebase style as D-FINE; held in reserve unless D-FINE underperforms. |

Considered and **not** chosen as the main track: "tiling / 1280-px inference" (see 10), video transformers (explicitly out of scope; temporal reasoning stays in the tracker).

---

## 7. Selected Model B architecture (provisional: confirmed only by measurement)

* **Primary Model B candidate: D-FINE-N, with D-FINE-S as the capacity step-up.** Different from Model A in backbone (HGNetv2), neck/encoder, decoder (transformer, NMS-free) and loss; same size class; permissive licence; clean ONNX/TensorRT export.
* **Quality challenger: RF-DETR-S** (RF-DETR-N only as a latency probe). If Model A's low held-out recall is a *pretraining* problem, this is the candidate most likely to show it.
* **Controls (not candidates):** YOLO11n replicate and YOLO26n under the identical protocol and augmentation.
* **Reserve:** DEIMv2-Pico/N.

Decision rule (yours, applied literally; thresholds fixed *before* seeing results, on `holdout_S3` plus the synthetic clips):

| outcome | verdict |
|---|---|
| ≥ 1.5x faster end-to-end than Model A **and** held-out recall within the bootstrap CI of A's | strong candidate |
| faster but recall below A's CI | reject |
| not meaningfully faster (< 1.2x) **and** recall not clearly higher | reject |
| not faster **but** recall clearly higher (CI-separated), dropouts/jitter lower, p99 latency below ~5 ms | "quality alternative": offer as an ENTER-switchable Model B and say so plainly |

## 8. Training / fine-tuning plan

1. **Isolated environment**: `.venv_train` (created, 22 MB) is an overlay of the app venv's CUDA-12.8 torch via a `.pth` file, so installs there never change torch or the production venv. *(verified: it sees torch 2.11.0+cu128 and ultralytics 8.4.171).*
2. **Order of work** (smallest first, each step gated by the previous one):
   a. Controls on tooling that exists, no downloads: YOLO11n replicate and YOLO26n fine-tune on `holdout_S3`, from the COCO weights already on disk. Validates the whole pipeline and the benchmark.
   b. D-FINE-N (then S) on `holdout_S3`; RF-DETR-S on `holdout_S3`.
   c. Only the architectures that survive: `holdout_S1`, `holdout_S2` (scene robustness), 2-3 seeds (with ~130 training photos, seed variance is large).
   d. Winner: `deploy_all` retrain with the chosen recipe, then export.
3. **Recipe**: official fine-tune configs, pretrained COCO (Objects365→COCO for D-FINE-S) weights, 640x384-class letterbox input (RF-DETR at its native 512), AMP, EMA, model selection on the **validation tail only** (never the test scene), fixed epoch budget decided before looking at test. Expected cost: minutes per run on this GPU (≈130 images) **[estimate]**.
4. **Dataset compatibility**: identical ids/names (`0 Foe, 1 Friendly`); labels in YOLO txt and (generated per trainer) COCO json; outputs mapped to the app's standardized `Detection` (`class_id, class_name, confidence, x1,y1,x2,y2, center_x, center_y`, already implemented in `detectors.py`) so tracking never needs to know which detector produced it.
5. **Not done / not allowed**: Model A is never retrained, converted, pruned or quantized. INT8 is not planned (254 images is too little to calibrate on safely).

**Downloads I would need approved (nothing has been downloaded or installed yet):**

| what | source | size |
|---|---|---|
| `rfdetr` 1.11.1 Python package (Apache-2.0) + dependencies (`transformers ≥ 5.1`, `supervision`, `pytorch_lightning`, `torchmetrics`, `peft`, `faster-coco-eval`, `albumentations`, `kornia`) into **`.venv_train` only** | PyPI | wheel ≈ 768 MB; all dependencies ≈ 1-1.5 GB total **[estimate]** |
| D-FINE source (Apache-2.0) + its `requirements.txt` | `git clone github.com/Peterande/D-FINE` | a few MB |
| `dfine_n_coco.pth` | github.com/Peterande/storage releases `dfinev1.0` | 15.5 MB |
| `dfine_s_obj2coco.pth` | same | 41.8 MB |
| RF-DETR-Small COCO checkpoint `small_coco/checkpoint_best_regular.pth` | storage.googleapis.com/rfdetr | 386 MB |
| RF-DETR-Nano COCO checkpoint `nano_coco/checkpoint_best_regular.pth` | same | 366 MB |

Sizes of the four weight files were read from HTTP headers (no download). **Stage 2 (TensorRT/ONNX) is deliberately not in this list**: see 12.

## 9. RAVAN dataset compatibility

* Same classes, same ids, same image geometry (camera frame 1280x720 letterboxed to the network input).
* Different *role* of the data: Model A saw all of d1; Model B sees d1 minus a validation tail, so on `holdout_S3` it trains on 127 photos vs A's 159. The YOLO11n replicate removes that confound.
* data.zip's Foe-only labels teach nothing about Friendly; `holdout_S3` therefore measures Foe recall, with Friendly only visible as a false-positive/confusion check.

## 10. Small-object strategy

* **Evidence first**: the data has no small targets (section 0.4). Anything claimed about small targets must come from (a) training-time scale augmentation and (b) the synthetic `small` clips (target ≈ 22-38 px wide at the 640 input, pasted onto another scene's natural background). Both are proxies.
* **Training**: scale jitter down to ~0.15x and zoom-out/copy-paste so the model sees targets at 20-60 px; keep a fraction of normal-size samples.
* **Architecture**: stride-4 features only if the YOLO26 P2 control shows a gain on the synthetic small clips; the DETR candidates already use multi-scale encoders.
* **Tiling / high-resolution**: *not* assumed. Unlike your 80 FPS → 22 FPS example, every configuration here is far above the 30 FPS camera (Model A's forward is ~1 ms; a 4-tile pass would be roughly 4-6 ms **[estimate]**), so FPS is not the objection; **accuracy/benefit is**. It will be benchmarked and adopted only if it lifts small-target recall by a clear margin (≥ 15 points) while p99 latency stays below one camera frame (33 ms). Earlier result for Model A: simply raising input size *hurts* (trained at 640), so any gain would have to come from native-scale tiles.

## 11. Fast-motion strategy

* Frame-based detector first, as you asked; **no video transformer**.
* Training: directional motion-blur and exposure augmentation (blur length up to ~25 px at 1280 px width) on a fraction of images.
* Evaluation: synthetic **slow (4 px/frame), medium (16), fast (48), blur (defocus + 1.1x exposure), clutter-crossing, small** clips with known ground truth; metrics = missed-frame rate, dropouts per 100 frames, longest consecutive-detection run, P(detect | detected previous frame), confidence stability, centre-point and box-size jitter, frames-to-acquire.
* Downstream: the existing OC-SORT tracker + world-angle Kalman controller already provide persistence and velocity prediction; Model B only has to return the standardized `Detection` list.
* **Limitation**: the clips are a camera-slew/paste model (the red-paper patch in some backgrounds can attract colour-driven detectors, equally for A and B). Confirm any winner on real recorded footage; a short phone/webcam recording of the rocket moving at three speeds would let me label and measure for real.

## 12. TensorRT strategy (Stage 2, after a winner exists)

`PyTorch FP16 + CUDA graph` (no install; measured first, same method as Model A) → ONNX → TensorRT FP16 engine, static shape (batch 1, the chosen letterbox size), engine cached per TensorRT/driver version. Record for each export: source checkpoint SHA-256, ONNX opset/version, TensorRT version, CUDA version, GPU, precision, input size, static/dynamic.

Facts that constrain it **[published]**: TensorRT 10.8 lists Blackwell GeForce 50-series support, yet one Windows report of 10.8 failed with "Target GPU SM 120 is not supported"; the 10.9-10.11 notes mention Blackwell/SM120 fixes, so 10.11 or newer is the version to use, to be proven by an actual engine build here; DEIMv2 documents wrong FP16 output on TensorRT 10.4 and asks for ≥ 10.6; the newest PyPI TensorRT is 11.x and the newest `onnxruntime-gpu` (1.30) is built for **CUDA 13**, whereas this PC's torch is **CUDA 12.8**. Mixing CUDA 12 and 13 runtimes is the same class of trap that already cost time in this project, so Stage 2 will use its own pinned environment, verified by a real kernel launch, and NVIDIA's lighter **TensorRT-RTX** (Turing → Blackwell, <200 MB, JIT on the target GPU) is the alternative if the full TensorRT wheel misbehaves. Model A is never exported.

## 13. Expected RTX 5070 performance **[estimate, not measured]**

Published T4 numbers (1.5 / 1.7 / 2.12 / 2.3 / 3.5 ms for YOLO11n / YOLO26n / D-FINE-N / RF-DETR-N / RF-DETR-S) rescale to a faster GPU only for compute-bound models; at these sizes the work is launch/memory-latency bound (Model A: 300 small kernels, ~5 ms eager → 0.94 ms with a CUDA graph). So I expect Model B candidates in TensorRT FP16 to land at roughly **1-3 ms total**, i.e. *comparable to or slower than* Model A's 1.56 ms. This is a prediction to be tested, not a claim.

## 14. Actual benchmark performance

* **Model B: none yet** (see status). The only GPU reading taken this session was invalid (F1 25 running): YOLO11n architecture, random weights, FP16 CUDA graph, 640x384: **25.84 ms p50** versus 0.94 ms on the idle GPU (`docs/BENCHMARKS.md`). That 27x error is why the harness now refuses busy GPUs.
* **Harness verified without a GPU**: 26 unit tests pass (scoring, temporal metrics, clip geometry, busy-GPU guard, bootstrap CIs); synthetic clips visually inspected with ground-truth overlays; end-to-end smoke test on the real held-out images with trivial engines gives the expected extremes.
* **Model A reference numbers** (earlier clean sessions, `docs/BENCHMARKS.md`): 1.56 ms/frame (p99 1.98), 643 FPS capacity, 0.94 ms GPU forward; held-out (S3 landscape subset, 23 boxes) AP50 0.61, recall@0.5 0.43, precision 0.91, centre error 22.6 px.

## 15-18. Comparison tables (filled as results arrive)

| | Model A (YOLO11n) | YOLO11n replicate | YOLO26n | D-FINE-N | D-FINE-S | RF-DETR-S |
|---|---|---|---|---|---|---|
| **15 accuracy** (`holdout_S3`: mAP50 / mAP50-95 / recall / precision / small-recall / FP per image, 95 % CI) | S3 landscape only so far: 0.61 AP50, R 0.43, P 0.91 (23 boxes) | pending | pending | pending | pending | pending |
| **video** (dropouts/100, missed %, jitter px, conf. stability) | pending | pending | pending | pending | pending | pending |
| **16 latency** (pre / infer / post / total, p50, p99) | 1.56 ms total, 0.94 GPU, p99 1.98 | pending | pending | pending | pending | pending |
| **17 FPS capacity** | 643 | pending | pending | pending | pending | pending |
| **18 VRAM / GPU % / CPU %** | pending (probe built) | pending | pending | pending | pending | pending |

## 19. Recommendation (interim; final one needs the measurements)

1. **Do not expect a faster detector to improve the system.** The pipeline is camera-limited at 30 FPS, the detector has ~20x headroom already, and published data says no mainstream candidate is materially faster than YOLO11n on GPU. If real FPS/latency is the goal, the lever is the camera (frame rate, exposure, USB), not the network.
2. **Do run the Model B experiment as a *quality* alternative**: D-FINE-N/S and RF-DETR-S against a YOLO11n replicate, on scene-held-out data, with intervals, because Model A's measured weakness is generalisation (recall 0.26-0.57 on unseen photos) and a DETR/foundation-feature architecture is the plausible fix.
3. **The most valuable single input you can give is data, not compute**: 1-2 minutes of the real rocket moving (slow/medium/fast, near and far, in clutter) from the actual camera. It turns the synthetic proxy into a real benchmark and makes pseudo-labelling/distillation possible. Distillation is *not* recommended yet: the only teacher available (Model A itself) has recall 0.4 on new scenes; revisit when a stronger RAVAN-trained teacher exists (e.g. RF-DETR-L fine-tuned) and shows a clear gap over the student.
4. Not changed: servo/Arduino/trigger code, camera selection, tracker. Nothing was run on the camera, serial port or servos.

---

## Workspace created (all new; nothing existing was modified)

```
models/ravan_custom/ravan_model.pt            Model A (unchanged; left in place rather than moved, its path is referenced by config + provenance)
models/ravan_custom/model_b/{architecture,pretrained,training,checkpoints,exported,tensorrt}/   empty, ready
models/fast_detector/                          generic COCO files incl. yolo26n.pt: untouched, NOT Model B
datasets/ravan_original/{d1,data}/             read-only extraction + SHA-256 manifest
datasets/ravan_model_b/                        copies, YOLO labels, 4 scene-held-out protocols, data_<protocol>.yaml, meta.json
.venv_train/                                   overlay venv (shares torch 2.11.0+cu128; installs go here only)
scripts/model_b/prepare_dataset.py             idempotent dataset build
scripts/model_b/latency_screen.py              architecture latency screen (run on an IDLE GPU)
scripts/model_b/ravan_bench.py                 stills + synthetic video + speed + CIs; refuses a busy GPU
tests/test_model_b_bench.py                    26 tests
docs/model_b/MODEL_B_REPORT.md                 this file
```

Open choices: the generic COCO files can be moved to `models/experimental/` as you described; I left them in place because the live ENTER-switch app still loads Model B from `models/fast_detector/` and moving them means editing config and tests. Say the word and I will do it together with the first real Model B.

## Sources

[NVIDIA TAO object detection](https://docs.nvidia.com/tao/tao-toolkit/6.26.03/text/cv_finetuning/pytorch/object_detection/index.html) · [TAO RT-DETR](https://docs.nvidia.com/tao/tao-toolkit/latest/text/cv_finetuning/pytorch/object_detection/rt_detr.html) · [TAO 7.0.1 getting started](https://docs.nvidia.com/tao/tao-toolkit/7.0.1/text/getting_started.html) · [RF-DETR benchmarks](https://rfdetr.roboflow.com/develop/learn/benchmarks/) · [RF-DETR paper](https://arxiv.org/pdf/2511.09554) · [RF-DETR on PyPI](https://pypi.org/project/rfdetr/) · [D-FINE](https://github.com/Peterande/D-FINE) · [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) · [RT-DETR paper](https://arxiv.org/pdf/2304.08069) · [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [TensorRT 10.9 release notes](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.9.0.html) · [TensorRT 10.8 on Windows SM120 report](https://forums.developer.nvidia.com/t/tensorrt-10-8-on-windows-api-usage-error-target-gpu-sm-120-is-not-supported-by-this-tensorrt-release/323431) · [TensorRT for RTX](https://developer.nvidia.com/blog/nvidia-tensorrt-for-rtx-introduces-an-optimized-inference-ai-library-on-windows/) · [MMDetection FAQ](https://mmdetection.readthedocs.io/en/stable/notes/faq.html) · [YOLOX](https://arxiv.org/pdf/2107.08430v1) · [PP-YOLOE](https://arxiv.org/pdf/2203.16250) · [RTMDet](https://arxiv.org/pdf/2212.07784)
