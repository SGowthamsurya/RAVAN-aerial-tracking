# Model B research: candidate architectures and techniques (2026-10-02)

Scope: which detector architecture can be a second, genuinely different RAVAN detector for an RTX 5070 Laptop (8 GB, Windows 11, torch 2.11+cu128), trained on a
~250-photo, two-class dataset, evaluated for small / fast / blurred targets and for temporal stability. Detection only: no actuation, targeting or weapon-control
content was researched or used. Everything below was checked against official repositories, documentation or papers; where I could not verify something it says so.
Measured results are in `MODEL_B_REPORT.md`; the dataset facts that drive the choice are in `DATASET_AUDIT.md`.

## 1. Decision criteria (what matters for RAVAN, in this order)

1. **Learns a new object from very few photos** (the target changed from paper rockets to a foam rocket; 17 photos of the new one exist). This is a *fine-tuning data-efficiency* question.
2. **Behaviour on small and blurred targets** and **frame-to-frame stability** (missed frames, centre/box jitter, confidence stability), not COCO mAP.
3. **Latency on the RTX 5070 in the real pipeline** (pre + inference + post), against a 30 FPS camera (33 ms per frame). Raw FPS beyond that is irrelevant.
4. **Trainable and deployable on this machine** (Windows, 8 GB, no Docker, no compilers installed) with a maintained code base.
Not criteria: popularity, stars, vendor, "transformer", "YOLO", or benchmark FPS measured on another GPU.

## 2. Candidates, evidence and verdicts

Published numbers are the authors' (COCO, T4, TensorRT FP16, batch 1) and are **not** RTX 5070 numbers; "measured" rows are mine on this PC (FP16, CUDA graph, batch 1).

| candidate | architecture (key facts) | params / input | maintenance, issues (checked) | custom-data + deploy findings | verdict |
|---|---|---|---|---|---|
| **RF-DETR** Nano / Small / Medium (Roboflow, Apache-2.0 N-L) | DINOv2 *windowed* ViT-S backbone (patch 16), deformable-attention decoder, 300 queries, **NMS-free**; NAS-tuned | N 30.5 M @384, S 32.1 M @512, M 33.7 M @576; published 2.3 / 3.5 / 4.4 ms | active: ICLR 2026 paper, release 1.11.1 (2026-09-30), 9.7 k stars, 68 open issues, mostly segmentation / OOM / Windows `freeze_support`; `pip install rfdetr[train]` works on Windows | built for fine-tuning (RF100-VL, 100 datasets); train-time EMA, early stopping, multi-scale; **trained here without problems** (5 min for 40 epochs); official ONNX/TensorRT path **but open reports of FP16 accuracy collapse/NaN after TensorRT export (issues #176, #352) and a TensorRT-11 FP16 bug (PR #1454)** | **primary candidate** |
| **D-FINE** N / S / M (Peterande, Apache-2.0) | HGNetv2 backbone, hybrid encoder, fine-grained distribution refinement decoder; **N has only stride-16/32 features (no stride 8)** | N 4 M, S 10 M @640; published 2.12 / 3.49 ms | repo commit 2026-08-19; issues report poor small-data fine-tuning: D-FINE-S mAP50 0.38 vs YOLO11-S 0.84 on one user's data (#108), "finetuning is not stable" (#169), Roboflow saw sub-5 % mAP and crashes on small datasets (#214) | official recipe is for batch 128 / 220 epochs; needs a custom small-data recipe | **tested** (result in report) |
| **RT-DETR / RT-DETRv2** (Baidu, Apache-2.0) | ResNet backbone + hybrid encoder + decoder | R18 20 M, 60 GFLOPs, 4.6 ms published | original repo: custom-data training problems reported (#346, #4); "reshaping from 640x640 degrades performance" | D-FINE and RF-DETR dominate it at similar cost; Ultralytics' RT-DETR-L is ~32 M / ~9 ms | eliminated |
| **RTMDet** (OpenMMLab) | CSPNeXt, anchor-free, large-kernel | tiny 4.8 M / 41.1 AP | `mmdet` last release **3.3.0 on 2024-01-05**; newest `mmcv` wheels stop at torch 2.4 / CUDA 12.1, so on torch 2.11 / sm_120 `mmcv` must be compiled from source (MSVC + CUDA toolkit; neither installed) | install would risk this PC's working CUDA stack for no edge over a maintained alternative | eliminated |
| **PP-YOLOE+** (PaddleDetection) | CSPRepResNet, TAL, ET-head | s 7.9 M / 43.7 AP | active (last push 2026-05), but needs the whole PaddlePaddle framework; no Blackwell evidence found | a second deep-learning framework + Paddle→ONNX→TensorRT chain for no demonstrated gain | eliminated |
| **YOLOX** (Megvii) | decoupled-head anchor-free YOLO | Nano 0.91 M, Tiny 5.06 M @416 | last release **0.3.0, 2022-04-22**; install problems with current pip (#1667) | lower AP than YOLO11n at equal size; same family as Model A | eliminated |
| **EfficientDet-D0** | BiFPN, depthwise convs | 3.9 M | TAO / TF era | depthwise BiFPN is memory-bound on GPUs (3.92 ms for 34.6 AP vs 1.5 ms for 39.5 AP) | eliminated |
| **SSD / MobileNet** | | ~3 M, ~21 AP | | accuracy too low, poor on small objects | eliminated |
| **NVIDIA TAO** (7.0.1) | RT-DETR (R18-R50, ConvNeXt, EfficientViT, C-RADIO), DINO, Deformable DETR, Grounding DINO, EfficientDet | 20 M+ | requires Ubuntu + Docker 24 + NVIDIA Container Toolkit, driver 580+, **≥ 16 GB VRAM**, NGC key | this laptop is Windows / 8 GB; TAO adds pruning, distillation, DeepStream that matter for Jetson/servers, not one Python app | eliminated (reconsider only for a Linux/Jetson target) |
| **YOLO11n / YOLO26n** (Ultralytics, AGPL-3.0) | conv, anchor-free; YOLO26: NMS-free end-to-end, no DFL | 2.6 M / 2.4 M @640; published 1.5 / 1.7 ms | active | **used as controls**: the same family as Model A, to separate "data/recipe" from "architecture" | control only |
| **RT-DETRv4, DEIMv2, LW-DETR** | DETR variants with VFM distillation / DINOv3 | | research code; DEIMv2 under a custom licence and needs TensorRT ≥ 10.6 for correct FP16 | not needed once RF-DETR works | not pursued |

## 3. What the evidence says, in one paragraph

On a 250-photo dataset where the main problem is *adapting to a new object*, the architecture family with **large-scale self-supervised pretraining (DINOv2) and a set-prediction head**
is the one with published evidence of strong few-shot fine-tuning (RF-DETR-L 62.2 vs YOLO11-X 56.2 and YOLO26-X 60.0 AP50:95 on RF100-VL, a vendor-run benchmark, so treat the gap as
indicative). The small detectors with ImageNet/COCO-only pretraining (D-FINE, the YOLOs) are known to be more fragile on tiny datasets (D-FINE issues above). The measured
results in `MODEL_B_REPORT.md` agree.

## 4. Techniques: directly applicable vs unsuitable for an RGB webcam

**Directly applicable (and what I did with each)**

| technique | evidence | used here |
|---|---|---|
| **Fine-tune a strong pretrained detector, COCO weights only as initialisation** | RF100-VL; D-FINE/RT-DETR docs | yes (RF-DETR, D-FINE) |
| **Scene-level (not frame-level) splits; fixed held-out scenes; confidence intervals** | adjacent photos share scene, object, hand and lighting | yes: 4 scene-held-out protocols, block-bootstrap CIs |
| **Motion-blur augmentation + blur-aware labels** | Sayed & Brostow, CVPR 2021: label generation resolving spatial ambiguity of blur markedly improves detection, plus blur augmentation | yes: blur twins with boxes widened by half the blur length (train only); **measured separately** |
| **Multi-scale training** | RF-DETR/D-FINE defaults | yes (library defaults); resolution sweep measured |
| **Higher input resolution / P2 stride-4 features for tiny targets** | tiny-object survey literature; YOLO26 `-p2` | resolution sweep (RF-DETR 512 / 640 / 768); P2 not tested (needs a YOLO retrain; the YOLO control already handles small targets) |
| **Slicing / tiling at inference (SAHI)** | Akyon et al.; adaptive/ROI-gated variants 2026 | **measured, not adopted**: temporal ROI re-detection 12 % -> 10 % missed video frames at 11.8 ms (2x); 2x2 tiling plus a full pass 12 % -> 7 % at 30.7 ms (5x) with 4x more false positives on rocket-free images (0.215 vs 0.054 per image) |
| **Detector + tracker with low-confidence association and a motion model** | ByteTrack (low-score boxes recovered), OC-SORT (observation-centric Kalman after missed detections) | already in the project (OC-SORT default); the detector only has to be stable (measured: dropouts, jitter, confidence stability) |
| **Hard negatives from real imagery** | standard practice | **none exist in the data** (every photo contains a rocket); a rocket-free-background false-positive test (real scenes, rockets inpainted) was built instead; real empty-room webcam frames are the missing training/eval data |
| **Pseudo-labelling a stronger teacher on unlabelled video** (a form of distillation) | | recommended, not done: needs unlabelled real footage |

**Unsuitable here (and why)**

| technique / source | why not |
|---|---|
| Launch-vehicle rocket detectors / datasets (Falcon 9 trackers, "rocket body / engine flame" YOLO datasets) | a different visual domain (huge distant rockets, sky, flames); no appearance overlap with toy rockets |
| Infrared small-target methods (e.g. LightGBM + trajectory constraints for airborne IR) | need thermal imagery; the sensor is an RGB webcam |
| Radar / multi-sensor fusion, weapon-control or engagement logic | out of scope; explicitly excluded |
| Video transformers / temporal detectors | the brief says tracker + Kalman first; a frame detector is already 2-3 dropouts per 100 frames in synthetic video |
| Deblurring front-ends (Deblur-YOLO, LDA-YOLO) | extra network in the latency budget; augmentation gives most of the benefit for no runtime cost |
| Knowledge distillation inside RF-DETR | **not supported by the framework** (TAO supports it for RT-DETR/DINO, which is excluded); a custom implementation is not justified while the teacher-quality gap is unproven |

## 5. TensorRT / ONNX: what the research changes about the plan

* TensorRT ≥ 10.9–10.11 supports Blackwell SM120 on Windows (10.8 on Windows failed with "Target GPU SM 120 is not supported" in one report). The newest PyPI TensorRT is 11.x and
  `onnxruntime-gpu` 1.30 is built for **CUDA 13** whereas this venv is **CUDA 12.8**: mixing runtimes is the trap that already cost time in this project.
* RF-DETR has open TensorRT-FP16 accuracy reports (#176, #352) and a TensorRT-11 FP16 builder bug (PR #1454). **Any engine must be validated numerically against the PyTorch model.**
* Measured: PyTorch FP16 + CUDA graph already gives RF-DETR-S 5.0 ms GPU forward (3.8 ms Nano). TensorRT is worth building only if profiling shows inference is the bottleneck: at 30 FPS it is not.

## Sources

[RF-DETR repository](https://github.com/roboflow/rf-detr) · [RF-DETR paper](https://arxiv.org/pdf/2511.09554) · [RF-DETR benchmarks](https://rfdetr.roboflow.com/develop/learn/benchmarks/) · [RF-DETR TensorRT FP16 issue #176](https://github.com/roboflow/rf-detr/issues/176) · [issue #352](https://github.com/roboflow/rf-detr/issues/352) · [PR #1454](https://github.com/roboflow/rf-detr/pull/1454) · [D-FINE repository](https://github.com/Peterande/D-FINE) · [D-FINE small-data issue #108](https://github.com/Peterande/D-FINE/issues/108) · [#169](https://github.com/Peterande/D-FINE/issues/169) · [#214](https://github.com/Peterande/D-FINE/issues/214) · [RT-DETR repository issues](https://github.com/lyuwenyu/RT-DETR/issues/346) · [RT-DETRv2 paper](https://arxiv.org/html/2407.17140v1) · [MMDetection releases](https://github.com/open-mmlab/mmdetection/releases) · [YOLOX 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.3.0) · [NVIDIA TAO getting started 7.0.1](https://docs.nvidia.com/tao/tao-toolkit/7.0.1/text/getting_started.html) · [TAO RT-DETR](https://docs.nvidia.com/tao/tao-toolkit/latest/text/cv_finetuning/pytorch/object_detection/rt_detr.html) · [TensorRT 10.9 release notes](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.9.0.html) · [TensorRT-RTX](https://developer.nvidia.com/blog/nvidia-tensorrt-for-rtx-introduces-an-optimized-inference-ai-library-on-windows/) · [Improved Handling of Motion Blur in Online Object Detection (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/papers/Sayed_Improved_Handling_of_Motion_Blur_in_Online_Object_Detection_CVPR_2021_paper.pdf) · [ByteTrack](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf) · [SAHI / slicing inference](https://arxiv.org/html/2604.19233v1) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) · [YOLO11](https://docs.ultralytics.com/models/yolo11/)
