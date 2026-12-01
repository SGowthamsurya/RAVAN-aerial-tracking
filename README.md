# RAVAN — Realtime Autonomous Vision for Aerial Neutralisation

**A low-cost optical counter-drone turret: a camera finds a small aerial target, a neural detector classifies it as *Foe* or *Friendly*, a tracker holds it, and a servo gimbal keeps a foam launcher pointed at it.**

Two generations: a **Raspberry Pi 5 prototype (RAVAN 1.0, 2024)** and a ground-up rebuild with a **detection transformer and a delay-aware control loop (RAVAN 2.0, Oct–Nov 2026)** — a VIT Vellore ECE capstone by **Sanjay B · Kanishka Sri T · Gowthamsurya S**, guided by **Dr. Veerapu Goutham**.

![Edge AI](https://img.shields.io/badge/edge-Raspberry%20Pi%205-C51A4A) ![Detector](https://img.shields.io/badge/detector-RF--DETR%20%2B%20YOLO-00FFFF) ![CUDA](https://img.shields.io/badge/GPU-CUDA%20graph%20FP16-76B900) ![Tracker](https://img.shields.io/badge/tracker-OC--SORT%20%2B%20Kalman-orange) ![Firmware](https://img.shields.io/badge/firmware-Embedded%20C-00599C) ![Tests](https://img.shields.io/badge/tests-345%2F346%20passing-success)

<p align="center"><img src="media/ravan2_bench_tracking.gif" alt="RAVAN 2.0 on the bench: real turret beside what the detector sees" width="720"></p>
<p align="center"><i>RAVAN 2.0 on the bench — the real turret (left) and the detector's view with the locked Foe (right).</i><br>
<b>▶ <a href="media/RAVAN_2.0_capstone_film_720p.mp4">Watch the 90-second capstone film</a></b></p>

---

## Results (RAVAN 2.0)

| | Baseline (original YOLO11n) | **RAVAN 2.0 (RF-DETR-Small, 512 px)** |
|---|---|---|
| mAP@0.5 on a held-out scene | 0.445 | **0.979** |
| Recall | 0.37 | **0.94** |
| Frames missed under motion | 64 % | **12 %** (5.3× fewer) |
| Detector latency per frame | 1.5 ms | 6.05 ms = **18 %** of the 33 ms camera frame budget |

| Control loop | Measured on the turret |
|---|---|
| 20° step response | settles in **0.6–0.9 s, zero overshoot** |
| Holding a stationary target | **1–1.6 px** error |
| Starting point before tuning | ±20° limit cycle at 0.9 Hz |
| Live pipeline (desktop app review) | camera-bound **30 FPS**, inference 6.6–6.8 ms, capture-to-servo-command **7–8.5 ms** |

**The most important finding:** the first detector reported mAP 0.803 on its own validation split — but that split was random, not by scene, so it measured memorisation of one room. On genuinely new scenes it scored **0.445**. We rebuilt the dataset as **310 scene-labelled images from five shoots** (16 logged label corrections), defined **five leak-free protocols** that hold out whole scenes, and benchmarked **four detector families** on identical images before choosing RF-DETR.

**Limits we state plainly:** the headline test set is one scene of 93 images; small targets are still missed 27 % of the time; RF-DETR produces false boxes on ~5 % of empty backgrounds where the baseline produced none; and on a CPU-only Raspberry Pi 5 the same weights run at ~0.9 FPS (34× short of real time) — which is why 2.0 runs on a laptop GPU.

---

## RAVAN 2.0 — how it works ([`v2_desktop_app/`](v2_desktop_app))

```mermaid
flowchart LR
    CAM[USB camera<br/>30 FPS] --> CAP[Capture thread<br/>single-slot mailbox]
    CAP --> DET[RF-DETR-Small, FP16<br/>static CUDA graph]
    DET --> CLS[Colour-resolved<br/>Foe / Friendly]
    CLS --> TRK[OC-SORT tracker<br/>6-state machine]
    TRK --> PRED[Path prediction<br/>+100/200/300 ms]
    PRED --> CTRL[World-angle control<br/>Kalman + P + gated feed-forward<br/>0.19 s delay modelled]
    CTRL -- USB serial --> MCU[ATmega328P firmware 2.1.0<br/>3 servos + trigger servo]
    TRK --> HUD[Browser HUD +<br/>Electron desktop shell]
```

- **Detection:** RF-DETR-Small — DINOv2 self-supervised ViT backbone, NMS-free decoder — chosen by controlled experiment; the original YOLO model remains selectable as "Model A".
- **Deployment:** FP16 weights, GPU-side preprocessing, a static-shape **CUDA graph** replayed every frame; weights are hash-verified at start-up.
- **Concurrency:** four long-lived threads and no blocking hand-off — capture (single-slot mailbox, newest frame wins), vision (50 ms timeout), serial (polls the latest command at 1 kHz, so a slow or disconnected microcontroller can never stall detection) and main (display, keyboard, watchdogs, shutdown).
- **Tracking:** OC-SORT with deterministic target selection and six states (SAFE_IDLE → SEARCHING → ACQUIRING → TRACKING → TARGET_LOST → REACQUIRING).
- **Control:** pixel error converted to world angles through a pinhole model (the camera rides on the tilting plate), a constant-velocity Kalman filter, proportional control plus gated feed-forward under an explicitly modelled 0.19 s transport delay; ballistic aiming with range calibration.
- **Safety:** motion is opt-in; the trigger is **disabled by default** and fires only when the operator has armed it, the target is locked and centred, the link is healthy and **no Friendly is in view**; it disarms after every shot and on any fault ([`docs/TRIGGER.md`](v2_desktop_app/docs/TRIGGER.md)).
- **Tooling:** browser HUD and telemetry dashboard, Electron full-screen shell, power-up self-check, firmware cross-check against the compiled C++, closed-loop simulation and fault-injection tests.

**Testing:** 346 automated tests (unit, closed-loop simulation, fault injection, firmware cross-check); **345 pass** on the full project. In this repository, without the 127 MB RF-DETR weights and the raw datasets, 318 pass, 22 skip and 6 need those assets.

Deeper reading: [architecture](v2_desktop_app/docs/ARCHITECTURE.md) · [benchmarks](v2_desktop_app/docs/BENCHMARKS.md) · [audit of the original code](v2_desktop_app/docs/AUDIT.md) · [technical review (PDF)](v2_desktop_app/docs/RAVAN_App_Technical_Review_2026-10-04.pdf).

**Edge port:** [`v2_rpi5_rf_detr/`](v2_rpi5_rf_detr) runs the same RF-DETR model, Foe/Friendly rule, OC-SORT state machine and path prediction on a Raspberry Pi 5 with ONNX Runtime, with a self-test against the PC app's detections.

---

## RAVAN 1.0 — the Raspberry Pi prototype ([`v1_raspberry_pi/`](v1_raspberry_pi))

<p align="center">
  <img src="v1_raspberry_pi/media/ravan1_turret.jpg" alt="RAVAN 1.0 pan-tilt turret" height="380">
  &nbsp;
  <img src="v1_raspberry_pi/media/ravan1_pi5_and_mcu.png" alt="Raspberry Pi 5 and microcontroller board" height="380">
</p>

A pan-tilt turret with an HD webcam. A **Raspberry Pi 5** runs a custom-trained YOLO model (exported to NCNN) on the edge with **under 80 ms inference**, computes the target's offset from the image centre and sends correction commands over **UART** to a microcontroller that drives the servos — a closed vision-to-actuator loop. Blocking serial round-trips held the whole loop to about 5 FPS, which 2.0 removed. [▶ Tracking demo](v1_raspberry_pi/media/ravan1_tracking_demo.mp4)

| File | Purpose |
|---|---|
| [`RAVAN.py`](v1_raspberry_pi/RAVAN.py) | Capture, detection, centring logic, UART commands, idle sweep |
| [`trig.py`](v1_raspberry_pi/trig.py) | Trigger-servo PWM on Raspberry Pi GPIO |
| [`firmware/servo_control/`](v1_raspberry_pi/firmware/servo_control) | Microcontroller sketch: parses serial angles, drives the servos |

**What 2.0 fixed:** a line-by-line [audit](v2_desktop_app/docs/AUDIT.md) of the prototype found 18 defects — among them an operator-precedence bug in the box-centre formula (`ymin+ymax/2`), serial waits with no timeout, a control gain tuned per frame at ~5 FPS that oscillates at 30 FPS, and a 5-second blocking trigger sequence that froze tracking — and the evaluation showed the original validation split had leaked. Each one is addressed in the rebuild.

---

## Repository layout

```
v1_raspberry_pi/   2024 prototype: Pi 5 vision script, trigger, servo firmware, photos, demo video
v2_desktop_app/    2026 rebuild: CUDA pipeline, tracker, controller, firmware 2.1.0, web HUD, Electron shell, 346 tests, docs
v2_rpi5_rf_detr/   RF-DETR edge port for Raspberry Pi 5 (ONNX Runtime)
media/             capstone film (720p) and bench GIF
```

Included models: the original custom YOLO (Model A, 5.5 MB) and a generic COCO detector for the detection test. The RF-DETR checkpoints (127 MB each), raw datasets and logs are not included.

## Skills shown

Edge AI and GPU deployment (CUDA graphs, FP16, ONNX) · detection transformers vs CNNs · dataset leakage auditing and scene-wise evaluation · multi-object tracking (OC-SORT, Kalman) · control with transport delay · multithreaded real-time pipelines · microcontroller firmware and serial protocols · safety interlocks · testing (346 tests, simulation, fault injection).

---
*Gowthamsurya S · B.Tech ECE, VIT Vellore · [LinkedIn](https://linkedin.com/in/gowthamsuryasconnect)*
