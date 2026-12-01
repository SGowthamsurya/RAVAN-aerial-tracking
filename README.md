# RAVAN 1.0 — Autonomous Aerial Threat Detection & Tracking

**A pan-tilt camera turret that detects aerial objects with YOLOv8 on a Raspberry Pi 5 and keeps them centred using closed-loop servo control over UART.**

Jul – Nov 2024 · prototype built at VIT Vellore

![Raspberry Pi 5](https://img.shields.io/badge/edge-Raspberry%20Pi%205-C51A4A) ![YOLOv8](https://img.shields.io/badge/detector-YOLOv8-00FFFF) ![Latency](https://img.shields.io/badge/inference-%3C80%20ms-success) ![UART](https://img.shields.io/badge/link-UART-blue)

<p align="center">
  <img src="IMG_20250312_133027_791~3.jpg" alt="RAVAN pan-tilt turret with HD webcam" height="420">
  &nbsp;
  <img src="IMG_4866.PNG" alt="Raspberry Pi 5 and microcontroller board" height="420">
</p>

---

## How it works

```mermaid
flowchart LR
    CAM[HD webcam on<br/>pan-tilt mount] --> PI[Raspberry Pi 5<br/>YOLOv8 detection<br/>under 80 ms per frame]
    PI --> ERR[Target offset from<br/>image centre]
    ERR -- UART commands --> MCU[ATmega328P microcontroller<br/>Arduino Uno]
    MCU --> SERVO[Pan + tilt servos]
    SERVO -- camera moves --> CAM
```

1. The webcam streams frames to the **Raspberry Pi 5**, which runs **YOLOv8** object detection on the edge in **under 80 ms** per frame.
2. The Pi computes how far the detected target is from the image centre.
3. Correction commands go over **UART** to a microcontroller, which drives the **pan and tilt servos**.
4. The camera moves, the next frame is analysed, and the loop closes — the turret keeps the target centred.

**Why split the work:** the Pi handles heavy vision; the microcontroller gives steady, real-time PWM to the servos and keeps motor noise away from the compute board.

## Hardware

| Part | Role |
|---|---|
| Raspberry Pi 5 (active cooler) | Edge AI: YOLOv8 inference, tracking logic |
| ATmega328P board (Arduino Uno) | Servo PWM, UART command parser |
| 2 × servo motors | Pan and tilt axes |
| HD USB webcam | Vision input |
| Prototype frame | Rapid-build pan-tilt mount |

## Demo

[▶ Watch the tracking demo (MP4)](VID_20250312_132426_497.mp4)

## Skills shown

Edge AI deployment · real-time object detection · closed-loop control · UART protocol between processors · servo actuation · hardware–software integration.

---
*Gowthamsurya S · B.Tech ECE, VIT Vellore · [LinkedIn](https://linkedin.com/in/gowthamsuryasconnect)*
