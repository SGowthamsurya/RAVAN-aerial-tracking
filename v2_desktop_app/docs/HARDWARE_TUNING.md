# Using this PC's hardware: what was measured, what was changed, what was not

Measured 2026-10-01. Raw data: `docs/data/ab_profile.json`, `docs/data/tta_eval.json`. Reproduce with `python main.py --check`,
`python scripts/ab_profile.py`, `python scripts/eval_tta.py`. None of these touch a camera, serial port or servo (the A/B and TTA runs use recorded
images and the mock Arduino; `--check` only reads system state).

## The machine (read-only survey, `python main.py --check`)
| | |
|---|---|
| CPU | Intel Core Ultra 9 275HX. **Firmware (SMBIOS) lists 24 enabled cores / 24 threads, Windows exposes 8 logical processors** (hybrid: CPUs 0-1 = performance class, 2-7 = efficiency class). Windows also reports a hypervisor is present |
| RAM | 31.4 GB |
| GPU | RTX 5070 Laptop, 8 GB, driver 592.01, PCIe link gen 1 x8 at idle (the link renegotiates under load), power limit default 50 W / max 115 W, max SM clock 3090 MHz |
| Display | 2560x1600 @ 165 Hz on the NVIDIA GPU |
| Webcam | integrated, 30 FPS in every mode it offers (hardware cap) |

**The 8-of-24 core limit is reported, not changed.** Its cause is not established: candidates are `msconfig > Boot > Advanced options > Number of processors`,
a `bcdedit` `numproc` value, a BIOS/OEM setting or a virtualization limit. Checking them needs an administrator, and changing boot or BIOS settings is
your decision, not something RAVAN or this report does. It does not limit RAVAN at 30 FPS (see the next section); it would matter for other CPU-heavy work.

## Where the time goes (why "more hardware" has little to give at 30 FPS)
The detector needs ~2.2 ms of each 33 ms camera frame and has a measured ceiling of ~549 FPS at 640x384 on this GPU (`docs/DETECTION_TEST.md`). The
camera, not the GPU or CPU, sets the frame rate. So the code was already using the GPU as well as a 30 FPS stream allows
(FP16, CUDA graph, channels_last, pinned uploads, GPU preprocessing, one device-to-host copy, single-frame mailbox with no queue).
What was *left* was spending the idle capacity on something useful. Two candidates were tested; **neither earned a place in the default build**.

## Changes made
* `CAMERA_BACKEND` default is now **`msmf`** (30.1 FPS on this webcam vs 20-25 with DirectShow). Verified with the default config: integrated camera,
  MSMF, 30.2 FPS over 6 s (worst frame gap 80 ms: the same occasional dropped frame seen in the baseline).
* `CAMERA_INDEX = -1` (default) = **auto: the integrated webcam**, found by device name + USB VID/PID + Windows removal policy (`camera_discovery.py`).
  It never opens another camera to find it and stops with a list rather than guess. `python main.py --list-cameras` shows the decision without opening anything.
* `python main.py --check` now starts with the hardware survey above, including the firmware-vs-OS core warning.

## Experiment 1: Windows scheduling profile (negative result)
Hypothesis: on a hybrid CPU, Windows may put the capture/vision threads on efficiency cores or throttle the process, so raising priority, opting out of
EcoQoS, or pinning the two hot threads to the performance cores might lower tail latency. Each variant ran in its own process, interleaved
A B C D x 3 repetitions, 20 s per scenario, mock camera + mock Arduino. "paced" = frames delivered at 30 FPS like the webcam; "capacity" = unthrottled.

| variant | paced e2e p99 ms (min/mean/max) | paced e2e worst ms (mean) | capacity FPS (min/mean/max) |
|---|---|---|---|
| **A baseline** | 3.71 / **4.05** / 4.30 | 6.5 | 415 / 425 / 431 |
| B ABOVE_NORMAL priority + EcoQoS opt-out | 3.93 / 5.69 / 7.64 | 6.3 | 432 / 435 / 438 |
| C = B + vision/capture pinned to P-cores | 5.60 / 6.85 / 7.67 | 10.1 | 422 / 425 / 428 |
| D pinned to P-cores only | 4.60 / 5.40 / 6.75 | 9.8 | 380 / 409 / 425 |

Result: **no variant improved the 30 FPS behaviour; pinning made the tail worse** (the two hot threads share two logical CPUs with the rest of the
process). B raised unthrottled capacity by ~2% (432-438 vs 415-431 FPS), which cannot matter when the camera supplies 30 FPS, while its paced p99 was
more variable. **Not adopted: the default keeps the OS scheduler in charge.** The helpers stay in `winutil.py` (priority, EcoQoS, per-thread pinning, all
off unless a thread plan is set) so the experiment is reproducible; `tests/test_winutil.py` covers them.

## Experiment 2: test-time augmentation with the spare GPU time (negative result)
Hypothesis: with ~93% of the GPU idle, running several passes per frame (horizontal flip, a second scale of 896x512) and fusing the boxes might improve
detection of the weak model. Evaluated on the project's labelled images with the production engine; ΔAP50 has a 95% bootstrap interval over images.

| held-out set (data.zip, 23 Foe boxes) | ms/frame | AP50 | recall @0.5 | precision @0.5 | ΔAP50 vs base [95% CI] |
|---|---|---|---|---|---|
| base 640x384 | 1.8 | 0.606 | 0.43 | 0.91 | |
| flip (2 passes) | 5.6 | 0.632 | **0.39** | 0.90 | +0.037 [-0.044, +0.142] |
| two scales 640+896 | 3.9 | 0.566 | **0.30** | 0.88 | -0.038 [-0.101, +0.010] |
| flip + two scales (4 passes) | 11.7 | 0.604 | **0.26** | 0.86 | +0.011 [-0.120, +0.151] |

On d1.zip (probably the model's *training* images, so optimistic) AP50 rose 0.909 -> 0.946 with flip (CI +0.003..+0.077), but that set does not show
generalisation. On the held-out set every interval includes zero and recall at the operating confidence (0.5) **falls** because fusing scales down boxes seen
in only one pass. The mean centre error "improved" (22.6 -> 8.0 px for flip) only because it is averaged over the few boxes still detected: not comparable.
**Not adopted** (it would add 2-10 ms latency for no demonstrated gain). The limit is the model (held-out recall ~0.4), which more inference compute cannot
fix; more and more varied training images can.

## Things deliberately NOT changed (your decision)
* Windows / BIOS processor-count settings, GPU power limit (50 W default, 115 W max), clocks, driver settings, display refresh rate.
* The detector model (still `my_model4.pt`, FP16 `.pt`), the 640x384 network input, the servo/serial pipeline.
