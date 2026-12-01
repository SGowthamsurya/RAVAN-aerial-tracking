# RAVAN – Audit of the original Raspberry Pi code

Scope: `RAVAN.py` (379 lines), `trig.py` (56 lines), `Servo control.ino` (54 lines).
Reference copies are kept unmodified in `docs/legacy/`. Line numbers below refer to those copies.

---------------------------------------------------------------------------
## 1. Architecture map (what the old system actually was)

```
 USB cam ──cv2.VideoCapture(0)──► RAVAN.py (single thread, single loop) ──pyserial /dev/ttyUSB1──► Arduino ──► 3 servos
                                    │  NCNN YOLO11n on Pi CPU
                                    │  RPi.GPIO PWM on GPIO27 ──► 4th "trigger" servo (directly from the Pi)
                                    └─ cv2.imshow + waitKey(5)
```

| Item | Where | Detail |
|---|---|---|
| **Model** | `RAVAN.py:36,51` | `my_model3_ncnn_model` (relative path, NCNN export, CPU). `YOLO(path, task='detect')` |
| **Class names** | `RAVAN.py:43,52,197,200` | `classNames=["Friend","Foe"]` is **unused and wrong** (order and name). The code uses `model.names` and compares to `"Foe"` / `"Friendly"`. Real metadata: `{0:'Foe', 1:'Friendly'}` |
| **Camera** | `RAVAN.py:69-73,112-117,119-123,155-166` | `usb0` → `cv2.VideoCapture(idx)` default backend; `cap.set(3/4)` return values ignored; Picamera2 branch (Pi only); image/folder/video sources |
| **Serial** | `RAVAN.py:24-27,280-299` | `/dev/ttyUSB1`, 115200, `timeout=1.0`, `sleep(3)` after open; 3 write → poll-wait → readline transactions per detection |
| **Arduino servos** | `Servo control.ino:3-17` | see mapping table below |
| **GPIO** | `RAVAN.py:5,15-18,213-216`, `trig.py` | `RPi.GPIO` BCM pin **27**, 50 Hz PWM → trigger servo, driven directly by the Pi |
| **Detection** | `RAVAN.py:173-176` | `model(frame)` with Ultralytics defaults (conf 0.25, IoU 0.7, max_det 300) then python post-filter `conf > 0.5` |
| **Tracking** | – | **None.** Every frame, every Foe detection independently drives the servos |
| **Control law** | `RAVAN.py:258-278` | `angle -= error/200`, `angley += errory/200` outside a ±35 px deadband; per-**frame** gain (no dt) |
| **Trigger** | `RAVAN.py:204-223`, `trig.py`, commented `306-337` | see section 4 |
| **Display** | `RAVAN.py:343-358` | FPS text, object count, `imshow`, `waitKey(5)`; keys q/s/p |

### Servo mapping (verified from the code, not assumed)

| Python cmd | Arduino object | Pin | Python meaning | Python clamp | Arduino accepts | Initial (Python) |
|---|---|---|---|---|---|---|
| `1<deg>\a` | `myServoc` | **10** | horizontal error → `angle` (**X / left-right**) | 0–180 | 0–180 | 100 |
| `2<deg>\a` | `myServos1` | **9** | vertical error → `angley` (**Y1**) | 25–155 | 25–155 | 80 |
| `3<deg>\a` | `myServos2` | **11** | `angley2 = 180 - angley` (**Y2**) | 25–155 (by mirror) | 25–155 | 100 |
| `4<deg>\a` | `trig` (commented out) | 6 (commented) | trigger servo (abandoned variant) | – | – | 180 (rest) |

* Role names X / Y1 / Y2 are **inferred from how Python drives them** (horizontal vs vertical error). The physical
  axis of each servo can only be confirmed on the hardware – see README "Servo calibration".
* The `.ino` comments ("Servo 1", "Servo 2") are inconsistent with the Python numbering and with the variable names.
  The command digit, not the comment, defines the mapping.
* **Y1/Y2 relationship:** `Y2 = 180 − Y1`, i.e. mirrored about 90°. Ranges are 25–155 for both, which is symmetric about
  90°, so clamping Y1 also keeps Y2 inside 25–155. Neutral pose is Y1 = 80°, Y2 = 100° (Python initial values), **not**
  90/90. The mirror suggests two servos facing opposite directions driving one tilt mechanism. This is preserved as
  configuration (`SERVO_Y2_INVERT`, `SERVO_Y2_CENTER`, `SERVO_Y2_OFFSET_DEG`), and the tilt range is clamped so that
  *both* servos stay inside their own limits (they must not fight each other).
* **Control sign convention** (preserved): `angle` *decreases* when the target is right of centre; `angley` *increases*
  when the target is below centre. Camera is therefore mounted on the pan/tilt platform (eye-in-hand, closed loop).

---------------------------------------------------------------------------
## 2. Defects found

### 2.1 Bugs that produce wrong behaviour or crashes

| # | Location | Defect | Consequence |
|---|---|---|---|
| B1 | `RAVAN.py:262` | `errory = (ymin+ymax/2) - dispH/2` – operator precedence. Should be `(ymin+ymax)/2`. Error is biased by `ymin/2` px | Vertical lock settles **above** the frame centre. At 720 p, with a 100 px tall box the target locks ≈100 px high; 300 px box ≈70 px high |
| B2 | `RAVAN.py:265-268` | `angley2` is only assigned inside `if abs(errory)>35` or in a clamp branch, but `print(angley, angley2)` is unconditional | **`NameError` crash** if the first Foe is within ±35 px of the biased vertical centre |
| B3 | `RAVAN.py:282,290,297`, `.ino:26,36,47` | `while ser.in_waiting<=0: sleep(0.01)` has **no timeout**; the Arduino only replies when the angle is in range | One rejected/lost command = **infinite hang** with servos frozen |
| B4 | `RAVAN.py:258-278` | Control gain `1/200` is **per frame**, tuned at ≈5 FPS | At 30–40 FPS the closed-loop speed is 6–8× higher → oscillation/overshoot. Gain must be time-based |
| B5 | `RAVAN.py:182-340` | Servo update is inside the *per-detection* loop | Two Foe boxes → two sequential servo updates per frame (6 serial transactions), last box wins → servo ping-pong |
| B6 | `RAVAN.py:280-299` | Commands are sent for every detection even when inside the deadband (nothing changed) | 3 blocking round-trips per frame for no motion |
| B7 | `RAVAN.py:223` | `last_cx,last_cy` overwritten by *every* detection incl. Friendly | Trigger stability test compares unrelated boxes |
| B8 | `RAVAN.py:219,221` | Stability timer reset by *any* non-Foe detection, but **not** when there are zero detections | A Foe that vanishes for 10 s and reappears at the same spot fires the trigger immediately |
| B9 | `RAVAN.py:210` | message says "> 3 s", code tests `> 2` | inconsistent spec |
| B10 | `RAVAN.py:374` | `source_type == 'us b'` (typo) | USB camera is **never released** on exit |
| B11 | `RAVAN.py:15-18,373-379` | `GPIO.cleanup()` / `servo.stop()` never called; no `ser.close()`; no `try/finally` | PWM left running, serial port left open, any exception leaves the rig in an unknown state |
| B12 | `RAVAN.py:281` | `str(float)` → can produce `4.9e-05` | Arduino `toInt()` parses `"4.9e-05"` as 4 |
| B13 | `RAVAN.py:116-117` | `cap.set()` results ignored | Camera may silently run at 640×480; frame is then `cv2.resize`d to 1280×720 → **aspect distortion** and wrong geometry |
| B14 | `RAVAN.py:284` | `readline().decode('utf-8')` | `UnicodeDecodeError` on one corrupted byte |
| B15 | `RAVAN.py:48,68,77` | `sys.exit(0)` on error | failures report success to callers |
| B16 | `trig.py:3,55` | `GPIO.cleanup()` at import time and `trig()` called at module level | importing the module runs a 10 s servo sweep (this is why `import trigger` is commented out) |
| B17 | `trig.py:24` vs `RAVAN.py:213` | duty cycle `angle/18 + 2` vs `angle/18 + 2.5` | same angle → different pulse (≈9° offset) between the two trigger paths |
| B18 | `RAVAN.py:43` | `classNames=["Friend","Foe"]` | wrong order *and* wrong name if ever used |

### 2.2 Performance defects (why ≈5 FPS)

*The following is analysis from the code; the Pi was not available for measurement.*

1. **Inference on a Pi CPU** with NCNN (YOLO11n at 640×640). This is by far the largest term and is not fixable in software on that hardware.
2. **Three blocking serial transactions per Foe detection** (B3/B5/B6). Each is `write` + polling `sleep(0.01)` + `readline`; the Arduino also
   builds `String`s and echoes a reply. Realistically 10–30 ms each → 30–90 ms per frame while a Foe is visible.
3. **Camera not decoupled.** `cap.read()` happens inside the slow loop, so the driver queue fills and frames arrive stale (latency, not just low FPS).
4. `cv2.waitKey(5)` (≥5 ms every frame), console `print()` per detection (several per frame; slow on any console), per-detection drawing.
5. `cv2.resize(frame, same_size)` every frame (copy for nothing).
6. Trigger sweep blocks for 5 s with `time.sleep(1)` ×5 (everything stops, camera queue goes stale).

### 2.3 Duplicated / dead code

* Detection extraction block (`xyxy`, centre, class, conf) is written **twice** (`184-194` and `226-236`); the "print 1 / print 0" marker twice
  (`197-201` and `239-243`); the centre is computed three times (`187,205,229`); the Foe test `classname=="Foe" and conf>min_thresh` appears 5 times.
* `.cpu().numpy()` + `.item()` ×3 **per detection, twice** – harmless on the Pi CPU, but ≥ 8 device synchronisations per detection per frame on a GPU.
* Dead: `classNames`, `counter`, `idle_direction`, `previous_angle(y)` (only used by commented code), `#classname`, duplicate `import time`, `glob`/`sys` partly,
  recorder (`record=False`, writer never released), `resize` flag (always true), the Picamera2 branch, `img_ext_list` handling duplicated in two places,
  the commented trigger block (`306-337`), `#import trigger`, `print(1)/print(0)` console markers.

### 2.4 Race conditions / concurrency

Single-threaded, so no data races – but there is **request/response desynchronisation risk**: if any reply is lost or the Arduino emits an unexpected line
(`readline` returns whatever is first in the buffer) the next transaction reads the wrong reply, and nothing validates the content of any reply.
The Arduino `readStringUntil('\a')` blocks up to 1 s (default timeout) if the terminator is lost.

### 2.5 Arduino firmware (`Servo control.ino`)

* Arduino `String` concatenation on a 2 KB-SRAM AVR (heap fragmentation).
* Reply on every command (the bottleneck) and `counter` wraps at 32767.
* X servo accepts the full 0–180°, no mechanical margin.
* No watchdog: if the PC dies the servos just keep their last target (acceptable) but nothing reports it.
* Servos jump to 90° (1500 µs) at boot because `attach()` is called with no initial `write()`.
* No checksum; garbage bytes are parsed by `toInt()` (returns 0 for junk → a valid angle 0° for servo 1!). E.g. the line `"1abc"` moves the X servo to 0°.
* Single-servo commands: the three servos are updated at three different instants (no synchronised update).

### 2.6 Raspberry-Pi assumptions that break on Windows

`RPi.GPIO` import, BCM pin numbering, GPIO PWM trigger, `/dev/ttyUSB1`, Picamera2, NCNN backend, V4L2-style `VideoCapture` defaults,
POSIX-style relative model path resolved against the CWD, and `time.sleep(0.01)` polling (coarse timer on older Windows Pythons).

---------------------------------------------------------------------------
## 3. Thresholds and limits (all of them)

| Name | Value | Source |
|---|---|---|
| confidence post-filter | `> 0.5` | `min_thresh` |
| model confidence / IoU / max_det | 0.25 / 0.7 / 300 | Ultralytics defaults (implicit) |
| display / camera resolution | 1280×720 | `dispW,dispH`, `user_res` |
| image size for inference | 640×640 (NCNN export) | `metadata.yaml` |
| pixel deadband X / Y | 35 px | `abs(error)>35` |
| gain | 1/200 deg/px/frame | `error/200` |
| X limits | 0–180 (Python and Arduino) | `RAVAN.py:269-272`, `.ino:26` |
| Y limits | 25–155 (Python and Arduino) | `RAVAN.py:273-278`, `.ino:36,47` |
| initial angles | X 100, Y1 80, Y2 (=100) | `RAVAN.py:28-29` |
| trigger stability | Δ < 5 px, > 2 s | `RAVAN.py:208-209` |
| trigger sweep | 10 → 100 → 90 → 45 → 10 deg, 1 s each | `RAVAN.py:211` |
| commented trigger | 15 identical frames | `RAVAN.py:309` |
| serial | 115200 baud, timeout 1.0, delimiter BEL (`\a`) | |

---------------------------------------------------------------------------
## 4. Trigger logic – intended behaviour (documented before redesign)

Three historical variants exist:

1. **Pi GPIO variant (active in `RAVAN.py:204-223`)** – When a confident Foe's box centre moves less than 5 px between consecutive
   detections for more than 2 s (the log message says 3 s), sweep a servo on **Raspberry Pi GPIO 27** through
   10° → 100° → 90° → 45° → 10° (1 s per step, 5 s total), then restart the timer.
   Since the gimbal is closed-loop on the target, "box not moving in the image" ⇒ "target is centred and locked".
2. **`trig.py` / `trigger.py`** – the same sweep as a callable (`trig()`), with an extra 1 s pause per step (10 s), different pulse offset (+2 instead of +2.5),
   and import-time side effects. The commented hook `if abs(error)<10 and abs(errory)<10: trigger.trig()` shows the intended condition: **centre error under 10 px**.
3. **Arduino channel 4 (commented out)** – if the commanded angles were unchanged for 15 consecutive frames, send `4180`/`40` twice with 1 s dwell and finish at 180°
   (a "double press"; rest position = 180°). The matching Arduino code (`Servo trig; attach(6)`) is also commented out.

**What the trigger physically actuates is not recorded anywhere in the code.** The new design therefore treats it as an *optional, disabled-by-default*
actuator behind explicit interlocks (see `docs/TRIGGER.md`). It is non-blocking and lives in its own state machine.

---------------------------------------------------------------------------
## 5. What the refactor does about each point

| Finding | Resolution (module) |
|---|---|
| NCNN on CPU | CUDA PyTorch FP16 on the RTX GPU, original `.pt` checkpoint (`inference.py`) |
| Stale/blocked camera | threaded capture, latest-frame mailbox (`camera.py`, `concurrency.py`) |
| Blocking serial | dedicated I/O thread, latest-command-wins, async telemetry (`servo_controller.py`) |
| Per-frame gain / wrong Y centre | time-based controller in px→deg with correct centres (`controller.py`) |
| No tracking / servo ping-pong | one deterministic target + tracker + state machine (`tracker.py`) |
| Y1/Y2 relationship | explicit `VerticalMechanism` with intersected limits (`controller.py`) |
| No safety | clamps at 3 layers (controller, serial layer, firmware), watchdogs, fault→SAFE_IDLE, clean shutdown |
| Blocking trigger | non-blocking state machine, off by default (`trigger.py`) |
| Fragile protocol | single checksummed packet with all three angles, optional telemetry; legacy commands still accepted by new firmware (`protocol.py`, firmware) |
