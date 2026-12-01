"""RAVAN power-up: the ~10 s start-up self-test shown by the desktop HUD.

Truthfulness rules (the HUD only ever displays what this module publishes):
  * Nothing is reported OK because a command was SENT. Every OK is backed by an answer from the hardware:
      - Arduino link   : the port opened, the firmware HELLO arrived (after the reset), telemetry is live, a ping came back.
      - Tilt / pan     : each move is ACKNOWLEDGED (A) and CONFIRMED (D) by the Arduino with its actual output angles
                         (firmware 2.1.0). When the camera is already streaming, the image is also checked for the motion
                         (the camera rides on the gimbal) - extra evidence, reported separately, never a substitute.
      - Trigger        : same handshake for a SAFE travel test (rest -> STARTUP_TRIGGER_TEST_DEG -> rest). It never goes to
                         the lock angle, and it ends at rest.
      - Camera         : frames measured (rate, resolution, latency).
      - Detection      : the weights' SHA-256 checked against their provenance file, GPU warm-up timed, and one real
                         inference run on a live camera frame.
  * The timeline (TIMELINE starts) is a MINIMUM: a stage never starts early, but a hardware check is never cut short to keep
    the schedule - the sequence simply runs long.
  * Heavy work (serial reset + handshake, camera open, model load, hashing) starts in background threads the moment RAVAN
    launches, so the checks are usually complete when their stage comes up.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("ravan.startup")

# key, title, subtitle, earliest start (s after the HUD appeared on screen)
TIMELINE: List[Tuple[str, str, str, float]] = [
    ("link", "ARDUINO LINK", "Fire-control link", 1.0),
    ("tilt", "TILT SERVO", "Elevation axis", 2.0),
    ("pan", "PAN SERVO", "Azimuth axis", 4.0),
    ("trigger", "TRIGGER SERVO", "Release mechanism", 6.0),
    ("vision", "VISION CORE", "Optical sensor", 7.0),
    ("detect", "DETECTION ENGINE", "Neural inference", 8.5),
    ("verify", "FINAL VERIFICATION", "System integrity", 9.5),
]
START = {k: s for k, _, _, s in TIMELINE}


class StartupAborted(Exception):
    """The operator pressed Q during the power-up (or the power-up could not continue)."""

    def __init__(self, reason: str, code: int = 0) -> None:
        super().__init__(reason)
        self.code = code


class _Worker(threading.Thread):
    def __init__(self, name: str, fn: Callable[[], Any]) -> None:
        super().__init__(name=f"startup-{name}", daemon=True)
        self.fn = fn
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.t_done = 0.0
        self.finished = threading.Event()

    def run(self) -> None:
        try:
            self.result = self.fn()
        except BaseException as exc:                     # noqa: BLE001 - reported on the HUD, never swallowed silently
            self.error = exc
            log.error("start-up %s failed: %s", self.name, exc)
        finally:
            self.t_done = time.perf_counter()
            self.finished.set()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance_sha(path: str) -> Optional[str]:
    stem = os.path.splitext(path)[0]
    try:
        with open(stem + ".provenance.json", encoding="utf-8") as fh:
            v = json.load(fh).get("sha256")
        return str(v).lower() if v else None
    except (OSError, ValueError):
        return None


def _gray_small(frame: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)


class StartupSequence:
    PUBLISH_HZ = 20.0

    def __init__(self, pipe: Any) -> None:
        self.p = pipe
        self.web = pipe.web
        self.t_launch = time.perf_counter()
        self.t0: Optional[float] = None
        self._lock = threading.RLock()
        self._last_pub = 0.0
        self._link_events: List[Tuple[float, str]] = []
        self._log: List[Dict[str, Any]] = []
        self._stages: Dict[str, Dict[str, Any]] = {
            k: {"key": k, "title": t, "sub": s, "status": "pending", "lines": [], "detail": {}, "t_start": None, "t_end": None}
            for k, t, s, _ in TIMELINE}
        self._current: Optional[str] = None
        self._phase = "boot"
        self._summary: List[Dict[str, Any]] = []
        self._verdict: Optional[Dict[str, Any]] = None
        self._abort = threading.Event()
        self._enter = False
        self._trig_deg: Optional[float] = None
        self._preview_t = 0.0
        self._preview_dets: Optional[List[Dict[str, Any]]] = None
        self.faults: List[str] = []
        self.warnings: List[str] = []
        self.fatal = False                        # no vision possible: only Q is offered
        self.inhibit_motion = False               # a servo / link check failed: continue with motion + fire control OFF
        self.result: Dict[str, str] = {}          # summary key -> ok | warn | fail | skip
        self.host: Dict[str, Any] = {}
        self.warm_ms: Optional[float] = None
        self.t_engine_loaded = 0.0

    # ================================================================== public
    def run(self) -> None:
        p = self.p
        p._prepare_detector_cfg()
        self.cfg = p.cfg
        self.w_hash = _Worker("hash", self._hash_models)
        self.w_camera = _Worker("camera", self._camera_job)
        self.w_engine = _Worker("engine", self._engine_job)
        self.w_link = _Worker("link", self._link_job) if p.opts.serial != "none" else None
        for w in (self.w_hash, self.w_engine, self.w_camera, self.w_link):
            if w is not None:
                w.start()
        self._publish(force=True)
        self._wait_for_hud()
        self.t0 = time.perf_counter()
        log.warning("start-up sequence: HUD on screen %.2f s after launch", self.t0 - self.t_launch)
        self._sleep_until(START["link"])
        self._phase = "stages"
        for fn in (self._stage_link, self._stage_tilt, self._stage_pan, self._stage_trigger, self._stage_vision,
                   self._stage_detect, self._stage_verify):
            fn()
        self._finish()

    # ================================================================== background jobs (start at launch)
    def _hash_models(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for key, path in (("A", self.cfg.resolved_model_path()), ("B", self.cfg.resolved_model_b_path())):
            info: Dict[str, Any] = {"path": path, "present": os.path.isfile(path)}
            if info["present"]:
                info["mb"] = os.path.getsize(path) / 1e6
                info["sha"] = _sha256(path)
                info["expected"] = _provenance_sha(path)
                info["match"] = None if info["expected"] is None else info["sha"] == info["expected"]
            out[key] = info
        return out

    def _engine_job(self) -> Any:
        """Load the detector, then warm the GPU path with the real frame geometry as soon as the camera reports it."""
        p = self.p
        if p.opts.engine is not None:
            p._owns_engine = False
            eng = p.opts.engine
        else:
            p._owns_engine = True
            eng = p._make_engine(p.cfg)
        self.t_engine_loaded = time.perf_counter()
        self.w_camera.finished.wait()
        if self.w_camera.error is None:
            t = time.perf_counter()
            eng.warmup(p._frame_shape)
            self.warm_ms = (time.perf_counter() - t) * 1000.0
        return eng

    def _camera_job(self) -> None:
        p = self.p
        src, realtime = p._open_source()
        p._make_capture(src, realtime)
        p.camera.start()
        p._camera_started = True

    def _link_job(self) -> None:
        def created(servo: Any) -> None:
            servo.on_state_change = lambda s: self._link_events.append((time.perf_counter(), s.value))
            servo.on_wire = lambda d, text: self._wire(d, text)
        self.p._start_serial_link(on_created=created)

    # ================================================================== state + publishing
    def now(self) -> float:
        return time.perf_counter() - (self.t0 if self.t0 is not None else self.t_launch)

    def _wire(self, direction: str, text: str) -> None:
        with self._lock:
            self._log.append({"t": round(self.now(), 3), "d": direction, "m": text})
            del self._log[:-48]

    def _sys(self, text: str) -> None:
        self._wire("SYS", text)

    def _begin(self, key: str) -> Dict[str, Any]:
        self._sleep_until(START[key])
        st = self._stages[key]
        st["status"], st["t_start"] = "active", round(self.now(), 3)
        self._current = key
        self._sys(f"STAGE {st['title']}")
        self._publish(force=True)
        return st

    def _line(self, key: str, lid: str, label: str, value: str = "", state: str = "wait", **extra: Any) -> None:
        with self._lock:
            lines = self._stages[key]["lines"]
            for ln in lines:
                if ln["id"] == lid:
                    ln.update(label=label, value=value, state=state, t=round(self.now(), 3), **extra)
                    break
            else:
                lines.append({"id": lid, "label": label, "value": value, "state": state, "t": round(self.now(), 3), **extra})
        if state in ("ok", "fail", "warn"):
            (log.error if state == "fail" else log.info)("start-up %s | %s: %s", key, label, value)
        self._publish(force=True)

    def _end(self, key: str, status: str, check: str, value: str) -> None:
        st = self._stages[key]
        self._line(key, "check", check, value, {"ok": "ok", "fail": "fail", "warn": "warn", "skip": "info"}[status], check=True)
        st["status"], st["t_end"] = status, round(self.now(), 3)
        self._publish(force=True)
        self._pause(0.12)

    def _servo_live(self) -> Optional[Dict[str, float]]:
        s = self.p.servo
        st = s.stats().last_status if s is not None else None
        if st is None:
            return None
        return {"x": st.x / 10.0, "y1": st.y1 / 10.0, "y2": st.y2 / 10.0, "trig": self._trig_deg}

    def _state(self) -> Dict[str, Any]:
        cfg = self.cfg if hasattr(self, "cfg") else self.p.cfg
        with self._lock:
            return {
                "v": 1, "phase": self._phase, "t": round(self.now(), 3), "since_launch": round(time.perf_counter() - self.t_launch, 3),
                "started": self.t0 is not None, "stage": self._current,
                "timeline": [{"key": k, "start": s} for k, _, _, s in TIMELINE],
                "stages": [self._stages[k] for k, _, _, _ in TIMELINE],
                "log": list(self._log), "summary": self._summary, "verdict": self._verdict, "host": self.host,
                "servo": self._servo_live(),
                "limits": {"x": [cfg.servo_x_min, cfg.servo_x_max, cfg.servo_x_center],
                           "y1": [cfg.servo_y1_min, cfg.servo_y1_max, cfg.servo_y1_center],
                           "trig": [0.0, 180.0, cfg.trigger_rest_deg, cfg.trigger_lock_deg, cfg.startup_trigger_test_deg]},
                "preview_dets": self._preview_dets,
            }

    def _publish(self, force: bool = False) -> None:
        now = time.perf_counter()
        if self.web is None or (not force and now - self._last_pub < 1.0 / self.PUBLISH_HZ):
            return
        self._last_pub = now
        self.web.publish_init(self._state())

    def _poll(self) -> None:
        """Called from every wait: publishes live values, streams the camera preview, handles Q / ENTER."""
        self._publish()
        cam = self.p.camera
        if (self.web is not None and cam is not None and getattr(self.p, "_camera_started", False)
                and self._phase in ("stages", "verdict") and time.perf_counter() - self._preview_t > 1.0 / 15.0):
            item = cam.slot.get(0, timeout=0)
            if item is not None:
                self._preview_t = time.perf_counter()
                self.web.publish_frame(item[1].frame)
        web = self.web
        if web is None:
            return
        while True:
            try:
                code = web.keys.get_nowait()
            except Exception:
                return
            if code in (ord("q"), 27):
                self._abort.set()
                raise StartupAborted("operator quit during start-up")
            if code == 13:
                self._enter = True
            # every other key is DISCARDED: an F pressed during the power-up must not fire later

    def _pause(self, s: float) -> None:
        end = time.perf_counter() + s
        while time.perf_counter() < end:
            self._poll()
            time.sleep(0.01)

    def _sleep_until(self, t_rel: float) -> None:
        while self.now() < t_rel:
            self._poll()
            time.sleep(0.01)

    def _wait(self, cond: Callable[[], bool], timeout: float) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if cond():
                return True
            self._poll()
            time.sleep(0.01)
        return cond()

    def _wait_for_hud(self) -> None:
        ready = self.p._ui_ready
        if self.web is None:
            return
        if not self._wait(ready.is_set, 30.0):
            log.warning("no HUD connected within 30 s: running the start-up sequence anyway")

    # ================================================================== stages
    def _link_state_seen(self, name: str) -> Optional[float]:
        for t, s in list(self._link_events):
            if s == name:
                return t
        return None

    def _stage_link(self) -> None:
        key = "link"
        self._begin(key)
        p, cfg = self.p, self.cfg
        if self.w_link is None:
            self._line(key, "port", "SERIAL LINK", "DISABLED (--no-serial)", "info")
            self.result["arduino"] = "skip"
            self.inhibit_motion = True
            self._end(key, "skip", "ARDUINO LINK", "NOT USED")
            return
        w = self.w_link
        self._line(key, "port", "SERIAL PORT", "OPENING...", "wait")
        opened = self._wait(lambda: self._link_state_seen("HANDSHAKE") is not None or w.finished.is_set(), 15.0)
        servo = p.servo
        if self._link_state_seen("HANDSHAKE") is not None and servo is not None:
            st = servo.stats()
            self._line(key, "port", "SERIAL PORT", f"{st.port} · {cfg.baud_rate} BAUD", "ok")
            self._sys(f"OPEN {st.port} {cfg.baud_rate} 8N1 - DTR RESET")
        elif not opened or w.error is not None:
            return self._link_failed(key, w.error or TimeoutError("serial port did not open"))
        self._pause(0.15)
        self._line(key, "mcu", "ARDUINO", "CONNECTING...", "wait")
        self._wait(w.finished.is_set, cfg.serial_handshake_timeout_s + 6.0)
        if w.error is not None or not w.finished.is_set():
            return self._link_failed(key, w.error or TimeoutError("no handshake"))
        fw = servo.firmware
        t_hs, t_ready = self._link_state_seen("HANDSHAKE"), self._link_state_seen("READY")
        boot = f" · BOOT {(t_ready - t_hs) * 1000:.0f} ms" if t_hs and t_ready else ""
        self._sys(f"RX HELLO,RAVAN,{fw.protocol},{fw.firmware},... (firmware banner after reset)")
        self._line(key, "mcu", "ARDUINO", f"RESPONDING · FW {fw.firmware}{boot}", "ok")
        self._pause(0.15)
        (xl, xh), (yl, yh), _ = fw.limits_deg()
        self._line(key, "hs", "HANDSHAKE", f"VERIFIED · PROTOCOL {fw.protocol} · LIMITS X {xl:.0f}-{xh:.0f} Y {yl:.0f}-{yh:.0f}", "ok")
        self._pause(0.15)
        self._line(key, "telem", "TELEMETRY", "WAITING...", "wait")
        if self._wait(lambda: servo.stats().last_status is not None, 1.5):
            self._line(key, "telem", "TELEMETRY", f"LIVE · {1000.0 / 100:.0f} HZ STATUS STREAM", "ok")
        else:
            self._line(key, "telem", "TELEMETRY", "NO STATUS LINES", "fail")
            self.faults.append("Arduino sends no telemetry")
        self._wait(lambda: math.isfinite(servo.stats().ping_rtt_ms), 1.5)
        rtt = servo.stats().ping_rtt_ms
        if math.isfinite(rtt):
            self._line(key, "rtt", "ROUND TRIP", f"{rtt:.1f} ms", "ok")
            self._sys(f"PING RTT {rtt:.2f} ms")
        if servo.supports_calibration:
            self._line(key, "cal", "MOVE CONFIRMATION", f"SUPPORTED · FW {fw.firmware}", "ok")
        else:
            self._line(key, "cal", "MOVE CONFIRMATION", f"FW {fw.firmware} CANNOT CONFIRM MOVES - FLASH 2.1.0", "fail")
            self.faults.append(f"firmware {fw.firmware} cannot confirm servo moves")
        ok = servo.healthy or servo.stats().last_status is not None
        self.result["arduino"] = "ok" if ok else "fail"
        self._end(key, "ok" if ok else "fail", "ARDUINO LINK", "ESTABLISHED" if ok else "UNSTABLE")

    def _link_failed(self, key: str, exc: BaseException) -> None:
        msg = str(exc).splitlines()[0]
        if msg.startswith("serial: "):
            msg = msg[8:]
        self._line(key, "mcu", "ARDUINO", "NO RESPONSE", "fail")
        self._line(key, "err", "FAULT", msg.upper()[:120], "fail")
        self.faults.append(f"Arduino link: {msg}")
        self.result["arduino"] = "fail"
        self.inhibit_motion = True
        self.p._abandon_serial()
        self._end(key, "fail", "ARDUINO LINK", "FAILED")

    def _motion_precheck(self, key: str, label: str) -> bool:
        p = self.p
        if p.servo is None or self.result.get("arduino") != "ok":
            self._line(key, "pre", label, "NO ARDUINO LINK", "fail")
            return False
        if not p.servo.supports_calibration:
            self._line(key, "pre", label, "FIRMWARE CANNOT CONFIRM MOVES", "fail")
            return False
        if not p._want_motion:
            self._line(key, "pre", label, "MOTION DISABLED - START WITH --enable-motion", "info")
            return False
        return True

    def _frame(self) -> Optional[Tuple[int, Any]]:
        cam = self.p.camera
        if cam is None or not getattr(self.p, "_camera_started", False) or not self.cfg.startup_optical_check:
            return None
        return cam.slot.get(0, timeout=0)

    def _frame_after(self, t_after: float, timeout: float = 0.4) -> Optional[Any]:
        cam = self.p.camera
        end = time.perf_counter() + timeout
        seq = 0
        while time.perf_counter() < end:
            item = cam.slot.get(seq, timeout=0.05)
            if item is not None:
                seq, pkt = item
                if pkt.t_capture > t_after:
                    return pkt
        return None

    def _optical(self, before: Any, after: Any, noise: float) -> Tuple[str, str]:
        """Did the camera (which rides on the gimbal) see the move? Mean absolute change of a downscaled grey image, relative
        to the frame-to-frame noise measured while still. Low-texture scenes are reported as inconclusive, never as OK."""
        a, b = _gray_small(before.frame), _gray_small(after.frame)
        if float(a.std()) < 6.0:
            return "info", "OPTICAL INCONCLUSIVE (LOW TEXTURE)"
        if noise > 8.0:                                  # the scene itself is changing (people moving, a video source): no evidence
            return "info", f"OPTICAL INCONCLUSIVE (SCENE NOT STILL · NOISE {noise:.1f})"
        diff = float(np.mean(np.abs(a - b)))
        if diff >= max(4.0, 3.0 * noise):
            return "ok", f"CAMERA SAW MOTION · Δ {diff:.1f} (NOISE {noise:.1f})"
        return "warn", f"CAMERA SAW NO MOTION · Δ {diff:.1f} (NOISE {noise:.1f}) - CHECK SERVO POWER"

    def _noise(self) -> Optional[float]:
        a = self._frame()
        if a is None:
            return None
        b = self._frame_after(a[1].t_capture, 0.3)
        if b is None:
            return None
        return float(np.mean(np.abs(_gray_small(a[1].frame) - _gray_small(b.frame))))

    def _axis_stage(self, key: str, check: str, steps: List[Tuple[str, str, str, float, float]], axis: str) -> None:
        """steps: (id, glyph, label, x, y1). Every move needs the Arduino's A + D; the camera check is extra evidence."""
        st = self._begin(key)
        p, cfg = self.p, self.cfg
        rest = cfg.trigger_rest_deg
        if not self._motion_precheck(key, "SELF-TEST"):
            skip = not (p.servo is not None and self.result.get("arduino") == "ok" and p.servo.supports_calibration)
            self.result[key] = "fail" if skip else "skip"
            if skip:
                self.faults.append(f"{check.lower()} could not be verified")
                self.inhibit_motion = True
            self._end(key, "fail" if skip else "skip", check, "FAILED" if skip else "SKIPPED")
            return
        self._line(key, "cal", "CALIBRATING", "ARDUINO MOVE HANDSHAKE (C → A → D)", "info")
        noise = self._noise()
        ok, optical = True, []
        t_stage = self.now()
        for i, (sid, glyph, label, x, y1) in enumerate(steps):
            self._sleep_until(t_stage + 0.2 + 0.55 * i)
            y2 = p._mech_y2(y1)
            angle = y1 if axis == "tilt" else x
            st["detail"].update(target=angle)
            self._line(key, sid, f"{glyph} {label}", f"COMMAND {angle:.1f}°", "wait", glyph=glyph)
            before = self._frame()
            r = p.servo.calibrate_move(x, y1, y2, rest, timeout_s=cfg.startup_move_timeout_s, abort=self._abort)
            if self._abort.is_set():
                raise StartupAborted("operator quit during start-up")
            if not r.ok:
                self._line(key, sid, f"{glyph} {label}", f"NOT CONFIRMED - {r.reason.upper()}", "fail", glyph=glyph)
                ok = False
                break
            got = r.reported[1] if axis == "tilt" else r.reported[0]
            self._line(key, sid, f"{glyph} {label}", f"MOVEMENT CONFIRMED · {got:.1f}°", "ok", glyph=glyph,
                       ack_ms=round(r.ack_ms or 0.0, 1), done_ms=round(r.done_ms or 0.0, 1))
            if before is not None and noise is not None:
                after = self._frame_after(time.perf_counter() + 0.03)
                if after is not None:
                    optical.append(self._optical(before[1], after, noise))
        if not ok:                                        # leave the gimbal centred if at all possible
            p.servo.calibrate_move(cfg.servo_x_center, cfg.servo_y1_center, p._mech_y2(cfg.servo_y1_center), rest, timeout_s=1.0)
            self.faults.append(f"{check.lower()} failed")
            self.inhibit_motion = True
            self.result[key] = "fail"
            self._end(key, "fail", check, "FAILED")
            return
        status = "ok"
        if optical:
            states = [s for s, _ in optical]
            best = next((o for o in optical if o[0] == "ok"), None) or next((o for o in optical if o[0] == "warn"), optical[0])
            if "ok" in states:
                self._line(key, "opt", "OPTICAL CROSS-CHECK", f"{best[1]} · {states.count('ok')}/{len(states)} MOVES", "ok")
            elif "warn" in states:
                self._line(key, "opt", "OPTICAL CROSS-CHECK", best[1], "warn")
                self.warnings.append(f"{check.lower()}: camera saw no motion")
                status = "warn"
            else:
                self._line(key, "opt", "OPTICAL CROSS-CHECK", best[1], "info")
        self.result[key] = status
        self._end(key, status, check, "OK" if status == "ok" else "OK · ADVISORY")

    def _stage_tilt(self) -> None:
        c = self.cfg
        mech_lo, mech_hi = self.p._tilt_range()
        up = max(mech_lo, c.servo_y1_center - c.startup_tilt_test_deg)          # Y1 below centre = camera UP
        down = min(mech_hi, c.servo_y1_center + c.startup_tilt_test_deg)
        self._stages["tilt"]["detail"] = {"min": mech_lo, "max": mech_hi, "center": c.servo_y1_center, "up": up, "down": down}
        self._axis_stage("tilt", "TILT CHECK", [("up", "▲", "UP", c.servo_x_center, up), ("down", "▼", "DOWN", c.servo_x_center, down),
                                                ("ctr", "◆", "CENTRE", c.servo_x_center, c.servo_y1_center)], "tilt")

    def _stage_pan(self) -> None:
        c = self.cfg
        if not c.servo_x_enabled:
            self._begin("pan")
            self._line("pan", "pre", "PAN AXIS", "DISABLED (TILT-ONLY MODE)", "info")
            self.result["pan"] = "skip"
            self._end("pan", "skip", "PAN CHECK", "SKIPPED")
            return
        d = c.startup_pan_test_deg
        left = min(max(c.servo_x_center - d * c.servo_x_direction, c.servo_x_min), c.servo_x_max)   # bearing - = left
        right = min(max(c.servo_x_center + d * c.servo_x_direction, c.servo_x_min), c.servo_x_max)
        self._stages["pan"]["detail"] = {"min": c.servo_x_min, "max": c.servo_x_max, "center": c.servo_x_center, "left": left,
                                         "right": right, "dir": c.servo_x_direction}
        self._axis_stage("pan", "PAN CHECK", [("left", "◀", "LEFT", left, c.servo_y1_center), ("right", "▶", "RIGHT", right, c.servo_y1_center),
                                              ("ctr", "◆", "CENTRE", c.servo_x_center, c.servo_y1_center)], "pan")

    def _stage_trigger(self) -> None:
        key = "trigger"
        st = self._begin(key)
        p, c = self.p, self.cfg
        rest, test, lock = c.trigger_rest_deg, c.startup_trigger_test_deg, c.trigger_lock_deg
        st["detail"] = {"rest": rest, "test": test, "lock": lock}
        fitted = p.servo is not None and p.servo.firmware is not None and p.servo.firmware.trigger_enabled
        if not c.trigger_enabled or (p.servo is not None and p.servo.firmware is not None and not fitted):
            self._line(key, "pre", "TRIGGER SERVO", "NOT FITTED / DISABLED", "info")
            self.result[key] = "skip"
            self._end(key, "skip", "TRIGGER CHECK", "NOT FITTED")
            return
        if not self._motion_precheck(key, "SYSTEM CHECK"):
            bad = not (p.servo is not None and self.result.get("arduino") == "ok" and p.servo.supports_calibration)
            self.result[key] = "fail" if bad else "skip"
            if bad:
                self.faults.append("trigger check could not be verified")
                self.inhibit_motion = True
            self._end(key, "fail" if bad else "skip", "TRIGGER CHECK", "FAILED" if bad else "SKIPPED")
            return
        # safety: the test travel must stay strictly between rest and the lock angle (never latch / release anything)
        safe = (min(rest, lock) < test < max(rest, lock)) or (test - rest) * (lock - rest) < 0
        if not safe or test == rest:
            self._line(key, "pre", "SAFE TRAVEL", f"REFUSED: TEST ANGLE {test:.0f}° REACHES THE {lock:.0f}° LOCK", "fail")
            self.faults.append("trigger test angle is not safe")
            self.result[key] = "fail"
            self._end(key, "fail", "TRIGGER CHECK", "REFUSED")
            return
        self._line(key, "safe", "SAFE TRAVEL", f"REST {rest:.0f}° → {test:.0f}° → {rest:.0f}° · LOCK {lock:.0f}° NOT ENGAGED", "info")
        self._trig_deg = rest
        x, y1 = c.servo_x_center, c.servo_y1_center
        ok = True
        for i, (sid, label, ang) in enumerate((("pos", "POSITION", test), ("ret", "RETURN", rest))):
            self._pause(0.25 if i == 0 else 0.1)
            self._line(key, sid, label, f"COMMAND {ang:.0f}°", "wait")
            r = p.servo.calibrate_move(x, y1, p._mech_y2(y1), ang, timeout_s=c.startup_move_timeout_s, abort=self._abort)
            if self._abort.is_set():
                raise StartupAborted("operator quit during start-up")
            if not r.ok:
                self._line(key, sid, label, f"NOT CONFIRMED - {r.reason.upper()}", "fail")
                ok = False
                break
            self._trig_deg = r.reported[3]
            self._line(key, sid, label, f"VERIFIED · {r.reported[3]:.0f}°", "ok", ack_ms=round(r.ack_ms or 0, 1), done_ms=round(r.done_ms or 0, 1))
        if not ok:
            r = p.servo.calibrate_move(x, y1, p._mech_y2(y1), rest, timeout_s=1.0)        # make sure it ends at rest
            if r.ok:
                self._trig_deg = rest
            self.faults.append("trigger servo check failed")
            self.inhibit_motion = True
            self.result[key] = "fail"
            self._end(key, "fail", "TRIGGER CHECK", "FAILED")
            return
        self.result[key] = "ok"
        self._end(key, "ok", "TRIGGER CHECK", f"OK · AT REST {rest:.0f}°")

    def _stage_vision(self) -> None:
        key = "vision"
        st = self._begin(key)
        p, c = self.p, self.cfg
        w = self.w_camera
        self._line(key, "link", "CAMERA LINK", "CONNECTING...", "wait")
        self._wait(w.finished.is_set, 20.0)
        if w.error is not None or not w.finished.is_set():
            msg = str(w.error or "camera did not open within 20 s").splitlines()[0]
            self._line(key, "link", "CAMERA LINK", msg.upper()[:120], "fail")
            self.faults.append(f"camera: {msg}")
            self.fatal = True
            self.result["camera"] = self.result["vision"] = "fail"
            self._end(key, "fail", "VISION CORE", "OFFLINE")
            return
        src = p.camera.source
        name = (getattr(src, "device_name", "") or type(src).__name__).replace("®", "").replace("(TM)", "").strip()
        backend = getattr(getattr(src, "cfg", None), "camera_backend", "file") if hasattr(src, "cfg") else "file"
        self._line(key, "link", "CAMERA LINK", f"CONNECTED · {name.upper()} · {backend.upper()}", "ok")
        self.result["camera"] = "ok"
        self._pause(0.3)
        fps = p.camera.fps.rate()
        nominal = float(getattr(src, "fps", 0.0) or c.camera_fps)
        stable = fps >= 0.75 * nominal and not p.camera.stalled()
        self._line(key, "stream", "VIDEO STREAM", f"{'STABLE' if stable else 'UNSTABLE'} · {fps:.1f} FPS", "ok" if stable else "warn")
        if not stable:
            self.warnings.append(f"camera delivers {fps:.1f} fps")
        self._pause(0.25)
        h, w_ = p._frame_shape
        st["detail"] = {"w": w_, "h": h, "fps": round(fps, 1), "name": name}
        self._line(key, "res", "RESOLUTION", f"{w_} × {h}", "ok")
        self._pause(0.25)
        age = p.camera.frame_age() * 1000.0
        fourcc = getattr(src, "fourcc", "") or "-"
        ok_age = age < 500.0
        self._line(key, "pipe", "FRAME PIPELINE", f"READY · {fourcc} · FRAME AGE {age:.0f} ms", "ok" if ok_age else "warn")
        status = "ok" if stable and ok_age else "warn"
        self.result["vision"] = status
        self._end(key, status, "VISION CORE", "ONLINE")

    def _stage_detect(self) -> None:
        key = "detect"
        st = self._begin(key)
        p, c = self.p, self.cfg
        active = c.detector
        arch = {"A": "YOLO11N", "B": "RF-DETR"}
        self._line(key, "model", f"MODEL {active} · {arch[active]}", "LOADING WEIGHTS...", "wait")
        self._wait(self.w_engine.finished.is_set, 180.0)
        if self.w_engine.error is not None or not self.w_engine.finished.is_set():
            msg = str(self.w_engine.error or "model did not load").splitlines()[0]
            self._line(key, "model", f"MODEL {active} · {arch[active]}", msg.upper()[:120], "fail")
            self.faults.append(f"detector: {msg}")
            self.fatal = True
            self.result["model"] = self.result["tracking"] = "fail"
            self._end(key, "fail", "DETECTION ENGINE", "OFFLINE")
            return
        p.engine = self.w_engine.result
        self._wait(self.w_hash.finished.is_set, 10.0)
        hashes = self.w_hash.result or {}
        info = hashes.get(active, {})
        verified = info.get("match")
        sha_txt = {True: "SHA-256 VERIFIED", False: "SHA-256 MISMATCH", None: "NO PROVENANCE HASH"}[verified]
        if p.camera is None or self.result.get("camera") != "ok":
            self._line(key, "model", f"MODEL {active} · {arch[active]}", "LOADED · NO CAMERA FOR WARM-UP", "fail")
            self.fatal = True
            self.result["model"] = "fail"
            self._end(key, "fail", "DETECTION ENGINE", "OFFLINE")
            return
        if self.warm_ms is None:
            t = time.perf_counter()
            p.engine.warmup(p._frame_shape)
            self.warm_ms = (time.perf_counter() - t) * 1000.0
        warm_ms = self.warm_ms
        gpu = getattr(getattr(p.engine, "report", None), "device_name", "") or "GPU"
        self.host["gpu"] = gpu
        self._line(key, "model", f"MODEL {active} · {arch[active]}", f"READY · {sha_txt} · {info.get('mb', 0):.0f} MB",
                   "ok" if verified is not False else "warn")
        if verified is False:
            self.warnings.append(f"Model {active} weights differ from their provenance hash")
        self._pause(0.15)
        other = "B" if active == "A" else "A"
        oi = hashes.get(other, {})
        if oi.get("present"):
            otxt = {True: "SHA-256 VERIFIED", False: "SHA-256 MISMATCH", None: "WEIGHTS PRESENT"}[oi.get("match")]
            self._line(key, "standby", f"MODEL {other} · {arch[other]}", f"STANDBY · {otxt}", "info" if oi.get("match") is not False else "warn")
        else:
            self._line(key, "standby", f"MODEL {other} · {arch[other]}", "NOT INSTALLED", "info")
        self._pause(0.15)
        self._line(key, "infer", "INFERENCE", "RUNNING ON LIVE FRAME...", "wait")
        item = p.camera.slot.get(0, timeout=0.5)
        if item is None:
            self._line(key, "infer", "INFERENCE", "NO LIVE FRAME", "fail")
            self.fatal = True
            self.result["model"] = "fail"
            self._end(key, "fail", "DETECTION ENGINE", "OFFLINE")
            return
        frame = item[1].frame
        try:
            dets, tm = p.engine.infer(frame)
        except Exception as exc:                                     # noqa: BLE001
            self._line(key, "infer", "INFERENCE", f"FAILED · {exc}".upper()[:120], "fail")
            self.faults.append(f"inference: {exc}")
            self.fatal = True
            self.result["model"] = "fail"
            self._end(key, "fail", "DETECTION ENGINE", "OFFLINE")
            return
        ms = float(getattr(tm, "total_ms", 0.0) or 0.0)
        n = len(dets)
        self._preview_dets = [{"b": [round(float(v), 1) for v in dets.xyxy[i]], "c": round(float(dets.conf[i]), 3), "k": int(dets.cls[i])}
                              for i in range(n)]
        self.web and self.web.publish_frame(frame)
        self._preview_t = time.perf_counter() + 0.6                   # hold the analysed frame on screen briefly
        st["detail"] = {"w": frame.shape[1], "h": frame.shape[0], "foe": int(p.engine.foe_id)}
        self._line(key, "infer", "INFERENCE", f"READY · {ms:.1f} ms · {n} CONTACT{'S' if n != 1 else ''} ON LIVE FRAME · WARM-UP {warm_ms:.0f} ms", "ok")
        self.result["model"] = "ok" if verified is not False else "warn"
        self._pause(0.15)
        p._make_control()
        self._line(key, "track", "TRACKING", f"READY · {c.tracker_type.upper()} · {c.predictor.upper()} PREDICTOR", "ok")
        self.result["tracking"] = "ok"
        self._end(key, self.result["model"], "DETECTION ENGINE", "ONLINE")

    def _stage_verify(self) -> None:
        key = "verify"
        self._begin(key)
        p, c = self.p, self.cfg
        if p.servo is not None and p.ctrl is not None and self.result.get("arduino") == "ok":
            p._sync_from_telemetry(wait=1.0)
        if self.inhibit_motion or self.fatal:
            p._want_motion = False
            p.cfg = self.cfg = dataclasses.replace(p.cfg, trigger_enabled=False)
        if not self.fatal:
            p._setup_trigger()
            p._setup_recording()
        armed = p._want_motion and p.servo is not None
        self._line(key, "lock", "INTERLOCKS", "ARMED · SERVO MOTION ENABLED" if armed else "MOTION INHIBITED", "ok" if armed else "info")
        self._pause(0.12)
        if p.shot is not None:
            self._line(key, "fire", "FIRE CONTROL", f"{'AUTO' if p.shot.auto else 'MANUAL'} · LOAD WINDOW {c.trigger_startup_hold_s:.0f} s AFTER LIVE", "ok")
        else:
            self._line(key, "fire", "FIRE CONTROL", "DISABLED", "info")
        self._pause(0.12)
        r = self.result
        tiles = [("arduino", "ARDUINO"), ("tilt", "TILT"), ("pan", "PAN"), ("trigger", "TRIGGER"), ("camera", "CAMERA"),
                 ("vision", "VISION CORE"), ("model", "MODEL"), ("tracking", "TRACKING")]
        words = {"ok": "OK", "warn": "ADVISORY", "fail": "FAILED", "skip": "SKIPPED"}
        self._summary = [{"key": k, "label": lbl, "state": r.get(k, "fail"), "value": words[r.get(k, "fail")]} for k, lbl in tiles]
        fails = [t for t in self._summary if t["state"] == "fail"]
        self._end(key, "fail" if fails else ("warn" if self.warnings else "ok"), "SYSTEM INTEGRITY",
                  f"{len(fails)} FAULT{'S' if len(fails) != 1 else ''}" if fails else "VERIFIED")

    def _finish(self) -> None:
        fails = [t for t in self._summary if t["state"] == "fail"]
        skips = [t for t in self._summary if t["state"] == "skip"]
        if self.fatal:
            title = "SYSTEM FAULT"
        elif fails:
            title = "SYSTEM CHECK FAILED"
        elif skips:
            title = "SYSTEMS ONLINE · " + " / ".join(t["label"] for t in skips) + " NOT TESTED"
        elif self.warnings:
            title = "SYSTEMS VERIFIED · ADVISORY"
        else:
            title = "ALL SYSTEMS VERIFIED"
        self._verdict = {"ok": not fails and not self.fatal, "title": title, "faults": self.faults, "warnings": self.warnings,
                         "fatal": self.fatal, "continue": bool(fails) and not self.fatal, "t": round(self.now(), 3)}
        self._phase = "verdict"
        self._current = None
        log.warning("start-up verdict at T+%.2f s: %s%s", self.now(), title, f" - {'; '.join(self.faults)}" if self.faults else "")
        self._publish(force=True)
        if self.fatal:
            while True:                                              # only Q (or closing the window) leaves a fatal fault
                self._pause(0.1)
        if fails:
            self._enter = False
            while not self._enter:                                   # the operator must acknowledge: ENTER continues, Q quits
                self._pause(0.05)
            log.warning("operator continued after start-up faults: motion and fire control inhibited")
        self._phase = "live"
        self._publish(force=True)
