"""Pipeline: camera -> GPU inference -> tracker/state machine -> controller -> servo I/O thread, plus display and shutdown.

Threads
    camera-capture   reads frames, keeps only the newest                      (camera.py)
    vision           newest frame -> infer -> track -> control -> publish     (this file; never waits for serial or display)
    serial-io        newest command -> Arduino, telemetry in                  (servo_controller.py)
    trigger-sequencer  optional actuator sequence                             (trigger.py)
    main             display / keyboard / watchdogs / ordered shutdown        (cv2.imshow must stay on one thread)

Operator keys (HUD or window): M manual control (arrow keys turn the gimbal, SHIFT = fine; detections + firing solution on screen),
F fire (trigger 40 -> 90 if locked; nothing else moves), R reload (pan / tilt -> 90, trigger 90 for TRIGGER_STARTUP_HOLD_S, lock 40,
then back to where a target was tracked just before R), A automatic shooting on / off, ENTER trigger toggle, H centre, E motion, Q quit.

Every failure ends in SAFE_IDLE (no new motion commands, firmware told to hold) with a logged reason; nothing is swallowed.
"""
from __future__ import annotations

import csv
import dataclasses
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import winutil
from camera import CameraCapture, CameraError, FrameSource, make_source
from concurrency import LatestSlot
from config import Config, resolve_path
from controller import CameraGeometry, ControlError, ControlOutput, ServoAngles, TargetController
from detections import Detections
from diagnostics import PipelineStats
from inference import GPUInference, InferenceError
from servo_controller import LinkState, SerialSetupError, ServoController
from tracker import TargetObservation, TargetState, TargetTracker, make_backend
from aiming import AimModel, Body, ShotController, Solution, body_of, draw_crosshair
from manual import CV_ARROWS, ManualJog, decode as decode_arrow
from telemetry import Telemetry
from trigger import TriggerLogic, TriggerSequencer

log = logging.getLogger("ravan.pipeline")

EXIT_OK, EXIT_SETUP, EXIT_CAMERA, EXIT_INFERENCE, EXIT_CONTROL, EXIT_SERIAL = 0, 1, 2, 3, 4, 5


@dataclass
class RunOptions:
    source: Optional[str] = None             # None -> cfg.source ("camera")
    serial: str = "real"                     # real | mock | none
    display: Optional[bool] = None           # None -> cfg.display_enabled
    paced: bool = True                       # pace file sources like a camera
    paced_fps: float = 30.0
    trace: Optional[bool] = None
    motion_at_start: Optional[bool] = None
    mock_firmware_trigger: bool = False
    source_factory: Optional[Callable[[], FrameSource]] = None      # inject a prebuilt source (benchmarks, tests)
    engine: Optional[GPUInference] = None                            # reuse an already warmed-up engine (benchmarks)
    record: bool = False                                             # MP4 of every processed frame + frame index (implies trace)


@dataclass
class DisplayItem:
    frame: np.ndarray
    dets: Detections
    obs: TargetObservation
    out: Optional[ControlOutput]
    angles: ServoAngles
    seq: int
    infer_ms: float
    track_ms: float
    e2e_ms: float
    body: Optional[Body] = None


class FatalError(RuntimeError):
    def __init__(self, msg: str, code: int) -> None:
        super().__init__(msg)
        self.code = code


class Pipeline:
    def __init__(self, cfg: Config, opts: Optional[RunOptions] = None) -> None:
        self.cfg = cfg
        self.opts = opts or RunOptions()
        self.show = cfg.display_enabled if self.opts.display is None else self.opts.display
        self.web = None                                                  # RAVAN 1.0 browser HUD (webhud.py); replaces the OpenCV windows
        if cfg.web_ui:
            self.show = False
        self._t_boot = time.perf_counter()
        self.debug = cfg.debug_enabled
        self.stats = PipelineStats()
        self.engine: Optional[GPUInference] = None
        self._owns_engine = True
        self.camera: Optional[CameraCapture] = None
        self.servo: Optional[ServoController] = None
        self._trigger_toggled = False                                    # ENTER toggle: trigger servo at TRIGGER_TOGGLE_DEG
        self.ctrl: Optional[TargetController] = None
        self.tracker: Optional[TargetTracker] = None
        self.trigger: Optional[TriggerLogic] = None
        self.shot: Optional[ShotController] = None
        self._shot_started = False
        self._telemetry: Optional[Telemetry] = None
        self._telemetry_t = 0.0
        self.sequencer: Optional[TriggerSequencer] = None
        self.geo: Optional[CameraGeometry] = None
        self.display_slot: LatestSlot[DisplayItem] = LatestSlot()
        self._vision: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._shutdown_done = False
        self.exit_code = EXIT_OK
        self.exit_reason = ""
        self._lock = threading.Lock()
        # operator requests (set by the main thread, consumed by the vision thread)
        self._want_motion = bool(cfg.motion_enabled_at_start if self.opts.motion_at_start is None else self.opts.motion_at_start)
        self._motion = False
        self._home_req = False
        self._reset_req = False
        self._safe_reasons: Dict[str, str] = {}
        self._epoch_seen = 0
        self._last_published: Optional[Tuple[float, float, float]] = None
        self._last_result_t = time.perf_counter()
        self._stall_reported = False
        self._trace: Optional[Any] = None
        self._trace_file: Optional[Any] = None
        self._recorder: Optional[Any] = None
        self._frame_shape: Tuple[int, int] = (0, 0)
        self._gui_ok = False
        self._run_stamp = time.strftime('%Y%m%d_%H%M%S')            # shared by trace_<stamp>.csv and video_<stamp>.mp4
        self.last_display_ms = 0.0
        self.display_frames = 0
        self._ui_ready = threading.Event()        # the HUD is on screen (first SSE client): the power-up timeline starts
        self._live_req = False                    # the HUD finished the power-up transition
        self._live_deadline: Optional[float] = None
        self._camera_started = False
        self._staged = False
        self._shell: Optional[Any] = None         # desktop shell process opened by this backend (closed at shutdown)
        # manual control (M) and reload return (R)
        self._manual_req = False                  # operator request (main thread) ...
        self._manual = False                      # ... applied on the vision thread: no automatic tracking / shooting, arrows drive
        self.jog = ManualJog(cfg)
        self._manual_sp: Optional[Tuple[float, float]] = None      # manual set-point (X, Y1)
        self._manual_sol: Optional[Solution] = None
        self._manual_on_target = False
        self._last_track: Optional[Tuple[float, float, float]] = None   # (t, X, Y1): camera pose of the last freshly measured target
        self._pending_return: Optional[Tuple[float, float]] = None      # R: pose to go back to once the reload has locked
        self._return_pose: Optional[Tuple[float, float]] = None         # that return, in progress (vision thread)
        self._scan_seen: Optional[float] = None   # idle scan: last time the target was followed (move / coast)
        self._scan_i = -1                         # -1 = going to the base pose, else index into SCAN_ANGLES_DEG

    # ================================================================== setup
    def setup(self) -> None:
        """Sequential set-up (classic windows, tests, tools). The desktop app uses ``setup_staged`` (same steps, verified power-up)."""
        opts = self.opts
        # 1. GPU engine (CUDA is mandatory; this raises with a precise reason otherwise)
        self._prepare_detector_cfg()
        self._owns_engine = opts.engine is None
        self.engine = opts.engine or self._make_engine(self.cfg)
        # 2. camera / source
        src, realtime = self._open_source()
        # 3. warm the GPU path with the real frame geometry BEFORE any frame is processed (not counted in latency)
        self.engine.warmup(self._frame_shape)
        self._make_capture(src, realtime)
        # 4. control + tracking
        self._make_control()
        # 5. servo link
        self._setup_serial()
        # 6. trigger (optional)
        self._setup_trigger()
        self._setup_web()
        self._setup_recording()

    def setup_staged(self) -> None:
        """Desktop app: the HUD comes up first, then the verified ~10 s power-up (startup.py) brings every subsystem online
        in front of the operator. Raises StartupAborted if the operator quits during it."""
        from startup import StartupSequence
        self._staged = True
        self._setup_web()
        StartupSequence(self).run()

    # ------------------------------------------------------------------ set-up steps (shared by setup / setup_staged)
    def _prepare_detector_cfg(self) -> None:
        cfg = self.cfg
        if cfg.detector == "B":                                    # Model B's DETR scores need their own thresholds (idempotent)
            self.cfg = dataclasses.replace(cfg, confidence_threshold=cfg.model_b_confidence_threshold,
                                           retain_confidence_threshold=cfg.model_b_retain_confidence_threshold)

    def _open_source(self) -> Tuple[Any, bool]:
        cfg, opts = self.cfg, self.opts
        realtime = opts.source is None and cfg.source == "camera" and opts.source_factory is None
        try:
            src = opts.source_factory() if opts.source_factory else make_source(cfg, opts.source, realtime=not (opts.paced and not realtime))
            src.open()
        except CameraError as exc:
            raise FatalError(f"camera: {exc}", EXIT_CAMERA) from exc
        self._frame_shape = (src.height, src.width)
        log.info("source: %s", src.describe())
        return src, realtime

    def _make_capture(self, src: Any, realtime: bool) -> None:
        cfg, opts = self.cfg, self.opts
        self._src = src
        self.camera = CameraCapture(src, reconnect=cfg.camera_reconnect and realtime, stall_timeout_s=cfg.camera_stall_timeout_s,
                                    reopen=(lambda: make_source(cfg, opts.source, realtime=True)) if realtime else None,
                                    pace_fps=(opts.paced_fps if (not realtime and opts.paced) else 0.0))

    def _make_control(self) -> None:
        cfg = self.cfg
        assert self.engine is not None
        h, w = self._frame_shape
        self.geo = CameraGeometry(w, h, cfg.camera_hfov_deg)
        try:
            self.ctrl = TargetController(cfg, self.geo)
        except ValueError as exc:
            raise FatalError(f"servo configuration: {exc}", EXIT_SETUP) from exc
        self.tracker = TargetTracker(cfg, make_backend(cfg), (w, h), self.engine.foe_id, self.engine.friendly_ids)

    def _setup_recording(self) -> None:
        cfg, opts = self.cfg, self.opts
        if opts.record or (cfg.trace_enabled if opts.trace is None else opts.trace):
            self._open_trace()
        if opts.record:
            from recorder import open_recorder
            h, w = self._frame_shape
            fps = getattr(getattr(self, "_src", None), "fps", 0.0) or float(cfg.camera_fps)
            self._recorder = open_recorder(resolve_path("output"), self._run_stamp, fps, (w, h))

    def _tilt_range(self) -> Tuple[float, float]:
        from controller import VerticalMechanism
        m = VerticalMechanism(self.cfg)
        return m.tilt_min, m.tilt_max

    def _mech_y2(self, y1: float) -> float:
        from controller import VerticalMechanism
        return VerticalMechanism(self.cfg).angles_for_tilt(y1)[1]

    def _abandon_serial(self) -> None:
        """Start-up: the Arduino never answered. Continue as a vision-only run (motion and fire control off)."""
        if self.servo is not None:
            try:
                self.servo.stop()
            except Exception:
                log.exception("stopping the dead serial link failed")
        self.servo = None
        self._want_motion = False

    @staticmethod
    def _make_engine(cfg: Config) -> Any:
        if cfg.detector == "A":
            return GPUInference(cfg)
        path = cfg.resolved_model_b_path()
        if not os.path.isfile(path):
            raise InferenceError(f"Model B not found: {path}")
        try:
            from detr_inference import make_detr_engine
            eng = make_detr_engine(path, conf_floor=cfg.model_b_conf_floor, color_resolve=True)
        except ImportError as exc:
            raise InferenceError(f"Model B needs the `rfdetr` package: run with .venv_train\\Scripts\\python.exe ({exc})") from exc
        log.info("detector: Model B (RF-DETR) %s, conf floor %.2f, acquire %.2f, retain %.2f", path, cfg.model_b_conf_floor,
                 cfg.confidence_threshold, cfg.retain_confidence_threshold)
        return eng

    def _setup_web(self) -> None:
        cfg = self.cfg
        if not cfg.web_ui:
            return
        from webhud import WebHUD, open_app_window
        self.web = WebHUD(cfg.web_ui_host, cfg.web_ui_port, token=os.environ.get("RAVAN_HUD_TOKEN") or None)

        def first_client() -> None:
            self._ui_ready.set()                         # staged: the power-up timeline starts now
            if not self._staged and self.shot is not None and not self._shot_started:
                self.shot.begin(time.perf_counter())     # classic: the 4 s trigger load starts when the HUD appears
                self._shot_started = True

        def live() -> None:
            self._live_req = True                        # staged: the trigger load starts when the live view is on screen
        self.web.on_first_client = first_client
        self.web.on_live = live
        self.web.start()
        url = f"http://{cfg.web_ui_host}:{self.web.port}/"
        if os.environ.get("RAVAN_SHELL") == "1":         # launched BY the desktop shell: tell it where we are, open nothing
            print(f"RAVAN_HUD_URL={url}", flush=True)
        elif cfg.web_ui_open:
            self._shell = open_app_window(url, self.web.token)

    def _web_snapshot(self, frame_hw, dets: Detections, obs: TargetObservation, body, angles: ServoAngles, infer_ms: float,
                      e2e: float) -> Dict[str, Any]:
        import math as _m
        cfg, eng, sh, cam = self.cfg, self.engine, self.shot, self.camera
        s = self.servo.stats() if self.servo else None
        h, w = frame_hw
        f = self.geo.focal_px if self.geo else 1005.0
        names = eng.names if eng else {}
        cam_az = cfg.servo_x_direction * (angles.x - cfg.servo_x_center)
        snap: Dict[str, Any] = {
            "t": time.perf_counter() - self._t_boot, "w": w, "h": h,
            "dets": [{"b": [round(float(v), 1) for v in dets.xyxy[i]], "c": round(float(dets.conf[i]), 3), "k": int(dets.cls[i]),
                      "n": str(names.get(int(dets.cls[i]), int(dets.cls[i])))} for i in range(len(dets))],
            "state": obs.state.value, "foe_id": eng.foe_id if eng else 0,
            "target": None, "body": None,
            "servo": {"x": round(angles.x, 2), "y1": round(angles.y1, 2), "y2": round(angles.y2, 2),
                      "xmin": cfg.servo_x_min, "xmax": cfg.servo_x_max, "ymin": cfg.servo_y1_min, "ymax": cfg.servo_y1_max},
            "sys": {"model": "MODEL B  RF-DETR" if cfg.detector == "B" else "MODEL A  YOLO11N",
                    "camera": cam.source.describe() if cam else "-", "cam_fps": round(cam.fps.rate(), 1) if cam else 0.0,
                    "fps": round(self.stats.pipeline_fps.rate(), 1), "infer_ms": round(infer_ms, 2), "e2e_ms": round(e2e, 2),
                    "link": s.state.value if s else "OFF", "rtt": round(s.ping_rtt_ms, 2) if s and s.ping_rtt_ms == s.ping_rtt_ms else None,
                    "tx": round(s.send_rate_hz, 0) if s else 0, "motion": bool(self._motion), "safe": sorted(self._safe_reasons),
                    "tracker": cfg.tracker_type, "predictor": cfg.predictor.upper(), "conf_min": cfg.confidence_threshold},
            "radar": {"cam_az": round(cam_az, 2), "fov": round(_m.degrees(_m.atan2(w / 2.0, f)) * 2, 1), "az": None, "range": None},
        }
        if obs.box is not None and obs.state.value in ("TRACKING", "TARGET_LOST", "REACQUIRING"):
            snap["target"] = {"id": obs.track_id, "b": [round(float(v), 1) for v in obs.box], "c": round(float(obs.conf), 3),
                              "m": bool(obs.measured), "friendly": bool(obs.friendly_present)}
            cx = (obs.box[0] + obs.box[2]) / 2.0
            snap["radar"]["az"] = round(cam_az + _m.degrees(_m.atan2(cx - w / 2.0, f)), 2)
        if body is not None:
            snap["body"] = {"cx": round(body.center[0], 1), "cy": round(body.center[1], 1), "ang": round(body.angle_deg, 1),
                            "len": round(body.length_px, 1), "wid": round(body.width_px, 1)}
        sol = self._manual_sol
        snap["manual"] = {"on": bool(self._manual), "jog": self.jog.active,
                          "ret": self._pending_return is not None or self._return_pose is not None,
                          "tol": cfg.manual_on_target_deg, "sol": None}
        if self._manual and sol is not None and self.ctrl is not None:
            reach = self.ctrl.clamp_pose(*sol.pose)
            snap["manual"]["sol"] = {"turn": [round(sol.turn_x, 2), round(sol.turn_y, 2)], "pose": [round(v, 1) for v in sol.pose],
                                     "reach": abs(reach[0] - sol.pose[0]) < 0.05 and abs(reach[1] - sol.pose[1]) < 0.05,
                                     "on": self._manual_on_target, "range": round(sol.range_cm, 1),
                                     "impact": [round(v, 1) for v in sol.impact_px]}
        if sh is not None:
            live = sh.live
            R = live.get("range_cm")
            snap["radar"]["range"] = R
            lock = sh.phase.name in ("TRACK", "STABILISING", "AIMING")
            snap["shot"] = {"phase": sh.phase.name, "label": sh.phase.value, "auto": sh.auto, "shots": sh.shots,
                            "progress": round(sh.progress, 3), "range": R, "r_len": live.get("r_len"), "r_wid": live.get("r_wid"),
                            "method": live.get("method", ""), "pose_txt": live.get("pose", ""), "drop": sh.aim.drop_cm(R) if R else None,
                            "elev": live.get("elevation"), "goto": list(sh.goto_pose) if sh.goto_pose else None,
                            "trigger": cfg.trigger_lock_deg if lock else cfg.trigger_rest_deg, "locked": lock,
                            "confirm": sh.confirm_pending(time.perf_counter()),
                            "hold_s": cfg.trigger_startup_hold_s, "stable_s": cfg.trigger_stable_s,
                            "impact": list(sh.aim.impact_offset_px(sh.length_px, live.get("elevation") or 0.0, sh.width_px)[:2])
                            if sh.length_px else None}
        return snap

    def _drain_web_keys(self) -> None:
        if self.web is None:
            return
        while True:
            try:
                code = self.web.keys.get_nowait()
            except Exception:
                return
            if decode_arrow(code) is None:                      # arrows repeat every 60 ms while held: not logged
                log.info("HUD key %r", chr(code) if 32 <= code < 127 else code)
            self._on_key(code, None)

    def _setup_serial(self) -> None:
        if self._start_serial_link():
            self._sync_from_telemetry(wait=1.0)

    def _start_serial_link(self, on_created: Optional[Callable[[Any], None]] = None) -> bool:
        """Open the port, wait for the firmware handshake, check the trigger build. No controller needed (runs at launch)."""
        cfg, opts = self.cfg, self.opts
        if opts.serial == "none":
            log.warning("serial disabled: servos will not be driven (vision-only run)")
            self._want_motion = False
            return False
        factory: Optional[Callable[[str, int], Any]] = None
        serial_cfg = cfg
        if opts.serial == "mock":
            from mock_arduino import FirmwareConfig, MockSerialPort
            fw = FirmwareConfig(trigger_enabled=opts.mock_firmware_trigger or cfg.trigger_enabled)   # mirrors the real firmware
            factory = lambda name, baud: MockSerialPort(fw, boot_delay_s=0.05)
            serial_cfg = dataclasses.replace(cfg, serial_port="MOCK")                    # skips COM-port discovery
            log.info("MOCK Arduino in use - no hardware will be touched")
        self.servo = ServoController(serial_cfg, port_factory=factory)
        if on_created is not None:
            on_created(self.servo)
        self.servo.start()
        try:
            if not self.servo.wait_ready(cfg.serial_handshake_timeout_s + 4.0):
                raise SerialSetupError("timed out waiting for the Arduino handshake")
        except SerialSetupError as exc:
            self.servo.stop()
            raise FatalError(f"serial: {exc}", EXIT_SERIAL) from exc
        self._epoch_seen = self.servo.link_epoch
        if cfg.trigger_enabled and self.servo.firmware is not None and not self.servo.firmware.trigger_enabled:
            self.servo.stop()
            raise FatalError("TRIGGER_ENABLED=true but the firmware was built without ENABLE_TRIGGER_SERVO", EXIT_SETUP)
        return True

    def _setup_trigger(self) -> None:
        cfg = self.cfg
        if cfg.trigger_enabled and self.servo is not None:
            self.sequencer = TriggerSequencer(self.servo.send_trigger, cfg.trigger_rest_deg)
            self.sequencer.start()
        self.trigger = TriggerLogic(cfg, self.sequencer, interlock_ok=self._trigger_interlock)
        if cfg.trigger_enabled and cfg.trigger_mode == "auto_aim" and self.sequencer is not None and self.geo is not None:
            self.shot = ShotController(cfg, self.sequencer, AimModel(cfg, self.geo.focal_px), interlock_ok=self._trigger_interlock)
            self.shot.on_reload = self._home_after
            self.shot.on_loaded = self._on_loaded
            dx, dy, R, drop = self.shot.aim.impact_offset_px()
            log.warning("AUTO FIRE armed after %.0f s: target still %.1f s -> aim (impact offset %+.0f, %+.0f px at %.0f cm, gravity drop %.1f cm)"
                        " -> trigger %s deg -> %.0f deg", cfg.trigger_startup_hold_s, cfg.trigger_stable_s, dx, dy, R, drop,
                        cfg.trigger_sequence_deg, cfg.trigger_rest_deg)

    def _trigger_interlock(self) -> bool:
        return bool(self._motion and self.servo is not None and self.servo.healthy and not self._safe_reasons)

    def _open_trace(self) -> None:
        out = resolve_path("output")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"trace_{self._run_stamp}.csv")
        self._trace_file = open(path, "w", newline="", encoding="utf-8")        # noqa: SIM115 - kept open for the whole run, closed in shutdown
        self._trace = csv.writer(self._trace_file)
        self._trace.writerow(["t_capture", "seq", "state", "action", "n_foe", "conf", "cx", "cy", "err_px_x", "err_px_y",
                              "err_deg_x", "err_deg_y", "ang_x", "ang_y1", "ang_y2", "vel_x", "vel_y", "infer_ms", "track_ms", "e2e_ms",
                              "motion", "t_done", "hold_y"])
        log.info("tracing to %s", path)

    # ================================================================== operator requests (main thread)
    def toggle_motion(self) -> None:
        if self.servo is None:
            log.warning("no serial link: motion cannot be enabled")
            return
        with self._lock:
            self._want_motion = not self._want_motion
            self._home_req = False
        log.warning("MOTION %s (operator)", "ENABLE requested" if self._want_motion else "DISABLED")

    def request_home(self) -> None:
        with self._lock:
            self._home_req = True
            self._return_pose = None
        log.info("operator: return to centre pose")

    def toggle_manual(self) -> None:
        """M: manual control on / off (applied on the vision thread)."""
        with self._lock:
            self._manual_req = not self._manual_req
        log.warning("MANUAL CONTROL %s requested (operator M)", "ON" if self._manual_req else "OFF")

    def jog_key(self, axis: int, sign: int, fine: bool, released: bool) -> None:
        """Arrow key (press / repeat / release). Only manual control listens."""
        if released:
            self.jog.release(axis)
        elif self._manual:
            self.jog.press(axis, sign, fine, time.perf_counter())

    def request_reload(self) -> None:
        """R: trigger to 90 (load) + pan / tilt to 90, TRIGGER_STARTUP_HOLD_S countdown with detection off, lock at 40, then - if a
        target was measured within RELOAD_RETURN_WINDOW_S before R - drive back to the pose it was tracked from."""
        now = time.perf_counter()
        if self.shot is None:
            log.warning("R: no fire control (trigger disabled / no link): returning to the centre pose only")
            self.request_home()
            return
        lt = self._last_track
        pose = (lt[1], lt[2]) if (lt is not None and now - lt[0] <= self.cfg.reload_return_window_s) else None
        was_loading = self.shot.loading
        res = self.shot.request_reload(now)
        if res != "reload":
            return
        if pose is None and was_loading:
            pose = self._pending_return                       # R again during the countdown: keep the earlier return pose
        self._pending_return = pose
        self._return_pose = None
        log.warning("RELOAD (R): pan / tilt -> 90, trigger %.0f deg for %.0f s, then %s", self.cfg.trigger_rest_deg,
                    self.cfg.trigger_startup_hold_s,
                    f"back to the last target pose X {pose[0]:.1f} Y1 {pose[1]:.1f}" if pose else "stay (no target tracked just before R)")

    def _on_loaded(self, now: float) -> None:
        """Vision thread (ShotController): the reload has locked. Go back to where the target was, if R remembered a pose."""
        pose, self._pending_return = self._pending_return, None
        if pose is not None:
            self._return_pose = pose
            log.warning("reloaded: returning to the last target pose X %.1f Y1 %.1f", pose[0], pose[1])

    def request_reset(self) -> None:
        self._reset_req = True

    def request_stop(self, reason: str, code: int = EXIT_OK) -> None:
        if not self._stop.is_set():
            self.exit_reason, self.exit_code = reason, code
            log.info("stop requested: %s", reason)
            self._stop.set()

    # ================================================================== safety state
    def _set_safe(self, key: str, reason: Optional[str], now: float) -> None:
        """reason=None clears that cause. SAFE_IDLE is active while ANY cause is set."""
        had = bool(self._safe_reasons)
        if reason is None:
            if key not in self._safe_reasons:
                return
            self._safe_reasons.pop(key)
        else:
            if self._safe_reasons.get(key) == reason:
                return
            self._safe_reasons[key] = reason
        assert self.tracker is not None and self.ctrl is not None
        if self._safe_reasons and not had:
            log.error("SAFE_IDLE: %s", "; ".join(self._safe_reasons.values()))
            self.tracker.set_safe_idle(True, "; ".join(self._safe_reasons.values()), now)
            if self.trigger:
                self.trigger.disarm("safe idle")
            if self.servo is not None:
                self.servo.request_hold()
        elif not self._safe_reasons and had:
            log.warning("leaving SAFE_IDLE")
            self.tracker.set_safe_idle(False, "causes cleared", now)

    def _sync_from_telemetry(self, wait: float = 0.0) -> None:
        assert self.ctrl is not None and self.servo is not None
        end = time.monotonic() + wait
        while self.servo.stats().last_status is None and time.monotonic() < end:
            time.sleep(0.02)
        st = self.servo.stats().last_status
        if st is not None:
            self.ctrl.sync_to(st.x / 10.0, st.y1 / 10.0)
            log.info("controller synchronised to servo position X=%.1f Y1=%.1f", st.x / 10.0, st.y1 / 10.0)
        else:
            log.warning("no servo telemetry yet; assuming the neutral pose")
            c = self.cfg
            self.ctrl.sync_to(c.servo_x_center, c.servo_y1_center)

    def _service(self, now: float) -> None:
        """Operator requests + link health. Runs on the vision thread so that the controller has a single owner."""
        assert self.ctrl is not None and self.tracker is not None
        servo = self.servo
        if self._reset_req:
            self._reset_req = False
            self.tracker.reset(now)
        with self._lock:
            want_manual = self._manual_req
        if want_manual != self._manual:
            self._manual = want_manual
            self.jog.clear()
            self._manual_sp, self._manual_sol, self._manual_on_target = None, None, False
            self.ctrl.reset_target()
            self.tracker.reset(now)                                   # fresh acquisition either way
            if self.shot is not None:
                self.shot.set_manual(want_manual, now)
            log.warning("MANUAL CONTROL %s", "ON: arrows turn the gimbal, F fires" if want_manual else "OFF: automatic tracking")
        if servo is not None:
            if servo.fatal_error and servo.state in (LinkState.FAULT,):
                self._set_safe("serial", f"serial link fault: {servo.fatal_error}", now)
            elif servo.link_epoch != self._epoch_seen and servo.state is LinkState.READY:
                self._epoch_seen = servo.link_epoch
                self._sync_from_telemetry(wait=0.5)                   # the Arduino may have rebooted to neutral
                self.tracker.reset(now)
                log.warning("serial link (re)established: controller re-synchronised")
            if servo.state is LinkState.READY and servo.healthy:
                self._set_safe("serial", None, now)
            elif servo.state in (LinkState.RECONNECTING, LinkState.CONNECTING, LinkState.HANDSHAKE, LinkState.FAULT) or not servo.healthy:
                self._set_safe("serial", f"serial link {servo.state.value.lower()} / telemetry stale", now)
        with self._lock:
            want = self._want_motion and servo is not None
        if want != self._motion:
            self._motion = want
            if servo is not None:
                if want:
                    self._sync_from_telemetry()
                    self.tracker.reset(now)
                    self._last_published = None
                servo.set_motion_enabled(want and not self._safe_reasons)
        if servo is not None and self._motion:
            servo.set_motion_enabled(not self._safe_reasons)          # motion stays gated while any SAFE_IDLE cause is active
        if self._home_req and self._motion and not self._safe_reasons:
            angles, arrived = self.ctrl.move_toward_center(now)
            self._publish(angles, now)
            if arrived:
                self._home_req = False
                log.info("centre pose reached")

    # ================================================================== vision thread
    def _publish(self, angles: ServoAngles, now: float) -> None:
        if self.servo is None:
            return
        key = (round(angles.x, 2), round(angles.y1, 2), round(angles.y2, 2))
        if key == self._last_published:
            return                                                  # nothing changed: the keep-alive ping covers the link
        self._last_published = key
        self.servo.publish(angles, now)

    def _vision_loop(self) -> None:
        assert self.engine and self.camera and self.tracker and self.ctrl
        winutil.pin_thread("vision")
        cfg, st = self.cfg, self.stats
        seq = 0
        errors = 0
        needs_frame = bool(getattr(self.tracker.backend, "needs_frame", False))
        while not self._stop.is_set():
            item = self.camera.slot.get(seq, timeout=0.05)
            now = time.perf_counter()
            try:
                self._service(now)
            except ControlError as exc:
                self._fatal(f"control fault: {exc}", EXIT_CONTROL)
                break
            if item is None:
                self._check_camera(now)
                continue
            self._set_safe("camera", None, now)
            self._stall_reported = False
            new_seq, pkt = item
            if seq and new_seq > seq + 1:
                st.skipped_frames += new_seq - seq - 1
            seq = new_seq
            t0 = time.perf_counter()
            try:
                dets, tm = self.engine.infer(pkt.frame)
                errors = 0
            except InferenceError as exc:
                errors += 1
                st.inference_errors += 1
                log.error("inference error %d/%d: %s", errors, cfg.max_inference_errors, exc)
                self._set_safe("inference", f"inference failing ({exc})", now)
                if errors >= cfg.max_inference_errors:
                    self._fatal("repeated inference failures (GPU/model problem)", EXIT_INFERENCE)
                    break
                continue
            self._set_safe("inference", None, now)
            t1 = time.perf_counter()
            if self.shot is not None and self.shot.loading:
                dets = Detections.empty()                       # trigger at 90 for loading: no detection at all
            self.tracker.wide_reacquire = bool(self.ctrl is not None and self.ctrl.pursuing)
            obs = self.tracker.update(dets, pkt.t_capture, pkt.frame if needs_frame else None)
            # the target's BODY (colour centroid + orientation): aim point for shots / crosshair; tilted rockets are aimed at their body
            body = body_of(pkt.frame, obs.box) if (obs.state is TargetState.TRACKING and obs.measured and obs.box is not None) else None
            cap_pose = self.ctrl.servo_pose_at_capture(pkt.t_capture)          # where the camera really pointed for this frame
            if obs.state is TargetState.TRACKING and obs.measured:
                self._last_track = (now, cap_pose[0], cap_pose[1])
            shot = self.shot
            if shot is not None and self.ctrl is not None:
                self.ctrl.set_aim_offset_px(0.0, 0.0)               # the shot is aimed open-loop (goto_pose), not by an image offset
                self.ctrl.set_fine_x(False)
            meas_center = body.center if (shot is not None and shot.aiming and body is not None and cfg.aim_use_body_centroid) else None
            t2 = time.perf_counter()
            try:
                if self._return_pose is not None and (not self._motion or self._safe_reasons):
                    log.warning("return to the last target pose dropped (motion off / safe idle)")
                    self._return_pose = None
                if self._return_pose is not None and not self._home_req:
                    self.jog.clear()
                    angles, arrived = self.ctrl.goto(self._return_pose[0], self._return_pose[1], t2)   # R: back to the last target
                    self._publish(angles, t2)
                    out = None
                    if arrived:
                        log.info("back at the last target pose X %.1f Y1 %.1f", angles.x, angles.y1)
                        self._return_pose = None
                        self._manual_sp = (angles.x, angles.y1)
                        self.tracker.reset(t2)
                elif shot is not None and shot.goto_pose is not None and self._motion and not self._safe_reasons:
                    angles, _ = self.ctrl.goto(shot.goto_pose[0], shot.goto_pose[1], t2)   # committed shot: straight to the angle
                    self._publish(angles, t2)
                    out = None
                else:
                    out, angles = self._control(obs, pkt.t_capture, t2, meas_center)
            except ControlError as exc:
                self._fatal(f"control fault: {exc}", EXIT_CONTROL)
                break
            t3 = time.perf_counter()
            if shot is not None:
                h_, w_ = pkt.frame.shape[:2]
                shot.frame_h = float(h_)
                if body is not None:
                    shot.length_px, shot.width_px = body.length_px, body.width_px
                    R, r_len, r_wid, meth = shot.aim.range_parts(body.length_px, body.width_px)
                    shot.live.update(range_cm=R, r_len=r_len, r_wid=r_wid, method=meth, orientation=body.angle_deg,
                                     pose="standing" if 60 <= body.angle_deg <= 120 else ("lying" if body.angle_deg < 30 or body.angle_deg > 150 else "tilted"))
                else:
                    shot.live.update(range_cm=None, r_len=None, r_wid=None, method="", orientation=None)
                shot.update(obs, body.center if body is not None else obs.center, (angles.x, angles.y1), (w_ / 2.0, h_ / 2.0), t3)
                self._update_manual_solution(shot, obs, body, cap_pose, (w_ / 2.0, h_ / 2.0))
            elif self.trigger is not None:
                self.trigger.update(obs, out.err_px if out is not None else (1e9, 1e9), t3)
            t4 = time.perf_counter()
            e2e = (t4 - pkt.t_capture) * 1000.0
            for k, v in (("copy", tm.copy_ms), ("gpu_pre", tm.gpu_pre_ms), ("preprocess", tm.preprocess_ms), ("inference", tm.gpu_infer_ms),
                         ("postprocess", tm.postprocess_ms + tm.sync_ms), ("infer_total", (t1 - t0) * 1000.0),
                         ("tracking", (t2 - t1) * 1000.0), ("control", (t3 - t2) * 1000.0), ("publish", (t4 - t3) * 1000.0),
                         ("e2e", e2e), ("loop", (t4 - now) * 1000.0)):
                st.add(k, v)
            st.frame_done(t4, pkt.t_capture)
            self._last_result_t = t4
            if self._recorder is not None:
                self._recorder.put(new_seq, pkt.t_capture, pkt.frame)
            if self._trace is not None:
                self._write_trace(pkt.t_capture, new_seq, obs, out, angles, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, e2e)
            if self.web is not None:
                try:
                    self.web.publish(pkt.frame, self._web_snapshot(pkt.frame.shape[:2], dets, obs, body, angles, (t1 - t0) * 1000.0, e2e))
                except Exception:
                    log.exception("web HUD publish failed")
            if self.show:
                self.display_slot.put(DisplayItem(pkt.frame, dets, obs, out, angles, new_seq, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, e2e, body))
        self.display_slot.close()

    def _update_manual_solution(self, shot: ShotController, obs: TargetObservation, body: Optional[Body],
                                cap_pose: Tuple[float, float], center: Tuple[float, float]) -> None:
        """Manual control: firing solution for the freshly measured target, from the pose the camera had when the frame was taken.
        ON TARGET = both turns within MANUAL_ON_TARGET_DEG while the gimbal is not moving."""
        sol = None
        if self._manual and body is not None and not shot.loading:
            aim = body.center if self.cfg.aim_use_body_centroid else (obs.center or body.center)
            sol = shot.solution(aim, cap_pose, center)
        self._manual_sol = sol
        tol = self.cfg.manual_on_target_deg
        self._manual_on_target = bool(sol is not None and abs(sol.turn_x) <= tol and abs(sol.turn_y) <= tol
                                      and self.ctrl is not None and self.ctrl.settled and not self.jog.active)

    def _manual_step(self, now: float) -> ServoAngles:
        """Manual control: the arrow keys move a set-point; the gimbal follows it (acceleration-limited). Nothing moves while a round is
        being loaded by hand (LOADING)."""
        assert self.ctrl is not None
        c, ctrl = self.cfg, self.ctrl
        if self._manual_sp is None:
            a = ctrl.angles
            self._manual_sp = (a.x, a.y1)
        if self.shot is not None and self.shot.loading:
            self.jog.clear()
        else:
            right, down = self.jog.step(now)
            if right or down:
                self._manual_sp = ctrl.clamp_pose(self._manual_sp[0] + c.servo_x_direction * right,
                                                  self._manual_sp[1] + c.servo_y_direction * down)
        angles, _ = ctrl.goto(self._manual_sp[0], self._manual_sp[1], now)
        self._publish(angles, now)
        return angles

    def _control(self, obs: TargetObservation, t_cap: float, now: float,
                 meas_center: Optional[Tuple[float, float]] = None) -> Tuple[Optional[ControlOutput], ServoAngles]:
        assert self.ctrl is not None
        ctrl = self.ctrl
        if not self._motion or self._safe_reasons or self._home_req:
            if self._manual:                                      # re-adopt wherever the gimbal ends up (homing, motion off)
                self._manual_sp = None
                self.jog.clear()
            return None, ctrl.angles                              # frozen: nothing is integrated, nothing is published
        if self._manual:
            return None, self._manual_step(now)
        out: Optional[ControlOutput] = None
        # the idle timer only runs once the trigger is locked (no scanning while loading / fired-empty)
        if obs.action in ("move", "coast") or self._scan_seen is None or (self.shot is not None and not self.shot.locked):
            self._scan_seen, self._scan_i = now, -1
        if obs.action == "move" and obs.center is not None:
            c = meas_center if meas_center is not None else obs.center
            out = ctrl.update(c[0], c[1], t_cap, now)
        elif obs.action == "coast":
            out = ctrl.coast(now)
        elif self.cfg.scan_idle_s > 0 and now - self._scan_seen >= self.cfg.scan_idle_s:
            self._scan_step(now)                                  # nothing for SCAN_IDLE_S: base pose, then sweep the pan
        elif obs.state in (TargetState.TARGET_LOST, TargetState.REACQUIRING):
            out = ctrl.lost(now)                                  # follow the predicted exit path if it flew out of the frame, else hold
        elif self.cfg.return_to_center_when_lost and obs.state is TargetState.SEARCHING:
            ctrl.move_toward_center(now)
        else:
            ctrl.hold(now)
        angles = ctrl.angles
        if out is not None or not ctrl.settled or self._last_published is None:
            self._publish(angles, now)
        return out, angles

    def _scan_step(self, now: float) -> None:
        """Idle scan, zig-zag: base pose (X centre, Y1 centre), then for each tilt row in SCAN_ANGLES_DEG (round and round) set the
        tilt and sweep the pan end to end, alternating min -> max and max -> min (ends clamped to the X limits).
        Tilt-only (X disabled) steps the tilt rows with the pan at centre."""
        c = self.cfg
        assert self.ctrl is not None
        i = self._scan_i
        if i < 0:
            x, y1 = c.servo_x_center, c.servo_y1_center
        else:
            row = i // 2                                          # even step: tilt to the row (pan at its start end); odd: sweep the pan
            ends = (c.servo_x_min, c.servo_x_max) if row % 2 == 0 else (c.servo_x_max, c.servo_x_min)
            x = ends[i % 2] if c.servo_x_enabled else c.servo_x_center
            y1 = c.scan_angles_deg[row % len(c.scan_angles_deg)]
        _, arrived = self.ctrl.goto(x, y1, now, c.scan_speed_deg_s)
        if arrived:
            self._scan_i += 1

    def _check_camera(self, now: float) -> None:
        cam = self.camera
        assert cam is not None
        if not cam.is_alive():
            self._fatal(f"camera thread ended: {cam.error or 'source exhausted / lost'}", EXIT_CAMERA)
            return
        if cam.stalled() and not self._stall_reported:
            self._stall_reported = True
            log.error("camera stalled: no frame for %.1fs", cam.frame_age())
            self._set_safe("camera", f"camera stalled ({cam.frame_age():.1f}s without a frame)", now)

    def _fatal(self, msg: str, code: int) -> None:
        log.critical("FATAL: %s", msg)
        self._set_safe("fatal", msg, time.perf_counter())
        self.request_stop(msg, code)

    def _write_trace(self, t_cap: float, seq: int, obs: TargetObservation, out: Optional[ControlOutput], a: ServoAngles,
                     infer_ms: float, track_ms: float, e2e: float) -> None:
        c = obs.center or (float("nan"), float("nan"))
        ep = out.err_px if out else (float("nan"), float("nan"))
        ed = out.err_deg if out else (float("nan"), float("nan"))
        vel = out.velocity_deg_s if out else (float("nan"), float("nan"))
        assert self._trace is not None and self._trace_file is not None
        self._trace.writerow([f"{t_cap:.4f}", seq, obs.state.value, obs.action, obs.n_foe, f"{obs.conf:.3f}", f"{c[0]:.1f}", f"{c[1]:.1f}",
                              f"{ep[0]:.1f}", f"{ep[1]:.1f}", f"{ed[0]:.3f}", f"{ed[1]:.3f}", f"{a.x:.2f}", f"{a.y1:.2f}", f"{a.y2:.2f}",
                              f"{vel[0]:.2f}", f"{vel[1]:.2f}", f"{infer_ms:.2f}", f"{track_ms:.3f}", f"{e2e:.2f}",
                              int(self._motion), f"{t_cap + e2e / 1000.0:.4f}", int(out.holding[1]) if out else ""])
        if seq % 60 == 0:
            self._trace_file.flush()

    # ================================================================== run / main thread
    def start_threads(self) -> None:
        assert self.camera is not None
        self._last_result_t = time.perf_counter()                    # the stall watchdog starts now, not when setup began
        if not self._camera_started:                                # the staged power-up starts the camera early
            self.camera.start()
            self._camera_started = True
        self._live_deadline = time.perf_counter() + 8.0             # fallback if the HUD never reports the live view
        self._vision = threading.Thread(target=self._vision_loop, name="vision", daemon=True)
        self._vision.start()

    def run(self) -> int:
        """Blocking main loop. Returns the process exit code. Always runs the ordered shutdown."""
        try:
            self.start_threads()
            self._main_loop()
        except KeyboardInterrupt:
            self.request_stop("keyboard interrupt (Ctrl+C)")
        except Exception as exc:
            log.exception("unexpected error in main loop")
            self.request_stop(f"unexpected error: {exc}", EXIT_SETUP)
        finally:
            self.shutdown()
        return self.exit_code

    def _main_loop(self) -> None:
        import cv2
        from display import draw_overlay
        cfg = self.cfg
        last_draw = 0.0
        last_seq = 0
        last_frame: Optional[np.ndarray] = None
        min_dt = 1.0 / cfg.display_max_fps
        last_report = time.perf_counter()
        if self.show:
            try:
                cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
                self._gui_ok = True
            except cv2.error as exc:
                log.error("cannot create a display window (%s): continuing headless", exc)
                self.show = False
        while not self._stop.is_set():
            self._watchdogs()
            if self.show and self._gui_ok:
                item = self.display_slot.get(last_seq, timeout=0.02)
                now = time.perf_counter()
                if item is not None and now - last_draw >= min_dt:
                    last_seq, di = item
                    t0 = time.perf_counter()
                    frame = di.frame.copy()                       # never draw on the camera frame: the recorder encodes it later
                    lines = None                                  # all numbers live in the telemetry window
                    assert self.engine is not None
                    if cfg.display_style == "hud":
                        from hud import draw_hud
                        sh = self.shot
                        draw_hud(frame, di.dets, di.obs, self.engine.names, self.engine.foe_id, {
                            "mode": "MANUAL" if self._manual else (("AUTO" if sh.auto else "AUTO FIRE OFF") if sh is not None else ""),
                            "phase": sh.phase.value if sh is not None else "",
                            "fps": f"{self.stats.pipeline_fps.rate():.0f} FPS",
                            "hint": "M  manual (arrows)     F  fire     R  reload     A  auto fire     ENTER  trigger     Q  quit"})
                    else:
                        draw_overlay(frame, di.dets, di.obs, self.engine.names, self.engine.foe_id, self._header(), lines, self._motion_text())
                    if cfg.display_crosshair:
                        draw_crosshair(frame, self.shot, di.body, show_phase=cfg.display_style != "hud")
                    if cfg.display_scale != 1.0:
                        frame = cv2.resize(frame, None, fx=cfg.display_scale, fy=cfg.display_scale)
                    cv2.imshow(cfg.window_name, frame)
                    if cfg.telemetry_window and now - self._telemetry_t >= 1.0 / cfg.telemetry_fps:
                        self._telemetry_t = now
                        try:
                            if self._telemetry is None:
                                self._telemetry = Telemetry()
                            cv2.imshow("RAVAN Telemetry", self._telemetry.render(self._telemetry_snapshot(di)))
                        except Exception:
                            log.exception("telemetry window failed - disabled")
                            cfg = self.cfg = dataclasses.replace(self.cfg, telemetry_window=False)
                    if self.shot is not None and not self._shot_started:      # the 4 s trigger hold starts when the window appears
                        self.shot.begin(time.perf_counter())
                        self._shot_started = True
                    last_frame = di.frame
                    last_draw = now
                    self.last_display_ms = (time.perf_counter() - t0) * 1000.0
                    self.stats.add("display", self.last_display_ms)
                    self.display_frames += 1
                raw = cv2.waitKeyEx(1)
                key = CV_ARROWS.get(raw, raw & 0xFF if raw != -1 else 255)
                if key != 255:
                    self._on_key(key, last_frame)
                try:
                    if cv2.getWindowProperty(cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        self.request_stop("display window closed")
                except cv2.error:
                    self.request_stop("display window closed")
            else:
                self._stop.wait(0.05)
            self._drain_web_keys()
            if (self._staged and self.shot is not None and not self._shot_started
                    and (self._live_req or (self._live_deadline is not None and time.perf_counter() > self._live_deadline))):
                self.shot.begin(time.perf_counter())                # the 4 s trigger load starts with the live view
                self._shot_started = True
            if time.perf_counter() - last_report > 5.0:
                last_report = time.perf_counter()
                log.info(self._status_line())

    def _watchdogs(self) -> None:
        now = time.perf_counter()
        cam = self.camera
        if self._vision is not None and not self._vision.is_alive() and not self._stop.is_set():
            self.request_stop("vision thread terminated unexpectedly", EXIT_INFERENCE)
            return
        if cam is not None and cam.frame_age() < self.cfg.camera_stall_timeout_s \
                and now - self._last_result_t > self.cfg.frame_stall_timeout_s:
            if not getattr(self, "_vision_stall_logged", False):
                self._vision_stall_logged = True
                log.error("vision loop has not produced a result for %.1fs (GPU hang?) - telling the firmware to hold", now - self._last_result_t)
                if self.servo is not None:
                    self.servo.request_hold()
            if now - self._last_result_t > 5.0 * self.cfg.frame_stall_timeout_s + 3.0:
                self.request_stop("vision loop stalled", EXIT_INFERENCE)
        else:
            self._vision_stall_logged = False

    def _on_key(self, key: int, frame: Optional[np.ndarray]) -> None:
        arrow = decode_arrow(key)
        if arrow is not None:
            self.jog_key(*arrow)
            return
        k = chr(key).lower() if 32 <= key < 127 else ""
        if key == 27 or k == "q":
            self.request_stop("operator quit")
        elif k == "e":
            self.toggle_motion()
        elif k == "h":
            self.request_home()
        elif k == "d":
            self.debug = not self.debug
        elif k == "m":
            self.toggle_manual()
        elif k == "r":
            self.request_reload()
        elif k == "a" and self.shot is not None:
            self.shot.toggle_auto(time.perf_counter())
        elif k == "a" and self.trigger is not None:
            self.trigger.arm()
        elif k == "x" and self.trigger is not None:
            self.trigger.disarm("operator")
        elif k == "f" and self.shot is not None:
            self.shot.fire(time.perf_counter())
        elif k == "f" and self.trigger is not None:
            self.trigger.request_manual_fire()
        elif key in (10, 13) and self.cfg.trigger_toggle_enabled:
            self.toggle_trigger_servo()
        elif k == "p" and frame is not None:
            import cv2
            out = resolve_path("output")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(path, frame)
            log.info("saved %s", path)

    def toggle_trigger_servo(self) -> None:
        """ENTER: move the trigger servo straight to TRIGGER_TOGGLE_DEG, ENTER again straight back to TRIGGER_REST_DEG. Independent of
        tracking, arming and motion enable (operator command); needs firmware built with the trigger channel."""
        if self.servo is None:
            log.warning("trigger toggle: no serial link")
            return
        target = self.cfg.trigger_rest_deg if self._trigger_toggled else self.cfg.trigger_toggle_deg
        if self.servo.send_trigger(target):
            self._trigger_toggled = not self._trigger_toggled
            log.warning("TRIGGER SERVO -> %.0f deg (operator ENTER)", target)
        else:
            log.error("trigger toggle refused (firmware without trigger channel, or link not ready)")

    def _telemetry_snapshot(self, di: "DisplayItem") -> dict:
        st, cam, sh, s = self.stats, self.camera, self.shot, (self.servo.stats() if self.servo else None)
        o, a = di.obs, di.angles
        live = sh.live if sh is not None else {}
        rl, rw = live.get("r_len"), live.get("r_wid")
        snap = {"auto": (sh.auto and not self._manual) if sh else False, "phase": sh.phase.value if sh else "TRIGGER OFF", "shots": sh.shots if sh else 0,
                "progress": sh.progress if sh else 0.0, "range_cm": live.get("range_cm"), "range_method": live.get("method", ""),
                "range_parts": f"{rl:.0f} | {rw:.0f} cm" if (rl is not None and rw is not None) else "-",
                "orientation": live.get("orientation"), "pose": live.get("pose", "-"),
                "state": o.state.value, "conf": o.conf if o.measured else None, "x": a.x, "y1": a.y1,
                "link": s.state.value if s else "OFF"}
        if sh is not None:
            trig = sh.cfg.trigger_lock_deg if sh.phase.name in ("TRACK", "STABILISING", "AIMING") else sh.cfg.trigger_rest_deg
            snap["trigger"] = f"{trig:.0f}\u00b0  {'LOCKED' if trig == sh.cfg.trigger_lock_deg else 'OPEN (90)'}"
            R = live.get("range_cm")
            snap["drop"] = f"{sh.aim.drop_cm(R):.1f} cm" if R else "-"
            snap["aim_offset"] = (f"pan {sh.goto_pose[0]:.1f}\u00b0  tilt {sh.goto_pose[1]:.1f}\u00b0" if sh.goto_pose is not None
                                  else (f"{sh.offset_px[0]:+.0f}, {sh.offset_px[1]:+.0f} px" if sh.aiming else "-"))
            el = live.get("elevation")
            snap["elevation"] = f"{el:+.1f}\u00b0" if el is not None else "-"
        snap["sys1"] = f"FPS  camera {cam.fps.rate() if cam else 0:4.1f}   pipeline {st.pipeline_fps.rate():4.1f}"
        snap["sys2"] = f"latency  infer {di.infer_ms:4.1f} ms   e2e {di.e2e_ms:4.1f} ms"
        snap["sys3"] = f"serial  {s.send_rate_hz if s else 0:3.0f}/s   rtt {s.ping_rtt_ms if s else float('nan'):4.1f} ms"
        return snap

    def _home_after(self, delay: float) -> None:
        """Reload: pan / tilt back to 90 (after `delay` s, so a manual shot leaves the barrel before anything moves)."""
        if delay <= 0:
            self.request_home()
        else:
            threading.Timer(delay, self.request_home).start()

    def _trigger_to_rest(self) -> None:
        if self._trigger_toggled and self.servo is not None:
            self.servo.send_trigger(self.cfg.trigger_rest_deg)
            self._trigger_toggled = False
            time.sleep(0.15)

    # ------------------------------------------------------------------ text for the overlay / log
    def _motion_text(self) -> str:
        if self.servo is None:
            return "MOTION: OFF (no serial)"
        if self._safe_reasons:
            return "MOTION: BLOCKED (safe idle)"
        t = "MOTION: ON" if self._motion else "MOTION: OFF  [e] to enable"
        if self.trigger is not None and self.cfg.trigger_enabled:
            t += f"   TRIGGER: {self.trigger.status.value}"
        if self.cfg.trigger_toggle_enabled:
            t += f"   TRIGGER SERVO: {self.cfg.trigger_toggle_deg if self._trigger_toggled else self.cfg.trigger_rest_deg:.0f} deg [ENTER]"
        return t

    def _header(self) -> str:
        cam = self.camera
        return f"pipeline {self.stats.pipeline_fps.rate():5.1f} FPS | camera {cam.fps.rate() if cam else 0:5.1f} FPS"

    def _debug_lines(self, di: DisplayItem) -> List[str]:
        st = self.stats
        eng, cam = self.engine, self.camera
        assert eng is not None and cam is not None
        s = self.servo.stats() if self.servo else None
        o, a = di.obs, di.angles
        c = o.center
        tgt = eng.names.get(eng.foe_id, "?") if o.state is TargetState.TRACKING else "-"
        center = f"{c[0]:.0f},{c[1]:.0f}" if c else "-"
        err_px = f"{di.out.err_px[0]:.0f},{di.out.err_px[1]:.0f}" if di.out else "-"
        return [
            f"GPU: {eng.report.device_name}  {eng.info()['backend'].split(' / ')[1]}",
            f"FPS pipeline {st.pipeline_fps.rate():.1f}  camera {cam.fps.rate():.1f}  display {self.display_frames / max(time.perf_counter() - st.started, 1e-6):.1f}",
            f"latency ms  infer {di.infer_ms:.1f}  track {di.track_ms:.2f}  e2e {di.e2e_ms:.1f}  display {self.last_display_ms:.1f}",
            f"serial: {s.state.value if s else 'n/a'}  cmd rate {s.send_rate_hz if s else 0:.0f}/s  pub->write {s.publish_to_write_ms if s else float('nan'):.2f} ms  rtt {s.ping_rtt_ms if s else float('nan'):.2f} ms",
            f"target: {tgt}  conf {o.conf:.2f}  id {o.track_id}  center {center}",
            f"angles  X {a.x:6.1f}  Y1 {a.y1:6.1f}  Y2 {a.y2:6.1f}   err px {err_px}",
            f"camera {self._frame_shape[1]}x{self._frame_shape[0]}   inference {eng.in_w}x{eng.in_h}   tracker {self.cfg.tracker_type}",
        ]

    def _status_line(self) -> str:
        st = self.stats
        s = self.servo.stats() if self.servo else None
        return (f"fps pipeline {st.pipeline_fps.rate():.1f} camera {self.camera.fps.rate() if self.camera else 0:.1f} | "
                f"infer {st.ms['infer_total'].mean:.1f} ms track {st.ms['tracking'].mean:.2f} ms e2e {st.ms['e2e'].mean:.1f} ms | "
                f"state {self.tracker.state.value if self.tracker else '?'} | "
                f"serial {s.state.value if s else 'n/a'} {s.send_rate_hz if s else 0:.0f}/s drops {s.commands_dropped if s else 0}")

    # ================================================================== shutdown
    def park(self, timeout: float = 5.0) -> None:
        """Gently ramp to the neutral pose (normal exit only, link healthy, motion was on)."""
        if self.servo is None or self.ctrl is None or not self._motion or not self.servo.healthy:
            return
        log.info("parking servos at the neutral pose")
        t_end = time.perf_counter() + timeout
        self._motion = True
        self.servo.set_motion_enabled(True)
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            angles, arrived = self.ctrl.move_toward_center(now)
            self._publish(angles, now)
            if arrived:
                break
            time.sleep(1.0 / 60.0)
        time.sleep(0.15)                                              # let the last packet leave and the servo settle

    def shutdown(self) -> None:
        """Ordered, idempotent, exception-proof. Nothing is ever sent to the servos after this returns."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        log.info("shutting down (%s)", self.exit_reason or "end of run")
        self._stop.set()
        steps: List[Tuple[str, Callable[[], None]]] = [
            ("trigger", self._stop_trigger),
            ("vision thread", self._join_vision),
            ("park", self._maybe_park),
            ("trigger servo rest", self._trigger_to_rest),
            ("serial", lambda: self.servo.stop() if self.servo else None),
            ("camera", lambda: self.camera.stop() if self.camera else None),
            ("windows", self._close_windows),
            ("trace", self._close_trace),
            ("video", lambda: self._recorder.close() if self._recorder else None),
            ("web HUD", lambda: self.web.stop() if self.web else None),
            ("desktop shell", self._close_shell),
            ("engine", lambda: self.engine.close() if (self.engine and self._owns_engine) else None),
        ]
        for name, fn in steps:
            try:
                fn()
            except Exception:
                log.exception("error during shutdown step '%s' (continuing)", name)
        alive = [t.name for t in threading.enumerate() if t.is_alive() and t is not threading.current_thread() and not t.daemon]
        if alive:
            log.error("non-daemon threads still alive after shutdown: %s", alive)
        log.info("shutdown complete")

    def _close_shell(self) -> None:
        sh = self._shell
        if sh is not None and sh.poll() is None:
            sh.terminate()
            try:
                sh.wait(3.0)
            except Exception:
                sh.kill()

    def _maybe_park(self) -> None:
        """Normal exit: park (PARK_ON_EXIT). Fault exit: hold where we are unless PARK_ON_FAULT says otherwise."""
        normal = self.exit_code == EXIT_OK
        if (normal and self.cfg.park_on_exit) or (not normal and self.cfg.park_on_fault):
            self.park()
        elif self.servo is not None:
            self.servo.request_hold()                                  # make sure the firmware stops slewing right now

    def _stop_trigger(self) -> None:
        if self.trigger:
            self.trigger.disarm("shutdown")
        if self.sequencer:
            self.sequencer.stop()

    def _join_vision(self) -> None:
        if self._vision is not None and self._vision.is_alive():
            self._vision.join(3.0)
            if self._vision.is_alive():
                log.error("vision thread did not stop in time (possible GPU hang); servo thread will still be stopped")

    def _close_windows(self) -> None:
        if self._gui_ok:
            import cv2
            cv2.destroyAllWindows()
            for _ in range(3):
                cv2.waitKey(1)

    def _close_trace(self) -> None:
        if self._trace_file is not None:
            self._trace_file.close()
            self._trace_file = None
