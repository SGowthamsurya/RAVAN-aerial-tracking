"""Pipeline: camera -> RF-DETR (ONNX Runtime, CPU) -> tracker / target state machine -> path prediction -> display, plus shutdown.

Threads
    camera-capture   reads frames, keeps only the newest                      (camera.py)
    vision           newest frame -> infer -> track -> predict -> publish     (this file; never waits for the display)
    main             display / keyboard / watchdogs / ordered shutdown        (cv2.imshow must stay on one thread)

Raspberry Pi build of the PC pipeline.py, vision path only: the servo controller, serial link, trigger / shot cycle, manual jog, web HUD,
telemetry window, recorder and power-up sequence drive or report the RAVAN hardware and are removed. Unchanged: the latest-frame hand-off,
the detector -> TargetTracker flow (same state machine, same OC-SORT), the target body centroid, SAFE_IDLE on camera / inference faults, the
HUD / classic overlay, the watchdogs and the ordered shutdown. Added (user's choice): the image-space path prediction of the PC's
detection-only app (path_prediction.py, +100/+200/+300 ms), updated exactly as there (only on NEW camera images) and drawn on the view.

Keys (window): R reset tracker, D debug overlay, P snapshot, Q / Esc quit.
Every failure ends in SAFE_IDLE or a stop with a logged reason; nothing is swallowed.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from aiming import Body, body_of, draw_crosshair
from camera import CameraCapture, CameraError, FrameSource, make_source
from concurrency import LatestSlot
from config import Config, resolve_path
from detections import Detections
from detr_inference import InferenceError, RFDETROnnxEngine
from diagnostics import PipelineStats
from tracker import TargetObservation, TargetState, TargetTracker, make_backend

log = logging.getLogger("ravan.pipeline")

EXIT_OK, EXIT_SETUP, EXIT_CAMERA, EXIT_INFERENCE = 0, 1, 2, 3


@dataclass(frozen=True)
class Detection:
    """The standard detection format the path predictor reads (PC detectors.Detection)."""
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float


def to_detection_list(raw: Detections, names: Dict[int, str]) -> List[Detection]:
    out = []
    for i in range(len(raw)):
        x1, y1, x2, y2 = (float(v) for v in raw.xyxy[i])
        k = int(raw.cls[i])
        out.append(Detection(k, names.get(k, str(k)), float(raw.conf[i]), x1, y1, x2, y2, (x1 + x2) / 2.0, (y1 + y2) / 2.0))
    return out


@dataclass
class RunOptions:
    source: Optional[str] = None             # None -> cfg.source ("camera")
    display: Optional[bool] = None           # None -> cfg.display_enabled
    paced: bool = True                       # pace file sources like a camera
    paced_fps: float = 30.0
    source_factory: Optional[Callable[[], FrameSource]] = None      # inject a prebuilt source (tests)
    engine: Optional[RFDETROnnxEngine] = None                        # reuse an already warmed-up engine


@dataclass
class DisplayItem:
    frame: np.ndarray
    dets: Detections
    obs: TargetObservation
    seq: int
    infer_ms: float
    track_ms: float
    e2e_ms: float
    body: Optional[Body] = None
    pred: Optional[Any] = None               # path_prediction.PathPrediction


class FatalError(RuntimeError):
    def __init__(self, msg: str, code: int) -> None:
        super().__init__(msg)
        self.code = code


class Pipeline:
    def __init__(self, cfg: Config, opts: Optional[RunOptions] = None) -> None:
        self.cfg = cfg
        self.opts = opts or RunOptions()
        self.show = cfg.display_enabled if self.opts.display is None else self.opts.display
        self.debug = cfg.debug_enabled
        self.stats = PipelineStats()
        self.engine: Optional[RFDETROnnxEngine] = None
        self._owns_engine = True
        self.camera: Optional[CameraCapture] = None
        self.tracker: Optional[TargetTracker] = None
        self.paths: Optional[Any] = None
        self.display_slot: LatestSlot[DisplayItem] = LatestSlot()
        self._vision: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._shutdown_done = False
        self.exit_code = EXIT_OK
        self.exit_reason = ""
        self._reset_req = False
        self._safe_reasons: Dict[str, str] = {}
        self._last_result_t = time.perf_counter()
        self._stall_reported = False
        self._frame_shape: Tuple[int, int] = (0, 0)
        self._gui_ok = False
        self._warm_infer_s = 0.0
        self.last_display_ms = 0.0
        self.display_frames = 0

    # ================================================================== setup
    def setup(self) -> None:
        opts = self.opts
        # 1. detector (RF-DETR, ONNX Runtime on the CPU)
        self._owns_engine = opts.engine is None
        self.engine = opts.engine or self._make_engine(self.cfg)
        # 2. camera / source
        src, realtime = self._open_source()
        # 3. warm the inference path with the real frame geometry BEFORE any frame is processed (not counted in latency)
        t0 = time.perf_counter()
        self.engine.warmup(self._frame_shape, self.cfg.warmup_iterations)
        self._warm_infer_s = (time.perf_counter() - t0) / max(self.cfg.warmup_iterations, 1)
        self._make_capture(src, realtime)
        # 4. tracking (+ path prediction)
        self._make_tracking()

    @staticmethod
    def _make_engine(cfg: Config) -> RFDETROnnxEngine:
        path = cfg.resolved_model_path()
        eng = RFDETROnnxEngine(path, conf_floor=cfg.model_conf_floor, color_resolve=cfg.color_resolve, threads=cfg.inference_threads,
                               exact_resize=cfg.exact_resize)
        log.info("detector: RF-DETR %s (%s), conf floor %.2f, acquire %.2f, retain %.2f, loaded in %.1f s", path, eng.meta.get("precision"),
                 cfg.model_conf_floor, cfg.confidence_threshold, cfg.retain_confidence_threshold, eng.load_s)
        return eng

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

    def _make_tracking(self) -> None:
        cfg = self.cfg
        assert self.engine is not None
        h, w = self._frame_shape
        self.tracker = TargetTracker(cfg, make_backend(cfg), (w, h), self.engine.foe_id, self.engine.friendly_ids)
        if cfg.path_prediction:
            from path_prediction import PathPredictor
            self.paths = PathPredictor(acquire_conf=cfg.confidence_threshold, retain_conf=cfg.retain_confidence_threshold)

    # ================================================================== operator requests (main thread)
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
        assert self.tracker is not None
        if self._safe_reasons and not had:
            log.error("SAFE_IDLE: %s", "; ".join(self._safe_reasons.values()))
            self.tracker.set_safe_idle(True, "; ".join(self._safe_reasons.values()), now)
        elif not self._safe_reasons and had:
            log.warning("leaving SAFE_IDLE")
            self.tracker.set_safe_idle(False, "causes cleared", now)

    # ================================================================== vision thread
    def _vision_loop(self) -> None:
        assert self.engine and self.camera and self.tracker
        cfg, st = self.cfg, self.stats
        seq = 0
        errors = 0
        prev_thumb: Optional[np.ndarray] = None
        last_pred: Optional[Any] = None
        import cv2
        while not self._stop.is_set():
            item = self.camera.slot.get(seq, timeout=0.05)
            now = time.perf_counter()
            if self._reset_req:
                self._reset_req = False
                self.tracker.reset(now)
                if self.paths is not None:
                    self.paths.reset()
                    last_pred = None
                log.info("operator: tracker reset")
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
                    self._fatal("repeated inference failures (model / runtime problem)", EXIT_INFERENCE)
                    break
                continue
            self._set_safe("inference", None, now)
            t1 = time.perf_counter()
            obs = self.tracker.update(dets, pkt.t_capture, None)
            # the target's BODY (colour centroid + orientation), drawn with the crosshair
            body = body_of(pkt.frame, obs.box) if (obs.state is TargetState.TRACKING and obs.measured and obs.box is not None) else None
            pred = None
            if self.paths is not None:
                # as in the PC detection-only app: the webcam can repeat an image; only NEW images update the predictor, with their capture time
                thumb = cv2.resize(pkt.frame, (64, 36), interpolation=cv2.INTER_AREA)
                new_image = prev_thumb is None or not np.array_equal(thumb, prev_thumb)
                prev_thumb = thumb
                if new_image or last_pred is None:
                    last_pred = self.paths.update(to_detection_list(dets, self.engine.names), pkt.t_capture)
                pred = last_pred
            t2 = time.perf_counter()
            e2e = (t2 - pkt.t_capture) * 1000.0
            for k, v in (("preprocess", tm.preprocess_ms), ("inference", tm.infer_ms), ("postprocess", tm.postprocess_ms),
                         ("infer_total", (t1 - t0) * 1000.0), ("tracking", (t2 - t1) * 1000.0), ("e2e", e2e), ("loop", (t2 - now) * 1000.0)):
                st.add(k, v)
            st.frame_done(t2, pkt.t_capture)
            self._last_result_t = t2
            if self.show:
                self.display_slot.put(DisplayItem(pkt.frame, dets, obs, new_seq, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, e2e, body, pred))
        self.display_slot.close()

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

    # ================================================================== run / main thread
    def start_threads(self) -> None:
        assert self.camera is not None
        self._last_result_t = time.perf_counter()                    # the stall watchdog starts now, not when setup began
        self.camera.start()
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

    def _render(self, di: DisplayItem) -> np.ndarray:
        """The window image: HUD (or classic overlay) + crosshair + predicted path, drawn on a COPY (P saves the clean frame)."""
        import cv2
        cfg, eng = self.cfg, self.engine
        assert eng is not None
        frame = di.frame.copy()
        if cfg.display_style == "hud":
            from hud import draw_hud
            draw_hud(frame, di.dets, di.obs, eng.names, eng.foe_id, {
                "mode": "", "phase": "", "fps": f"{self.stats.pipeline_fps.rate():.1f} FPS",
                "hint": "R  reset tracker     D  debug     P  snapshot     Q  quit"})
            if self.debug:
                self._draw_debug(frame, di)
        else:
            from display import draw_overlay
            draw_overlay(frame, di.dets, di.obs, eng.names, eng.foe_id, self._header(), self._debug_lines(di) if self.debug else None, "")
        if cfg.display_crosshair:
            draw_crosshair(frame, di.body)
        if di.pred is not None:
            from path_prediction import draw_path
            draw_path(frame, di.pred)
        if cfg.display_scale != 1.0:
            frame = cv2.resize(frame, None, fx=cfg.display_scale, fy=cfg.display_scale)
        return frame

    def _main_loop(self) -> None:
        import cv2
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
                    cv2.imshow(cfg.window_name, self._render(di))
                    last_frame = di.frame
                    last_draw = now
                    self.last_display_ms = (time.perf_counter() - t0) * 1000.0
                    self.stats.add("display", self.last_display_ms)
                    self.display_frames += 1
                key = cv2.waitKey(1)
                if key != -1:
                    self._on_key(key & 0xFF, last_frame)
                try:
                    if cv2.getWindowProperty(cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        self.request_stop("display window closed")
                except cv2.error:
                    self.request_stop("display window closed")
            else:
                self._stop.wait(0.05)
            if time.perf_counter() - last_report > 5.0:
                last_report = time.perf_counter()
                log.info(self._status_line())

    def _stall_limit_s(self) -> float:
        """FRAME_STALL_TIMEOUT_S was chosen for a 2 ms GPU inference. On the Pi one inference legitimately takes a large part of a second,
        so the limit is never below 4x the measured inference time (else every frame would be reported as a hang)."""
        st = self.stats.ms["infer_total"]
        typical = (st.percentile(95) / 1000.0) if len(st) else self._warm_infer_s
        return max(self.cfg.frame_stall_timeout_s, 4.0 * typical)

    def _watchdogs(self) -> None:
        now = time.perf_counter()
        cam = self.camera
        if self._vision is not None and not self._vision.is_alive() and not self._stop.is_set():
            self.request_stop("vision thread terminated unexpectedly", EXIT_INFERENCE)
            return
        limit = self._stall_limit_s()
        if cam is not None and cam.frame_age() < self.cfg.camera_stall_timeout_s and now - self._last_result_t > limit:
            if not getattr(self, "_vision_stall_logged", False):
                self._vision_stall_logged = True
                log.error("vision loop has not produced a result for %.1fs (inference hang?)", now - self._last_result_t)
            if now - self._last_result_t > 5.0 * limit + 3.0:
                self.request_stop("vision loop stalled", EXIT_INFERENCE)
        else:
            self._vision_stall_logged = False

    def _on_key(self, key: int, frame: Optional[np.ndarray]) -> None:
        k = chr(key).lower() if 32 <= key < 127 else ""
        if key == 27 or k == "q":
            self.request_stop("operator quit")
        elif k == "r":
            self.request_reset()
        elif k == "d":
            self.debug = not self.debug
        elif k == "p" and frame is not None:
            import cv2
            out = resolve_path("output")
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(path, frame)
            log.info("saved %s", path)

    # ------------------------------------------------------------------ text for the overlay / log
    def _header(self) -> str:
        cam = self.camera
        return f"pipeline {self.stats.pipeline_fps.rate():5.1f} FPS | camera {cam.fps.rate() if cam else 0:5.1f} FPS"

    def _debug_lines(self, di: DisplayItem) -> List[str]:
        from diagnostics import cpu_temp_c
        st = self.stats
        eng, cam = self.engine, self.camera
        assert eng is not None and cam is not None
        o = di.obs
        c = o.center
        tgt = eng.names.get(eng.foe_id, "?") if o.state is TargetState.TRACKING else "-"
        center = f"{c[0]:.0f},{c[1]:.0f}" if c else "-"
        t = cpu_temp_c()
        return [
            f"CPU: {eng.info()['backend']}  {eng.meta.get('precision', '')}" + (f"  {t:.0f} C" if t is not None else ""),
            f"FPS pipeline {st.pipeline_fps.rate():.1f}  camera {cam.fps.rate():.1f}  display {self.display_frames / max(time.perf_counter() - st.started, 1e-6):.1f}",
            f"latency ms  infer {di.infer_ms:.0f} (pre {st.ms['preprocess'].last:.0f} net {st.ms['inference'].last:.0f} post {st.ms['postprocess'].last:.1f})"
            f"  track {di.track_ms:.2f}  e2e {di.e2e_ms:.0f}  display {self.last_display_ms:.0f}",
            f"target: {tgt}  conf {o.conf:.2f}  id {o.track_id}  center {center}",
            f"camera {self._frame_shape[1]}x{self._frame_shape[0]}   inference {eng.in_w}x{eng.in_h}   tracker {self.cfg.tracker_type}",
        ]

    def _draw_debug(self, frame: np.ndarray, di: DisplayItem) -> None:
        import cv2
        y = 80
        for line in self._debug_lines(di):
            cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            y += 17

    def _status_line(self) -> str:
        from diagnostics import cpu_temp_c, rss_mb
        st = self.stats
        t, r = cpu_temp_c(), rss_mb()
        return (f"fps pipeline {st.pipeline_fps.rate():.2f} camera {self.camera.fps.rate() if self.camera else 0:.1f} | "
                f"infer {st.ms['infer_total'].mean:.0f} ms (net {st.ms['inference'].mean:.0f}) track {st.ms['tracking'].mean:.2f} ms "
                f"e2e {st.ms['e2e'].mean:.0f} ms | state {self.tracker.state.value if self.tracker else '?'}"
                + (f" | {t:.0f} C" if t is not None else "") + (f" | RSS {r:.0f} MB" if r is not None else ""))

    # ================================================================== shutdown
    def shutdown(self) -> None:
        """Ordered, idempotent, exception-proof."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        log.info("shutting down (%s)", self.exit_reason or "end of run")
        self._stop.set()
        steps: List[Tuple[str, Callable[[], None]]] = [
            ("vision thread", self._join_vision),
            ("camera", lambda: self.camera.stop() if self.camera else None),
            ("windows", self._close_windows),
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

    def _join_vision(self) -> None:
        if self._vision is not None and self._vision.is_alive():
            self._vision.join(max(3.0, 2.0 * self._stall_limit_s()))
            if self._vision.is_alive():
                log.error("vision thread did not stop in time")

    def _close_windows(self) -> None:
        if self._gui_ok:
            import cv2
            cv2.destroyAllWindows()
            for _ in range(3):
                cv2.waitKey(1)
