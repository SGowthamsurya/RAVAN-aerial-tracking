"""RAVAN DETECTION-ONLY TEST (integrated webcam -> CUDA YOLO -> boxes -> window).

    python detection_test.py                      # automatic: probe camera, test sizes 512x288 / 640x384 / 640x640
    python detection_test.py --sizes 640x384      # one size
    python detection_test.py --frames 0 --tests live --sizes 640x384     # live window until you press Q

PHYSICALLY SAFE BY CONSTRUCTION. This file and every project module it imports contain no serial port, Arduino, servo, GPIO,
trigger, tracker or controller code. That is VERIFIED at start-up by scanning the source (and again at the end by checking which
modules were actually loaded); the test refuses to run if the scan finds anything. It never opens a serial port, so it is safe
even with the Arduino plugged in.

What it measures (all real, nothing estimated)
    camera capture FPS        the capture thread alone, per mode (DirectShow/MSMF x MJPG/YUY2)
    pre/inference/post ms     CUDA-event stage times of the real GPU pipeline
    TEST 2 minimal            camera -> inference -> detections, no drawing, no window
    inference ceiling         the same inference repeated back-to-back on a live frame (NOT limited by the camera)
    TEST 1 live display       camera -> inference -> boxes -> cv2.imshow (user-visible FPS)
Latest-frame design: a capture thread keeps ONLY the newest frame; the consumer takes the newest one and older frames are
overwritten, never queued. The age of every frame at pick-up is recorded to prove no queue builds up.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("YOLO_AUTOINSTALL", "False")        # never pip-install anything behind the user's back
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.join(ROOT, "scripts")

# ============================================================================================ safety verification
# Modules / calls that must NEVER be reachable from this test.
FORBIDDEN_IMPORTS = {"serial", "RPi", "servo_controller", "controller", "trigger", "tracker", "pipeline", "mock_arduino", "protocol",
                     "benchmark", "diagnostics", "main", "display", "pyfirmata", "smbus", "spidev", "gpiozero"}
FORBIDDEN_CALLS = {"Serial", "serial_for_url", "ServoController", "TargetController", "TriggerLogic", "TriggerSequencer", "TargetTracker",
                   "make_backend", "setmode", "PWM", "publish", "send_trigger", "encode_motion", "encode_hold", "encode_trigger",
                   "find_arduino_port", "open_pyserial", "list_serial_ports", "ping_test", "request_hold", "set_motion_enabled"}
SERIAL_RECEIVERS = {"ser", "port", "serial", "_port", "arduino"}


def _local_module_path(name: str) -> Optional[str]:
    for base in (ROOT, SCRIPTS):
        p = os.path.join(base, name + ".py")
        if os.path.isfile(p):
            return p
    return None


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:                                        # different drive: show the absolute path
        return path


def verify_detection_only(entry: str = os.path.abspath(__file__)) -> Tuple[bool, List[str], List[str]]:
    """Static scan of this file and every project module reachable through its imports. Returns (ok, problems, files_scanned)."""
    problems: List[str] = []
    scanned: List[str] = []
    todo = [entry]
    seen: Set[str] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        rel = _rel(path)
        scanned.append(rel)
        with open(path, encoding="utf-8-sig") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            roots: List[str] = []
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots = [node.module.split(".")[0]]
            for r in roots:
                if r in FORBIDDEN_IMPORTS:
                    problems.append(f"{rel}:{line}: imports forbidden module '{r}'")
                else:
                    lp = _local_module_path(r)
                    if lp:
                        todo.append(lp)
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if name in FORBIDDEN_CALLS:
                    problems.append(f"{rel}:{line}: calls forbidden '{name}()'")
                if isinstance(f, ast.Attribute) and f.attr == "write":
                    v = f.value
                    recv = v.id if isinstance(v, ast.Name) else (v.attr if isinstance(v, ast.Attribute) else "")
                    if recv in SERIAL_RECEIVERS:
                        problems.append(f"{rel}:{line}: '{recv}.write()' looks like a serial write")
    return (not problems), problems, sorted(scanned)


def loaded_forbidden_modules() -> List[str]:
    return sorted(m for m in sys.modules if m in FORBIDDEN_IMPORTS)


# ---- the safety check runs BEFORE the project/hardware-adjacent imports below
_SAFE, _PROBLEMS, _SCANNED = verify_detection_only()
if not _SAFE:
    print("SAFETY CHECK FAILED - the detection-only test refuses to run:")
    for _p in _PROBLEMS:
        print("   ", _p)
    sys.exit(3)

import cv2                                                   # noqa: E402
import numpy as np                                           # noqa: E402

import config as C                                           # noqa: E402
import model_discovery as md                                 # noqa: E402
from camera import CameraCapture, CameraError, CvCameraSource   # noqa: E402
from inference import CudaUnavailableError, GPUInference, InferenceError, probe_cuda   # noqa: E402
from measure import fps_from_intervals, stats                 # noqa: E402
from monitors import CpuMonitor, GpuMonitor                  # noqa: E402
from winutil import high_resolution_timer                    # noqa: E402

WINDOW = "RAVAN detection test (Q to stop)"


# ============================================================================================ camera discovery (shared module)
from camera_discovery import CameraSetupError, CamDevice, choose_integrated, enumerate_devices   # noqa: E402


@dataclass
class CamMode:
    backend: str
    index: int
    fourcc: str
    fps_req: int
    width: int = 0
    height: int = 0
    fps_measured: float = 0.0
    brightness: float = 0.0
    error: str = ""
    driver_fps: float = 0.0
    read_ms: float = 0.0


def cam_cfg(mode: CamMode, w: int, h: int) -> C.Config:
    return dataclasses.replace(C.Config(), camera_index=mode.index, camera_backend=mode.backend, camera_fourcc=mode.fourcc,
                               camera_width=w, camera_height=h, camera_fps=mode.fps_req, camera_buffer_size=1)


def probe_mode(mode: CamMode, w: int, h: int, seconds: float) -> CamMode:
    """Open the camera in this mode, read for ``seconds`` and report what it REALLY delivers. Guarded by a timeout (drivers can hang)."""
    result: Dict[str, Any] = {}

    def work() -> None:
        src = CvCameraSource(cam_cfg(mode, w, h))
        try:
            src.open()
            mode.width, mode.height, mode.driver_fps = src.width, src.height, src.fps
            n, t0, bright, rd = 0, time.perf_counter(), [], []
            while time.perf_counter() - t0 < seconds:
                a = time.perf_counter()
                f = src.read()
                if f is None:
                    continue
                rd.append((time.perf_counter() - a) * 1000)
                n += 1
                if n % 10 == 0:
                    bright.append(float(f[::16, ::16].mean()))
            dt = time.perf_counter() - t0
            mode.fps_measured = n / dt if dt > 0 else 0.0
            mode.brightness = float(np.mean(bright)) if bright else 0.0
            mode.read_ms = float(np.mean(rd)) if rd else 0.0
        except CameraError as exc:
            mode.error = str(exc)
        except Exception as exc:
            mode.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                src.close()
            except Exception:
                pass
        result["done"] = True

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(seconds + 12.0)
    if not result.get("done"):
        mode.error = "open/read hung (driver)"
    return mode


# ============================================================================================ statistics

# ============================================================================================ overlay (lightweight)
def draw_boxes(frame: np.ndarray, dets: Any, names: Dict[int, str], fps_text: str) -> None:
    for i in range(len(dets)):
        x1, y1, x2, y2 = (int(v) for v in dets.xyxy[i])
        k = int(dets.cls[i])
        col = (60, 60, 240) if names.get(k) == "Foe" else (80, 200, 80)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"{names.get(k, k)} {dets.conf[i]:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    cv2.putText(frame, fps_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, fps_text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)


def console_q_pressed() -> bool:
    try:
        import msvcrt
        while msvcrt.kbhit():
            if msvcrt.getwch().lower() == "q":
                return True
    except Exception:
        pass
    return False


# ============================================================================================ the measured loops
@dataclass
class TestResult:
    label: str
    size: str
    frames: int = 0
    duration_s: float = 0.0
    fps: Dict[str, float] = field(default_factory=dict)
    infer_ms: Dict[str, float] = field(default_factory=dict)
    pre_ms: float = 0.0
    fwd_ms: float = 0.0
    post_ms: float = 0.0
    nms_ms: float = 0.0
    draw_ms: float = 0.0
    show_ms: float = 0.0
    wait_ms: float = 0.0
    e2e_ms: Dict[str, float] = field(default_factory=dict)
    frame_age_ms: Dict[str, float] = field(default_factory=dict)
    camera_fps: float = 0.0
    fps_series: List[float] = field(default_factory=list)       # processed FPS per 2 s window (shows camera-rate switches)
    stale_dropped: int = 0
    idle_fraction: float = 0.0
    detections: int = 0
    frames_with_det: int = 0
    cpu_proc: float = float("nan")
    cpu_sys: float = float("nan")
    gpu_util: float = float("nan")
    gpu_clock: float = float("nan")
    gpu_power: float = float("nan")
    aborted: bool = False


def run_stream_test(engine: GPUInference, cam: CameraCapture, label: str, size: str, n_warm: int, n_meas: int, display: bool,
                    stop: threading.Event, report_every: float = 2.0) -> TestResult:
    """Newest-frame loop. display=False: camera -> inference -> detections only. display=True: + boxes + cv2.imshow."""
    res = TestResult(label=label, size=size)
    names = engine.names
    first = cam.slot.peek()
    last = first[0] if first else 0
    done_t: List[float] = []
    L: Dict[str, List[float]] = {k: [] for k in ("infer", "pre", "fwd", "post", "nms", "draw", "show", "wait", "e2e", "age")}
    seq_first = seq_last = None
    t_cap_first = t_cap_last = 0.0
    idle = 0.0
    total = 0
    t_prev_done = time.perf_counter()
    t_report = time.perf_counter()
    since_report = [0, 0.0, 0]                                 # frames, infer ms sum, detections
    cpu, gpu = CpuMonitor(4.0), GpuMonitor(5.0)
    mon_started = False
    fps_text = "..."
    unlimited = n_meas <= 0
    while unlimited or total < n_warm + n_meas:
        if stop.is_set() or console_q_pressed():
            stop.set()
            res.aborted = True
            break
        item = cam.slot.get(last, timeout=1.0)
        if item is None:
            if cam.frame_age() > 3.0:
                raise CameraError("camera stopped delivering frames during the test")
            continue
        seq, pkt = item
        t_pick = time.perf_counter()
        skipped = (seq - last - 1) if last else 0
        last = seq
        dets, tm = engine.infer(pkt.frame)
        draw_ms = show_ms = wait_ms = 0.0
        if display:
            d0 = time.perf_counter()
            draw_boxes(pkt.frame, dets, names, fps_text)
            d1 = time.perf_counter()
            cv2.imshow(WINDOW, pkt.frame)
            d2 = time.perf_counter()
            key = cv2.waitKey(1) & 0xFF
            d3 = time.perf_counter()
            draw_ms, show_ms, wait_ms = (d1 - d0) * 1000, (d2 - d1) * 1000, (d3 - d2) * 1000
            if key in (ord("q"), ord("Q"), 27):
                stop.set()
                res.aborted = True
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    stop.set()
                    res.aborted = True
                    break
            except cv2.error:
                stop.set()
                res.aborted = True
                break
        t_done = time.perf_counter()
        total += 1
        since_report[0] += 1
        since_report[1] += tm.total_ms
        since_report[2] += len(dets)
        if not mon_started and total >= max(n_warm, 1):            # utilisation monitors cover the MEASURED part only
            cpu.start()
            gpu.start()
            mon_started = True
            t_prev_done = t_done
        if total > n_warm:
            if seq_first is None:
                seq_first, t_cap_first = seq, pkt.t_capture
            seq_last, t_cap_last = seq, pkt.t_capture
            done_t.append(t_done)
            idle += max(t_pick - t_prev_done, 0.0)
            res.stale_dropped += skipped
            L["infer"].append(tm.total_ms)
            L["pre"].append(tm.preprocess_ms)
            L["fwd"].append(tm.gpu_infer_ms)
            L["post"].append(tm.gpu_post_ms + tm.nms_ms)
            L["nms"].append(tm.nms_ms)
            L["draw"].append(draw_ms)
            L["show"].append(show_ms)
            L["wait"].append(wait_ms)
            L["e2e"].append((t_done - pkt.t_capture) * 1000.0)
            L["age"].append((t_pick - pkt.t_capture) * 1000.0)
            res.detections += len(dets)
            res.frames_with_det += 1 if len(dets) else 0
        t_prev_done = t_done
        now = t_done
        if now - t_report >= report_every:
            fps = since_report[0] / (now - t_report)
            fps_text = f"{fps:5.1f} FPS  infer {since_report[1] / max(since_report[0], 1):.1f} ms"
            phase = "warm-up" if total <= n_warm else "measuring"
            if total > n_warm:
                res.fps_series.append(round(fps, 1))
            print(f"  [{label} {size}] {phase}: FPS: {fps:5.1f}   Inference: {since_report[1] / max(since_report[0], 1):4.1f} ms   "
                  f"Detections: {since_report[2]}", flush=True)
            t_report = now
            since_report = [0, 0.0, 0]
    if mon_started:
        cpu.stop()
        gpu.stop()
        res.cpu_proc, res.cpu_sys = cpu.proc.mean, cpu.system.mean
        res.gpu_util, res.gpu_clock, res.gpu_power = gpu.util.mean, gpu.clock.mean, gpu.power.mean
    res.frames = len(done_t)
    if len(done_t) >= 2:
        res.duration_s = done_t[-1] - done_t[0]
        res.fps = fps_from_intervals(done_t)
        res.idle_fraction = idle / max(res.duration_s, 1e-9)
        if seq_first is not None and seq_last is not None and t_cap_last > t_cap_first:
            res.camera_fps = (seq_last - seq_first) / (t_cap_last - t_cap_first)
    res.infer_ms = stats(L["infer"])
    res.pre_ms, res.fwd_ms, res.post_ms, res.nms_ms = (float(np.mean(L[k])) if L[k] else float("nan") for k in ("pre", "fwd", "post", "nms"))
    res.draw_ms, res.show_ms, res.wait_ms = (float(np.mean(L[k])) if L[k] else 0.0 for k in ("draw", "show", "wait"))
    res.e2e_ms = stats(L["e2e"])
    res.frame_age_ms = stats(L["age"])
    return res


def run_ceiling(engine: GPUInference, cam: CameraCapture, size: str, n: int = 600) -> TestResult:
    """Raw detector speed: the SAME live frame inferred back-to-back (not limited by the camera)."""
    res = TestResult(label="ceiling", size=size)
    item = cam.slot.get(0, timeout=3.0)
    if item is None:
        raise CameraError("no frame available for the ceiling test")
    frame = item[1].frame.copy()
    for _ in range(60):
        engine.infer(frame)
    L: Dict[str, List[float]] = {k: [] for k in ("infer", "pre", "fwd", "post")}
    t: List[float] = []
    cpu, gpu = CpuMonitor(4.0), GpuMonitor(5.0)
    cpu.start()
    gpu.start()
    for _ in range(n):
        dets, tm = engine.infer(frame)
        t.append(time.perf_counter())
        L["infer"].append(tm.total_ms)
        L["pre"].append(tm.preprocess_ms)
        L["fwd"].append(tm.gpu_infer_ms)
        L["post"].append(tm.gpu_post_ms + tm.nms_ms)
        res.detections += len(dets)
    cpu.stop()
    gpu.stop()
    res.frames = n
    res.fps = fps_from_intervals(t)
    res.duration_s = t[-1] - t[0]
    res.infer_ms = stats(L["infer"])
    res.pre_ms, res.fwd_ms, res.post_ms = (float(np.mean(L[k])) for k in ("pre", "fwd", "post"))
    res.cpu_proc, res.cpu_sys = cpu.proc.mean, cpu.system.mean
    res.gpu_util, res.gpu_clock, res.gpu_power = gpu.util.mean, gpu.clock.mean, gpu.power.mean
    return res


def run_live_ceiling(engine: GPUInference, cam: CameraCapture, size: str, stop: threading.Event, n: int = 600) -> TestResult:
    """Display-limited ceiling: inference + boxes + cv2.imshow + waitKey back-to-back on ONE held live frame (not camera-limited).
    Shows how fast the OpenCV window itself can run on top of the detector."""
    res = TestResult(label="live-ceiling", size=size)
    item = cam.slot.get(0, timeout=3.0)
    if item is None:
        raise CameraError("no frame available for the display ceiling test")
    frame = item[1].frame
    names = engine.names
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    for _ in range(30):
        engine.infer(frame)
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)
    L: Dict[str, List[float]] = {k: [] for k in ("infer", "draw", "show", "wait")}
    t: List[float] = []
    cpu, gpu = CpuMonitor(4.0), GpuMonitor(5.0)
    cpu.start()
    gpu.start()
    for _ in range(n):
        dets, tm = engine.infer(frame)
        a = time.perf_counter()
        draw_boxes(frame, dets, names, "display ceiling")
        b = time.perf_counter()
        cv2.imshow(WINDOW, frame)
        c = time.perf_counter()
        key = cv2.waitKey(1) & 0xFF
        d = time.perf_counter()
        t.append(d)
        L["infer"].append(tm.total_ms)
        L["draw"].append((b - a) * 1000)
        L["show"].append((c - b) * 1000)
        L["wait"].append((d - c) * 1000)
        if key in (ord("q"), ord("Q"), 27):
            stop.set()
            res.aborted = True
            break
    cpu.stop()
    gpu.stop()
    res.frames = len(t)
    if len(t) > 3:
        res.fps = fps_from_intervals(t)
        res.duration_s = t[-1] - t[0]
    res.infer_ms = stats(L["infer"])
    res.draw_ms, res.show_ms, res.wait_ms = (float(np.mean(L[k])) for k in ("draw", "show", "wait"))
    res.cpu_proc, res.cpu_sys = cpu.proc.mean, cpu.system.mean
    res.gpu_util, res.gpu_clock, res.gpu_power = gpu.util.mean, gpu.clock.mean, gpu.power.mean
    return res


def measure_capture_fps(cam: CameraCapture, seconds: float = 5.0) -> Dict[str, float]:
    """Capture thread alone: frames the camera really delivers per second (no inference)."""
    item = cam.slot.peek()
    last = item[0] if item else 0
    ts: List[float] = []
    t_end = time.perf_counter() + seconds
    first_seq = None
    seq = last
    while time.perf_counter() < t_end:
        it = cam.slot.get(last, timeout=0.5)
        if it is None:
            continue
        seq, pkt = it
        last = seq
        first_seq = first_seq if first_seq is not None else seq
        ts.append(pkt.t_capture)
    out = fps_from_intervals(ts)
    if first_seq is not None and len(ts) > 1:
        out["delivered_fps"] = (seq - first_seq) / (ts[-1] - ts[0])      # counts frames the consumer might have missed too
    return out


# ============================================================================================ quality check on recorded images
def quality_on_recorded_images(cfg: C.Config, engine: GPUInference) -> Optional[Dict[str, float]]:
    """Detection correctness of THIS configuration on the labelled project images (so speed is never traded blindly)."""
    try:
        if SCRIPTS not in sys.path:
            sys.path.insert(0, SCRIPTS)
        import eval_resolution as ER
    except Exception:
        return None
    ws = os.path.dirname(ROOT)
    res: Dict[str, float] = {}
    for tag, zname in (("train", "d1.zip"), ("heldout", "data.zip")):
        z = os.path.join(ws, "Model", "Yolo", zname)
        if not os.path.exists(z):
            continue
        data = ER.load_dataset(z)
        m = ER.evaluate(engine, data, 0)
        res[f"{tag}_AP50"], res[f"{tag}_recall"], res[f"{tag}_precision"], res[f"{tag}_n"] = m["AP50"], m["recall@op"], m["precision@op"], float(m["n_gt"])
    return res or None


# ============================================================================================ main
def parse_size(s: str) -> Tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def banner(msg: str) -> None:
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def fail(msg: str, code: int) -> int:
    print(f"\nSTOP: {msg}", flush=True)
    return code



# ============================================================================================ two-model modes (--live / --benchmark / --candidates)
def run_dual_modes(args: argparse.Namespace, rep: Any) -> int:
    """Camera -> newest-frame buffer -> ACTIVE detector -> detections -> overlay. Model A (custom RAVAN) and Model B (separate fast detector) are both
    loaded and warmed on the GPU first; ENTER only flips which one is active. Nothing here touches Arduino, serial, servos, GPIO or triggers."""
    import dual_detection as DD
    from detectors import Detector, ModelManager, is_ravan_compatible, load_models, vram_snapshot
    from fast_detector import FastDetectorInference
    from hotkeys import HotKeys

    cw, ch = parse_size(args.camera_size)
    iw, ih = parse_size(args.infer_size)
    cfg = dataclasses.replace(C.Config(), inference_width=iw, inference_height=ih, warmup_iterations=100, camera_width=cw, camera_height=ch,
                              camera_index=-1 if args.camera_index is None else args.camera_index, camera_backend="msmf",
                              fast_model_path=args.model_b or C.Config().fast_model_path)
    banner("Two-model detection: MODEL A (custom RAVAN) + MODEL B (separate fast detector)")
    src = CvCameraSource(cfg)
    try:
        src.open()
    except CameraError as exc:
        return fail(f"cannot open the camera: {exc}", 2)
    print(f"Camera: {src.describe()}")
    cam = CameraCapture(src, reconnect=False, stall_timeout_s=3.0)
    cam.start()
    manager: Optional[ModelManager] = None
    exit_code = 0
    gallery = {"d1.zip (probable training set)": os.path.join(os.path.dirname(ROOT), "Model", "Yolo", "d1.zip"),
               "data.zip (held-out)": os.path.join(os.path.dirname(ROOT), "Model", "Yolo", "data.zip")}
    try:
        print(f"Loading both models on {rep.device_name} (CUDA, FP16, inference mode) and warming them up before anything is measured...", flush=True)
        try:
            manager, lrep = load_models(cfg, (src.height, src.width), iterations=100, b_label=args.model_b_label or None, b_color_resolve=(args.model_b_classes == "color"), b_conf_floor=args.model_b_conf)
        except (md.ModelNotFoundError, CudaUnavailableError, InferenceError) as exc:
            return fail(f"model initialisation failed: {exc}", 1)
        for d in manager.detectors:
            if d.engine is not None and not str(next(d.engine.net.parameters()).device).startswith("cuda"):
                return fail(f"{d.label} is not on the GPU. Refusing to continue.", 1)
        DD.print_model_facts(manager, lrep)
        if args.live:
            ready = [d.label for d in manager.detectors if d.engine is not None]
            banner("LIVE: " + "  <->  ".join(ready) + "     ENTER = switch model, Q = quit")
            predictors = None
            if args.path_prediction or args.speed:
                from path_prediction import PathPredictor
                # per-model thresholds: Model A's configured acquire / retain; Model B's from docs/model_b/data/operating_point_few_foam.json (DETR scores differ)
                predictors = {"A": PathPredictor(acquire_conf=cfg.confidence_threshold, retain_conf=cfg.retain_confidence_threshold, rocket_cm=args.rocket_cm),
                              "B": PathPredictor(acquire_conf=0.7, retain_conf=max(0.4, args.model_b_conf), rocket_cm=args.rocket_cm)}
            summary = DD.run_live(manager, cam, HotKeys(use_console=sys.stdin is not None and sys.stdin.isatty()), show=not args.no_window,
                                  duration_s=args.duration, auto_switch_every=args.auto_switch_every, snapshot_dir=args.snapshot_dir,
                                  predictors=predictors, det_log=args.detection_log, draw_paths=args.path_prediction, show_speed=args.speed)
            print(f"\nStopped ({summary.quit_reason or 'stopped'}) after {summary.duration_s:.1f} s, {summary.frames} frames, {len(summary.switches)} switches.")
            for m in summary.per_model.values():
                if m["frames"]:
                    print(f"   {m['label']:<22s} {m['frames']:5d} frames, {m['fps']:.1f} FPS, latency {m['latency_ms']['mean']:.2f} ms (p99 {m['latency_ms']['p99']:.2f})")
            for pth in summary.snapshots:
                print("   overlay snapshot:", pth)
        if args.benchmark:
            banner("BENCHMARK: both models, same camera, same resolution, same durations (interleaved windows)")
            res = DD.run_model_benchmark(manager, cam, rep.device_name, rounds=args.rounds, ceiling_s=args.ceiling_seconds, live_s=args.live_seconds)
            res["load"] = {"vram_start": lrep.vram_start, "vram_after": lrep.vram, "load_seconds": lrep.load_seconds, "notes": lrep.notes}
            res["models_facts"] = DD.model_facts(manager)
            DD.print_benchmark(res)                                    # the measured numbers first: nothing after this point can lose them
            out_json = os.path.join(ROOT, "docs", "data", "two_model_benchmark.json")
            DD.save_json(out_json, res)
            if len([d for d in manager.detectors if d.engine is not None]) >= 2:
                print("\nModel-switch test: a second thread requests a switch every ~0.4 s while frames flow...", flush=True)
                res["switch_test"] = DD.switch_test(manager, cam)
            DD.ensure_active(manager, "A")
            if not args.no_quality:
                print("Detection check on the labelled project images (Foe boxes)...", flush=True)
                try:
                    res["quality"] = DD.quality_report(manager, gallery)
                except Exception as exc:
                    print(f"   quality check failed: {type(exc).__name__}: {exc}")
            res["vram_final"] = vram_snapshot()
            print_two_model_extras(res)
            print("saved:", DD.save_json(out_json, res))
        if args.candidates:
            banner("CANDIDATE COMPARISON for Model B (same real camera frames, same input size, interleaved)")
            dets = [manager.by_key("A")]
            for i, spec in enumerate(p.strip() for p in args.candidates.split(",") if p.strip()):
                pth, _, flag = spec.rpartition(":e2e") if spec.endswith(":e2e") else (spec, "", "")
                want_e2e = spec.endswith(":e2e")
                full = C.resolve_path(pth)
                if not os.path.isfile(full):
                    print(f"   skipped (not found): {full}")
                    continue
                before = vram_snapshot()
                try:
                    eng = FastDetectorInference(cfg, full, end2end=want_e2e)
                    eng.warmup((src.height, src.width), iterations=100)
                except Exception as exc:
                    print(f"   {os.path.basename(full)}: could not be loaded as a CUDA detector: {exc}")
                    continue
                after = vram_snapshot()
                compat = is_ravan_compatible(eng.names, cfg)
                label = os.path.basename(full) + (" [NMS-free]" if want_e2e else "") + ("" if compat else " (generic)")
                d = Detector(f"C{i}", label, "fast", full, engine=eng, ravan_compatible=compat)
                d.facts = {"file_mb": round(os.path.getsize(full) / 2 ** 20, 2), "vram_delta_mb": after["device_used_mb"] - before["device_used_mb"]}
                dets.append(d)
                print(f"   loaded {label}: {len(eng.names)} classes, head {eng.info().get('head_layout')}, GPU memory +{d.facts['vram_delta_mb']:.0f} MiB")
            cm = ModelManager(dets)
            cres = DD.run_model_benchmark(cm, cam, rep.device_name, rounds=args.rounds, ceiling_s=args.ceiling_seconds, live_s=0)
            DD.print_benchmark(cres)
            if not args.no_quality:
                cres["quality"] = DD.quality_report(cm, gallery)
                print_quality(cres["quality"], {d.key: d.label for d in dets})
            print("saved:", DD.save_json(os.path.join(ROOT, "docs", "data", "candidate_benchmark.json"), cres))
            for d in dets[1:]:
                if d.engine is not None:
                    d.engine.close()
    except CameraError as exc:
        print(f"\nCamera error: {exc}")
        exit_code = 2
    except (InferenceError, CudaUnavailableError) as exc:
        print(f"\nInference error: {exc}")
        exit_code = 1
    except KeyboardInterrupt:
        print("\nInterrupted (Ctrl+C).")
    finally:
        cam.stop()
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except cv2.error:
            pass
        if manager is not None:
            for d in manager.detectors:
                if d.engine is not None:
                    d.engine.close()
        bad = loaded_forbidden_modules()
        print("\nCleanup: webcam released, windows closed, CUDA models released.")
        print("Safety re-check at exit: forbidden modules loaded during this run: " + (", ".join(bad) if bad else "none (no serial/servo/GPIO/trigger/tracker code was ever loaded)"))
        if bad:
            exit_code = exit_code or 3
    return exit_code


def print_quality(q: Dict[str, Dict[str, Any]], labels: Dict[str, str]) -> None:
    print("\nDo the models detect the RAVAN targets? (labelled Foe boxes in the project images)")
    for k, per in q.items():
        for tag, row in per.items():
            cov = row["coverage"]
            line = (f"   {labels.get(k, k):<28s} {tag:<30s} Foe boxes {cov['foe_boxes']:3d}: covered by ANY detection >= {cov['confidence_floor']} = "
                    f"{cov['covered_by_any_class']} ({100 * cov['coverage']:.0f}%), other boxes/image {cov['other_boxes_per_image']:.2f}")
            if "foe" in row:
                f = row["foe"]
                line += f"; as 'Foe': AP50 {f['AP50']:.3f}, recall {f['recall@0.5']:.2f}, precision {f['precision@0.5']:.2f}"
            else:
                line += f"; classes on covered boxes {cov['classes_on_covered_boxes']}   (NOT a Foe detector: no Foe/Friendly class)"
            print(line)


def print_two_model_extras(res: Dict[str, Any]) -> None:
    sw = res.get("switch_test")
    if sw:
        print("\nModel switching (requests came from a separate thread while frames were flowing):")
        print(f"   switches requested {sw['switches_requested']}, applied {sw['switches_applied']}; the flip itself took {sw['apply_us']['mean']:.0f} us on average "
              f"(max {sw['apply_us']['max']:.0f} us)")
        print(f"   extra latency of the first 3 frames after a switch vs steady state: mean {sw['extra_latency_first3_ms']['mean']:+.2f} ms, max {sw['extra_latency_first3_ms']['max']:+.2f} ms")
        print(f"   frame gap at a switch: mean {sw['frame_gap_at_switch_ms']['mean']:.1f} ms, max {sw['frame_gap_at_switch_ms']['max']:.1f} ms   "
              f"(all frames: mean {sw['frame_gap_all_ms']['mean']:.1f}, max {sw['frame_gap_all_ms']['max']:.1f} ms)")
        print(f"   model objects unchanged (nothing reloaded): {sw['engines_unchanged']};  process disk reads during the test: {sw['disk_read_bytes_during_test']} bytes")
    if res.get("quality"):
        print_quality(res["quality"], {k: m["label"] for k, m in res["models"].items()})
    v0, v1 = res["load"]["vram_start"], res["vram_final"]
    print(f"\nGPU memory: {v0['device_used_mb']:.0f} MiB used before loading -> {v1['device_used_mb']:.0f} MiB with both models resident "
          f"(+{v1['device_used_mb'] - v0['device_used_mb']:.0f} MiB incl. CUDA context) of {v1['device_total_mb']:.0f} MiB; {v1['device_free_mb']:.0f} MiB free; "
          f"PyTorch reserved {v1['torch_reserved_mb']:.0f} MiB")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RAVAN detection-only test (no Arduino, no serial, no servo, no GPIO, no trigger).")
    ap.add_argument("--sizes", default="512x288,640x384,640x640", help="inference sizes WxH (multiples of 32), comma separated")
    ap.add_argument("--frames", type=int, default=400, help="measured frames per test (>=300 recommended); 0 = run until Q (live test only)")
    ap.add_argument("--warmup-frames", type=int, default=100, help="live frames processed (not counted) before measuring")
    ap.add_argument("--tests", default="minimal,ceiling,live,liveceil", help="any of: minimal, ceiling, live, liveceil")
    ap.add_argument("--camera-index", type=int, default=None, help="force an OpenCV camera index (default: auto-detect the INTEGRATED webcam)")
    ap.add_argument("--camera-size", default="1280x720")
    ap.add_argument("--no-probe", action="store_true", help="skip the capture-mode probe (use DirectShow + MJPG @ 30)")
    ap.add_argument("--no-quality", action="store_true", help="skip the recorded-image detection-quality check")
    ap.add_argument("--list-cameras", action="store_true", help="list cameras and exit (opens nothing)")
    ap.add_argument("--out", default=os.path.join(ROOT, "diagnostics"))
    two = ap.add_argument_group("two-model mode (Model A = custom RAVAN detector, Model B = separate fast detector)")
    two.add_argument("--live", action="store_true", help="live window with both models loaded; ENTER switches Model A <-> B, Q quits")
    two.add_argument("--benchmark", action="store_true", help="measure Model A and Model B independently on the same camera, resolution and durations")
    two.add_argument("--candidates", default="", metavar="A.pt,B.pt:e2e", help="compare extra Model-B candidate weights (paths relative to the project; suffix ':e2e' = NMS-free head) against Model A")
    two.add_argument("--model-b", default="", metavar="FILE", help="Model B weights for this run (default FAST_MODEL_PATH = models/fast_detector/yolo11n_coco.pt)")
    two.add_argument("--model-b-label", default="", metavar="TEXT", help="on-screen name for Model B (only applied when Model B contains Foe/Friendly)")
    two.add_argument("--model-b-classes", choices=["color", "learned"], default="color",
                     help="DETR-family Model B only: 'color' (default) decides Foe vs Friendly by colour after detection, 'learned' uses the network's own class head")
    two.add_argument("--model-b-conf", type=float, default=0.5, metavar="C",
                     help="DETR-family Model B only: lowest confidence it reports (default 0.5, chosen from docs/model_b/data/operating_point_few_foam.json: DETR scores are not calibrated like YOLO "
                          "scores; at 0.25 about 20 %% of rocket-free photos get a false box, at 0.5 about 5 %%, at 0.7 about 1 %%). Model A keeps the configured floor (0.25)")
    two.add_argument("--infer-size", default="640x384", help="network input for BOTH models in two-model mode")
    two.add_argument("--path-prediction", action="store_true", help="--live: draw the predicted path (image-space Kalman filter, +100/+200/+300 ms) of the detected rocket")
    two.add_argument("--speed", action="store_true", help="--live: show the rocket's speed in km/h (lateral; scale from the rocket's real length, --rocket-cm)")
    two.add_argument("--rocket-cm", type=float, default=25.0, help="real length of the rocket in cm, used to convert pixels to km/h (default 25)")
    two.add_argument("--detection-log", default=None, metavar="CSV", help="--live: write one row per frame (time, active model, best detection, predicted path)")
    two.add_argument("--rounds", type=int, default=3, help="--benchmark/--candidates: interleaved A/B rounds")
    two.add_argument("--ceiling-seconds", type=float, default=4.0, help="--benchmark: seconds per back-to-back (ceiling) window")
    two.add_argument("--live-seconds", type=float, default=8.0, help="--benchmark: seconds per live-camera window")
    two.add_argument("--duration", type=float, default=0.0, help="--live: stop automatically after N seconds (0 = until Q)")
    two.add_argument("--auto-switch-every", type=float, default=0.0, help="--live demo/test only: request a switch every N seconds without a key press")
    two.add_argument("--no-window", action="store_true", help="--live: no OpenCV window (use with --snapshot-dir for unattended checks)")
    two.add_argument("--snapshot-dir", default=None, help="--live: save overlay screenshots when a model becomes active")
    args = ap.parse_args(argv)
    if not 0.0 < args.model_b_conf < 1.0:
        ap.error("--model-b-conf must be between 0 and 1 (exclusive)")

    banner("RAVAN detection-only test: camera -> CUDA YOLO -> boxes -> window")
    print(f"Safety check: PASSED - scanned {len(_SCANNED)} source files ({', '.join(_SCANNED)}):")
    print("   no serial / Arduino / servo / GPIO / trigger / tracker / controller code is imported or called.")

    # ---------------------------------------------------------------- cameras (names only; nothing is opened yet)
    try:
        devs = enumerate_devices()
    except CameraSetupError as exc:
        if args.camera_index is None:
            return fail(str(exc), 2)
        devs = []
    print("\nCameras Windows reports (nothing has been opened):")
    for d in devs:
        print(f"   {d.name:<34s} {d.kind:<10s} DirectShow index {d.dshow_index}, MSMF index {d.msmf_index}")
    if args.list_cameras:
        return 0

    # ---------------------------------------------------------------- CUDA / GPU
    rep = probe_cuda("cuda")
    print()
    if not rep.ok(True):
        print("\n".join(rep.lines()))
        return fail("CUDA is not usable on this machine; refusing to run on the CPU.", 1)
    print(f"GPU: {rep.device_name}")
    print(f"CUDA: available (PyTorch {rep.torch_version}, CUDA {rep.torch_cuda}, compute capability {rep.capability[0]}.{rep.capability[1]}, real kernel launch OK)")

    # ---------------------------------------------------------------- the custom model (never substituted)
    base_cfg = dataclasses.replace(C.Config(), warmup_iterations=100)
    model_path = base_cfg.resolved_model_path()
    try:
        cand = md.check_configured_model(model_path, base_cfg.target_class_name)
    except md.ModelNotFoundError as exc:
        return fail(f"the custom RAVAN model is unavailable - NOT substituting another model.\n{exc}", 1)
    print(f"Model: {os.path.basename(model_path)}")
    print(f"   path     : {model_path}")
    print(f"   format   : .{cand.kind}  (PyTorch checkpoint; Ultralytics {cand.version or '?'} {cand.task or 'detect'}, base {cand.base_model or '?'}, trained at imgsz {cand.imgsz or '?'})")
    print(f"   classes  : {cand.names}")
    print(f"   identity : {'SHA-256 matches the RAVAN provenance record (my_model4.pt, source of my_model3_ncnn_model)' if cand.is_known_ravan else 'NOT the recorded RAVAN model (hash differs)'}")
    if not cand.is_known_ravan:
        return fail("the model file is not the recorded custom RAVAN model.", 1)
    if args.live or args.benchmark or args.candidates:
        return run_dual_modes(args, rep)

    # ---------------------------------------------------------------- camera: identify, probe, open
    cw, ch = parse_size(args.camera_size)
    if args.camera_index is not None:
        sel = next((d for d in devs if args.camera_index in (d.dshow_index, d.msmf_index)), CamDevice(name=f"index {args.camera_index}"))
        di = mi = args.camera_index
        print(f"\nCamera chosen by --camera-index {args.camera_index}: {sel.name} [{sel.kind}]")
        if sel.kind in ("external", "virtual"):
            print(f"   WARNING: this is a {sel.kind} camera, not the integrated webcam.")
    else:
        try:
            sel = choose_integrated(devs)
        except CameraSetupError as exc:
            return fail(str(exc), 2)
        di, mi = sel.dshow_index, sel.msmf_index
        print(f"\nIntegrated webcam identified: {sel.name}  (USB VID {sel.vid:04X} PID {sel.pid:04X}, Windows removal policy {sel.removal_policy} = built-in)"
              if sel.vid is not None else f"\nIntegrated webcam identified: {sel.name}")
        print("   Only this camera will be opened (the external LifeCam and the virtual cameras are left alone).")

    modes: List[CamMode] = []
    combos = [("dshow", di, "MJPG", 30), ("dshow", di, "MJPG", 60), ("dshow", di, "YUY2", 30), ("msmf", mi, "MJPG", 30)]
    if args.no_probe:
        combos = combos[:1]
    print("\nProbing capture modes (what the camera REALLY delivers at "
          f"{cw}x{ch}; ~3 s each)...", flush=True)
    for be, idx, fcc, fr in combos:
        if idx is None:
            continue
        m = probe_mode(CamMode(be, idx, fcc, fr), cw, ch, 0.8 if args.no_probe else 3.0)
        modes.append(m)
        if m.error:
            print(f"   {be:5s} {fcc} request {fr:2d} FPS: FAILED ({m.error})")
        else:
            dark = "  [VERY DARK frames]" if m.brightness < 15 else ""
            print(f"   {be:5s} {fcc} request {fr:2d} FPS: {m.width}x{m.height}  delivers {m.fps_measured:5.1f} FPS  (driver reports {m.driver_fps:.0f}, read() {m.read_ms:.1f} ms, brightness {m.brightness:.0f}/255){dark}")
    good = [m for m in modes if not m.error and m.width and m.fps_measured > 0]
    if not good:
        print("\nAvailable OpenCV camera indices (DirectShow): " + (", ".join(f"{d.dshow_index}={d.name}" for d in devs) or "none found"))
        return fail("the integrated webcam could not be opened or delivered no frames (is another program using it? Windows camera privacy setting for desktop apps?).", 2)
    best = max(good, key=lambda m: (round(m.fps_measured / 3), m.width == cw and m.height == ch, m.fourcc == "MJPG"))
    print(f"-> using {best.backend} {best.fourcc} request {best.fps_req} FPS ({best.fps_measured:.1f} FPS delivered)")

    cam_conf = cam_cfg(best, cw, ch)
    src = CvCameraSource(cam_conf)
    try:
        src.open()
    except CameraError as exc:
        return fail(f"cannot open the camera: {exc}", 2)
    cam = CameraCapture(src, reconnect=False, stall_timeout_s=3.0)
    cam.start()
    stop = threading.Event()
    frame_shape = (src.height, src.width)
    print(f"\nCamera: {sel.name}")
    print(f"Resolution: {src.width}x{src.height}   (backend {best.backend}, {best.fourcc}, newest-frame capture thread, buffer size 1)")

    results: List[Dict[str, Any]] = []
    all_tests: List[TestResult] = []
    exit_code = 0
    try:
        time.sleep(0.5)
        banner("Camera capture alone (no inference)")
        cap = measure_capture_fps(cam, 5.0)
        print(f"Camera FPS: {cap['avg']:.1f} average, {cap['low1']:.1f} 1% low, {cap['min']:.1f} minimum   "
              f"(capture thread; stale frames never queue)")
        wanted = [t.strip() for t in args.tests.split(",") if t.strip()]
        for size in args.sizes.split(","):
            if stop.is_set():
                break
            w, h = parse_size(size)
            cfg = dataclasses.replace(base_cfg, inference_width=w, inference_height=h)
            banner(f"Inference size {w}x{h}")
            try:
                engine = GPUInference(cfg)
            except (CudaUnavailableError, InferenceError) as exc:
                return fail(f"model/GPU initialisation failed: {exc}", 1)
            print("Warming up GPU...", flush=True)
            engine.warmup(frame_shape, iterations=100)
            info = engine.info()                              # AFTER warm-up: the CUDA graph is captured during warm-up
            dev = info["model_device"]
            if not dev.startswith("cuda"):
                engine.close()
                return fail(f"the model is on '{dev}', NOT on the GPU. Refusing to continue.", 1)
            print(f"Inference device: {dev}   Precision: {'FP16' if info['model_dtype'] == 'float16' else info['model_dtype']}   "
                  f"Network input: {info['network_input']}   Backend: {info['backend']}")
            quality = None if args.no_quality else quality_on_recorded_images(cfg, engine)
            if quality:
                print("Detection quality on the labelled project images (Foe, conf >= 0.5): "
                      + "; ".join(f"{k.split('_')[0]} AP50 {quality[k + '_AP50']:.3f} recall {quality[k + '_recall']:.2f} "
                                  f"precision {quality[k + '_precision']:.2f} (n={int(quality[k + '_n'])})"
                                  for k in ("train", "heldout") if f"{k}_AP50" in quality))
            print("Benchmark starting...", flush=True)
            row: Dict[str, Any] = {"size": f"{w}x{h}", "quality": quality, "tests": {}}
            for t in wanted:
                if stop.is_set():
                    break
                if t == "minimal":
                    print("\nTEST 2 - minimal overhead: camera -> inference -> detections (no drawing, no window)", flush=True)
                    r = run_stream_test(engine, cam, "minimal", f"{w}x{h}", args.warmup_frames, args.frames, False, stop)
                elif t == "ceiling":
                    print("\nINFERENCE CEILING - same live frame inferred back-to-back (not camera-limited)", flush=True)
                    r = run_ceiling(engine, cam, f"{w}x{h}")
                elif t == "live":
                    print("\nTEST 1 - live display: camera -> inference -> boxes -> OpenCV window  (press Q in the window to stop)", flush=True)
                    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                    r = run_stream_test(engine, cam, "live", f"{w}x{h}", args.warmup_frames, args.frames, True, stop)
                elif t == "liveceil":
                    print("\nDISPLAY CEILING - inference + boxes + imshow back-to-back on one held frame (not camera-limited)", flush=True)
                    r = run_live_ceiling(engine, cam, f"{w}x{h}", stop)
                else:
                    continue
                row["tests"][t] = dataclasses.asdict(r)
                all_tests.append(r)
                if r.frames:
                    cam_note = ""
                    if r.camera_fps and r.camera_fps < 26:
                        cam_note = f"   [CAMERA delivered only {r.camera_fps:.1f} FPS during this test - FPS is camera-limited]"
                    elif r.camera_fps:
                        cam_note = f"   (camera {r.camera_fps:.1f} FPS)"
                    print(f"  -> {t}: {r.fps.get('avg', 0):.1f} FPS (1% low {r.fps.get('low1', 0):.1f}), inference {r.infer_ms['mean']:.2f} ms "
                          f"(min {r.infer_ms['min']:.2f}, max {r.infer_ms['max']:.2f}), frames {r.frames}{cam_note}", flush=True)
            if "live" in wanted or "liveceil" in wanted:
                try:
                    cv2.destroyWindow(WINDOW)
                    cv2.waitKey(1)
                except cv2.error:
                    pass
            results.append(row)
            engine.close()
            if stop.is_set():
                print("\nStopped by the user (Q).")
                break
        if all_tests:
            print_report(sel.name, src, best, cap, results, rep, cam_conf)
            save_json(args.out, sel, src, best, cap, results, rep)
    except CameraError as exc:
        print(f"\nCamera error during the test: {exc}")
        exit_code = 2
    except InferenceError as exc:
        print(f"\nInference error during the test: {exc}")
        exit_code = 1
    except KeyboardInterrupt:
        print("\nInterrupted (Ctrl+C).")
    finally:
        cam.stop()
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except cv2.error:
            pass
        bad = loaded_forbidden_modules()
        print("\nCleanup: webcam released, windows closed, CUDA model released.")
        print("Safety re-check at exit: forbidden modules loaded during this run: " + (", ".join(bad) if bad else "none (no serial/servo/GPIO/trigger code was ever loaded)"))
        if bad:
            exit_code = exit_code or 3
    return exit_code


def print_report(cam_name: str, src: CvCameraSource, mode: CamMode, cap: Dict[str, float], rows: List[Dict[str, Any]], rep: Any, cam_conf: C.Config) -> None:
    banner("RESULTS")
    print(f"Camera: {cam_name}   {src.width}x{src.height}   {mode.backend} {mode.fourcc}   delivers {cap['avg']:.1f} FPS (1% low {cap['low1']:.1f})")
    print(f"GPU: {rep.device_name}   Precision: FP16   Model: ravan_model.pt (custom, Foe/Friendly)\n")
    hdr = (f"{'input':>9s} | {'ceiling FPS':>11s} {'infer ms avg/min/max':>22s} | {'TEST2 FPS':>9s} {'cam':>5s} {'1%low':>6s} {'pipe ms':>7s} | "
           f"{'TEST1 FPS':>9s} {'cam':>5s} {'1%low':>6s} {'ui ms':>6s} | {'disp.ceil FPS':>13s} | {'AP50 train/held':>16s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        t = r["tests"]
        c, m, lv, lc = t.get("ceiling"), t.get("minimal"), t.get("live"), t.get("liveceil")
        q = r.get("quality") or {}
        qs = f"{q.get('train_AP50', float('nan')):.2f}/{q.get('heldout_AP50', float('nan')):.2f}" if q else "-"
        cs = f"{c['fps']['avg']:11.1f} {c['infer_ms']['mean']:7.2f}/{c['infer_ms']['min']:5.2f}/{c['infer_ms']['max']:6.2f}   " if c else f"{'-':>11s} {'-':>22s}"
        ms = (f"{m['fps']['avg']:9.1f} {m['camera_fps']:5.1f} {m['fps']['low1']:6.1f} {m['e2e_ms']['mean']:7.2f}" if m and m["frames"]
              else f"{'-':>9s} {'-':>5s} {'-':>6s} {'-':>7s}")
        ls = (f"{lv['fps']['avg']:9.1f} {lv['camera_fps']:5.1f} {lv['fps']['low1']:6.1f} {lv['draw_ms'] + lv['show_ms'] + lv['wait_ms']:6.2f}" if lv and lv["frames"]
              else f"{'-':>9s} {'-':>5s} {'-':>6s} {'-':>6s}")
        ds = f"{lc['fps']['avg']:13.1f}" if lc and lc["frames"] > 3 else f"{'-':>13s}"
        print(f"{r['size']:>9s} | {cs}| {ms} | {ls} | {ds} | {qs:>16s}")
    print("cam = the camera's own delivery rate DURING that test; ui ms = draw + imshow + waitKey per frame; disp.ceil = inference + boxes + imshow, not camera-limited")
    prim = next((r for r in rows if r["size"] == "640x384"), rows[0])
    t = prim["tests"]
    base = t.get("minimal") or t.get("live") or t.get("ceiling")
    print("\n========================================")
    print(f"Summary for inference size {prim['size']}")
    print(f"Camera FPS: {cap['avg']:.1f}")
    if "ceiling" in t:
        print(f"Inference FPS: {t['ceiling']['fps']['avg']:.1f} (back-to-back ceiling)   |   in the live camera pipeline: "
              f"{base['fps']['avg']:.1f} (camera-limited)" if base and base['frames'] else f"Inference FPS: {t['ceiling']['fps']['avg']:.1f}")
    elif base:
        print(f"Inference FPS: {base['fps']['avg']:.1f}")
    if base and base["frames"]:
        print(f"Average inference latency: {base['infer_ms']['mean']:.2f} ms")
        print(f"Average total pipeline latency: {base['e2e_ms']['mean']:.2f} ms (capture -> detections"
              f"{', + display' if base['label'] == 'live' else ''})")
    print(f"Inference resolution: {prim['size']}")
    print(f"Camera resolution: {src.width}x{src.height}")
    print(f"GPU: {rep.device_name}")
    print("Precision: FP16")
    print("========================================")


def save_json(out_dir: str, sel: CamDevice, src: CvCameraSource, mode: CamMode, cap: Dict[str, float], rows: List[Dict[str, Any]], rep: Any) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"detection_test_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"camera": {"name": sel.name, "kind": sel.kind, "mode": dataclasses.asdict(mode), "width": src.width, "height": src.height, "capture": cap},
                   "gpu": rep.device_name, "rows": rows}, fh, indent=2, default=lambda o: None if (isinstance(o, float) and o != o) else str(o))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    with high_resolution_timer():
        code = main()
    sys.exit(code)
