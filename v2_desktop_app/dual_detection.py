"""Two-model detection-only application: Camera -> latest-frame buffer -> ACTIVE detector -> detections -> overlay/window, and its benchmark.

    python detection_test.py --live                   # window; ENTER switches Model A <-> Model B, Q quits
    python detection_test.py --benchmark              # measures both models on the same camera, resolution and durations

One camera pipeline feeds whichever model is active: a capture thread keeps only the NEWEST frame (older frames are overwritten, never queued) and the
loop below picks it up. A model switch only changes ``ModelManager.active`` between two frames; the camera, the capture thread and every GPU buffer keep
running. No Arduino, no serial, no servo, no GPIO, no trigger, no tracking: this module only reads frames and draws boxes.
"""
from __future__ import annotations

import collections
import json
import os
import statistics
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from camera import CameraCapture, CameraError
from detectors import Detector, DetectorState, FrameResult, LoadReport, ModelManager, vram_snapshot
from hotkeys import HotKeys
from measure import fps_from_intervals, stats
from monitors import CpuMonitor, GpuMonitor

WINDOW = "RAVAN detection - two models (ENTER = switch model, Q = quit)"
MODEL_COLOR = {"A": (0, 215, 255), "B": (255, 170, 40)}        # BGR: A yellow, B blue-orange
FOE_COLOR, FRIENDLY_COLOR = (60, 60, 240), (80, 200, 80)
STATUS_SECONDS = 1.6


# --------------------------------------------------------------------------- overlay (lightweight: a few rectangles and text calls)
def class_color(name: str) -> Tuple[int, int, int]:
    low = name.lower()
    if low == "foe":
        return FOE_COLOR
    if low in ("friendly", "friend"):
        return FRIENDLY_COLOR
    h = zlib.crc32(name.encode())
    return (80 + h % 150, 80 + (h >> 8) % 150, 80 + (h >> 16) % 150)


def _text(img: np.ndarray, s: str, org: Tuple[int, int], scale: float, color: Tuple[int, int, int], thick: int = 2) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, res: FrameResult, det: Detector, fps: float, latency_ms: float, status: Optional[str]) -> None:
    for d in res.detections:
        col = class_color(d.class_name)
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, col, 2)
        _text(frame, f"{d.class_name} {d.confidence:.2f}", (p1[0], max(p1[1] - 6, 16)), 0.55, col)
    mcol = MODEL_COLOR.get(det.key, (255, 255, 255))
    lines = [(f"MODEL: {det.label}", mcol, 0.85), (f"FPS: {fps:.1f}", (255, 255, 255), 0.7), (f"Latency: {latency_ms:.1f} ms", (255, 255, 255), 0.7),
             (f"Detections: {len(res)}", (255, 255, 255), 0.7)]
    if not det.ravan_compatible:
        lines.append(("GENERIC classes - no Foe/Friendly", (0, 140, 255), 0.55))
    cv2.rectangle(frame, (0, 0), (360, 14 + 28 * len(lines)), (20, 20, 20), -1)
    for i, (s, col, sc) in enumerate(lines):
        _text(frame, s, (10, 28 + 28 * i), sc, col)
    if status:
        h, w = frame.shape[:2]
        (tw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        x = max((w - tw) // 2, 8)
        cv2.rectangle(frame, (x - 12, 44), (x + tw + 12, 96), (20, 20, 20), -1)
        _text(frame, status, (x, 82), 1.0, mcol, 3)
    _text(frame, "ENTER = switch model   Q = quit", (10, frame.shape[0] - 12), 0.5, (200, 200, 200), 1)


class RollingRate:
    def __init__(self, window_s: float = 1.0) -> None:
        self.window_s = window_s
        self.t: collections.deque = collections.deque()

    def tick(self, now: float) -> None:
        self.t.append(now)
        while self.t and now - self.t[0] > self.window_s:
            self.t.popleft()

    def fps(self) -> float:
        return (len(self.t) - 1) / (self.t[-1] - self.t[0]) if len(self.t) >= 2 and self.t[-1] > self.t[0] else 0.0

    def reset(self) -> None:
        self.t.clear()


# --------------------------------------------------------------------------- the live application
@dataclass
class LiveSummary:
    frames: int = 0
    duration_s: float = 0.0
    per_model: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    switches: List[Dict[str, Any]] = field(default_factory=list)
    snapshots: List[str] = field(default_factory=list)
    quit_reason: str = ""


def run_live(manager: ModelManager, cam: CameraCapture, hotkeys: HotKeys, *, show: bool = True, duration_s: float = 0.0,
             auto_switch_every: float = 0.0, snapshot_dir: Optional[str] = None, say: Callable[[str], None] = print,
             stop: Optional[threading.Event] = None, predictors: Optional[Dict[str, Any]] = None, det_log: Optional[str] = None,
             draw_paths: bool = True, show_speed: bool = False) -> LiveSummary:
    """The application loop. Keys are polled without blocking; a switch request is applied between two frames, never during an inference.
    ``predictors``: model key -> path_prediction.PathPredictor (image-space path prediction drawn on the view; reset on every model switch because
    the two models' confidence scales differ). ``det_log``: CSV path, one row per processed frame (time, model, detections, prediction).
    ``draw_paths``: draw the predicted path; ``show_speed``: large km/h read-out (needs predictors created with rocket_cm).
    The webcam repeats each real image (about 3 copies in room light, many more in dim light; measured, see scripts/model_b/video_frames.py): the
    predictors are only updated on NEW images, with their real capture times, so a repeated image is never read as "the rocket stopped"."""
    stop = stop or threading.Event()
    log_fh = log_w = None
    if det_log:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(det_log)), exist_ok=True)
        log_fh = open(det_log, "w", newline="")
        log_w = csv.writer(log_fh)
        log_w.writerow(["t_s", "seq", "model", "latency_ms", "n_dets", "best_class", "best_conf", "x1", "y1", "x2", "y2",
                        "path_status", "path_x", "path_y", "path_vx", "path_vy", "speed_kmh", "new_image"])
    prev_thumb: Optional[np.ndarray] = None
    last_pred: Optional[Any] = None
    speed_hist: collections.deque = collections.deque()
    summary = LiveSummary()
    rate = RollingRate(1.0)
    lat_roll: collections.deque = collections.deque(maxlen=30)
    status: Tuple[str, float] = ("", 0.0)
    last = (cam.slot.peek() or (0,))[0]
    t_start = time.perf_counter()
    next_auto = t_start + auto_switch_every if auto_switch_every > 0 else float("inf")
    since_switch = 0
    saved: set = set()
    acc: Dict[str, Dict[str, Any]] = {d.key: {"label": d.label, "frames": 0, "lat": [], "t": 0.0} for d in manager.detectors}
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
    t_prev = t_start
    try:
        while not stop.is_set():
            now = time.perf_counter()
            if duration_s > 0 and now - t_start >= duration_s:
                summary.quit_reason = "duration reached"
                break
            item = cam.slot.get(last, timeout=0.5)                   # blocks only for the camera, never on a key or a model
            if item is None:
                if cam.frame_age() > 3.0:
                    raise CameraError("camera stopped delivering frames")
                _handle_keys(hotkeys.poll(cv2.waitKey(1) if show else -1), manager, stop)
                continue
            seq, pkt = item
            last = seq
            ev = manager.apply_pending()                             # frame boundary: the previous inference has finished
            if ev is not None:
                status = (ev.message, time.perf_counter() + STATUS_SECONDS)
                say(f"  [{time.perf_counter() - t_start:6.1f}s] {ev.message}   (flip took {ev.apply_us:.0f} us)")
                if ev.switched:
                    lat_roll.clear()                                 # latency is model-specific; the FPS of the (continuous) camera loop is not
                    for p in (predictors or {}).values():
                        p.reset()
                    last_pred = None
                    speed_hist.clear()
                    since_switch = 0
                    summary.switches.append({"t": time.perf_counter() - t_start, "to": ev.to_key, "apply_us": ev.apply_us})
            det = manager.active
            res = det.detect(pkt.frame, seq)
            t_done = time.perf_counter()
            rate.tick(t_done)
            lat_roll.append(res.latency_ms)
            since_switch += 1
            a = acc[det.key]
            a["frames"] += 1
            a["lat"].append(res.latency_ms)
            a["t"] += t_done - t_prev
            t_prev = t_done
            summary.frames += 1
            msg = status[0] if t_done < status[1] else None
            pred = None
            new_image = True
            if predictors and det.key in predictors:
                from path_prediction import draw_path, draw_speed_panel
                thumb = cv2.resize(pkt.frame, (64, 36), interpolation=cv2.INTER_AREA)
                new_image = prev_thumb is None or not np.array_equal(thumb, prev_thumb)
                prev_thumb = thumb
                if new_image or last_pred is None:
                    last_pred = predictors[det.key].update(res.detections, pkt.t_capture)
                pred = last_pred
                if pred is not None and pred.speed_kmh is not None and pred.status == "tracking":
                    speed_hist.append((pkt.t_capture, pred.speed_kmh))
                while speed_hist and pkt.t_capture - speed_hist[0][0] > 3.0:
                    speed_hist.popleft()
            draw_overlay(pkt.frame, res, det, rate.fps(), float(np.mean(lat_roll)), msg)
            if pred is not None:
                if draw_paths:
                    draw_path(pkt.frame, pred)
                if show_speed:
                    draw_speed_panel(pkt.frame, pred, max(v for _, v in speed_hist) if speed_hist else None)
            if log_w is not None:
                bd = max(res.detections, key=lambda d: d.confidence) if res.detections else None
                log_w.writerow([f"{pkt.t_capture - t_start:.4f}", seq, det.key, f"{res.latency_ms:.3f}", len(res.detections),
                                bd.class_name if bd else "", f"{bd.confidence:.3f}" if bd else "",
                                *([f"{v:.1f}" for v in (bd.x1, bd.y1, bd.x2, bd.y2)] if bd else ["", "", "", ""]),
                                pred.status if pred else "", *([f"{pred.position[0]:.1f}", f"{pred.position[1]:.1f}", f"{pred.velocity[0]:.1f}",
                                                                 f"{pred.velocity[1]:.1f}"] if pred and pred.status != "idle" else ["", "", "", ""]),
                                f"{pred.speed_kmh:.2f}" if pred is not None and pred.speed_kmh is not None else "", int(new_image)])
            if snapshot_dir and (since_switch in (1, 60)) and (det.key, since_switch) not in saved:
                saved.add((det.key, since_switch))
                path = os.path.join(snapshot_dir, f"overlay_model_{det.key}_{'switch_message' if since_switch == 1 else 'steady'}.png")
                cv2.imwrite(path, pkt.frame)
                summary.snapshots.append(path)
            if auto_switch_every > 0 and t_done >= next_auto:        # unattended demo only: requests a switch like a key press would
                manager.request_switch()
                next_auto = t_done + auto_switch_every
            cv = -1
            if show:
                cv2.imshow(WINDOW, pkt.frame)
                cv = cv2.waitKey(1)
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        summary.quit_reason = "window closed"
                        break
                except cv2.error:
                    summary.quit_reason = "window closed"
                    break
            if _handle_keys(hotkeys.poll(cv), manager, stop):
                summary.quit_reason = "quit key"
                break
    finally:
        if log_fh is not None:
            log_fh.close()
        if show:
            try:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
            except cv2.error:
                pass
    summary.duration_s = time.perf_counter() - t_start
    for k, a in acc.items():
        summary.per_model[k] = {"label": a["label"], "frames": a["frames"], "seconds": a["t"],
                                "fps": a["frames"] / a["t"] if a["t"] > 0 else 0.0, "latency_ms": stats(a["lat"])}
    return summary


def _handle_keys(events: List[str], manager: ModelManager, stop: threading.Event) -> bool:
    quit_now = False
    for ev in events:
        if ev == "switch":
            manager.request_switch()
        elif ev == "quit":
            stop.set()
            quit_now = True
    return quit_now


# --------------------------------------------------------------------------- benchmark building blocks
def capture_frames(cam: CameraCapture, n: int, timeout_s: float = 30.0) -> List[np.ndarray]:
    """n DISTINCT real camera frames (copies), so every model sees identical input in the ceiling test."""
    out: List[np.ndarray] = []
    last = (cam.slot.peek() or (0,))[0]
    t_end = time.perf_counter() + timeout_s
    while len(out) < n and time.perf_counter() < t_end:
        item = cam.slot.get(last, timeout=1.0)
        if item is None:
            continue
        last = item[0]
        out.append(item[1].frame.copy())
    if len(out) < n:
        raise CameraError(f"only {len(out)} of {n} frames could be captured")
    return out


def ensure_active(manager: ModelManager, key: str) -> None:
    """Make ``key`` the active model through the SAME request/apply path a key press uses."""
    for _ in range(len(manager.detectors)):
        if manager.active.key == key:
            return
        manager.request_switch()
        manager.apply_pending()
    if manager.active.key != key:
        raise RuntimeError(f"could not activate model {key}")


def ceiling_window(det: Detector, frames: List[np.ndarray], seconds: float) -> Dict[str, Any]:
    """Raw detector speed: real camera frames pushed through the detector back-to-back (NOT limited by the camera)."""
    for f in frames[:20]:
        det.detect(f)
    cpu, gpu = CpuMonitor(4.0), GpuMonitor(5.0)
    cpu.start()
    gpu.start()
    lat: List[float] = []
    pre: List[float] = []
    fwd: List[float] = []
    post: List[float] = []
    done: List[float] = []
    n_det = 0
    t_end = time.perf_counter() + seconds
    i = 0
    while time.perf_counter() < t_end:
        r = det.detect(frames[i % len(frames)], i)
        done.append(time.perf_counter())
        lat.append(r.latency_ms)
        pre.append(r.timing.preprocess_ms)
        fwd.append(r.timing.gpu_infer_ms)
        post.append(r.timing.postprocess_ms)
        n_det += len(r)
        i += 1
    cpu.stop()
    gpu.stop()
    return {"done": done, "lat": lat, "pre": pre, "fwd": fwd, "post": post, "detections": n_det,
            "gpu_util": gpu.util.mean, "gpu_clock": gpu.clock.mean, "gpu_power": gpu.power.mean, "cpu_proc": cpu.proc.mean}


def live_window(manager: ModelManager, cam: CameraCapture, seconds: float, warm_frames: int = 15) -> Dict[str, Any]:
    """The real pipeline for ``seconds``: newest camera frame -> active detector -> result. No drawing, no window."""
    last = (cam.slot.peek() or (0,))[0]
    done: List[float] = []
    lat: List[float] = []
    e2e: List[float] = []
    age: List[float] = []
    skipped = 0
    n = 0
    seq_first = seq_last = None
    t_first = t_last = 0.0
    idle = 0.0
    t_prev = time.perf_counter()
    cpu, gpu = CpuMonitor(4.0), GpuMonitor(5.0)
    started = False
    t_end = float("inf")
    while time.perf_counter() < t_end:
        item = cam.slot.get(last, timeout=1.0)
        if item is None:
            if cam.frame_age() > 3.0:
                raise CameraError("camera stopped delivering frames")
            continue
        seq, pkt = item
        t_pick = time.perf_counter()
        sk = (seq - last - 1) if last else 0
        last = seq
        manager.apply_pending()
        r = manager.active.detect(pkt.frame, seq)
        t_done = time.perf_counter()
        n += 1
        if n == warm_frames:
            started = True
            cpu.start()
            gpu.start()
            t_end = t_done + seconds
            t_prev = t_done
        elif n > warm_frames:
            if seq_first is None:
                seq_first, t_first = seq, pkt.t_capture
            seq_last, t_last = seq, pkt.t_capture
            done.append(t_done)
            lat.append(r.latency_ms)
            e2e.append((t_done - pkt.t_capture) * 1000.0)
            age.append((t_pick - pkt.t_capture) * 1000.0)
            skipped += sk
            idle += max(t_pick - t_prev, 0.0)
        t_prev = t_done
    if started:
        cpu.stop()
        gpu.stop()
    cam_fps = (seq_last - seq_first) / (t_last - t_first) if seq_first is not None and seq_last is not None and t_last > t_first else 0.0
    return {"done": done, "lat": lat, "e2e": e2e, "age": age, "skipped": skipped, "camera_fps": cam_fps,
            "idle_fraction": idle / max(done[-1] - done[0], 1e-9) if len(done) > 1 else 0.0,
            "gpu_util": gpu.util.mean if started else float("nan"), "gpu_clock": gpu.clock.mean if started else float("nan"),
            "gpu_power": gpu.power.mean if started else float("nan"), "cpu_proc": cpu.proc.mean if started else float("nan")}


def pool(windows: List[Dict[str, Any]], keys: Tuple[str, ...]) -> Dict[str, Any]:
    """Merge interleaved windows of one model: samples are pooled, FPS = total frames / total busy time of the windows."""
    out: Dict[str, Any] = {k: [x for w in windows for x in w[k]] for k in keys}
    frames = sum(max(len(w["done"]) - 1, 0) for w in windows)
    secs = sum(w["done"][-1] - w["done"][0] for w in windows if len(w["done"]) > 1)
    out["fps_avg"] = frames / secs if secs > 0 else 0.0
    low = [fps_from_intervals(w["done"])["low1"] for w in windows if len(w["done"]) > 3]
    out["fps_low1"] = float(np.mean(low)) if low else 0.0
    out["frames"] = frames
    out["seconds"] = secs
    for extra in ("gpu_util", "gpu_clock", "gpu_power", "cpu_proc", "camera_fps", "idle_fraction"):
        vals = [w[extra] for w in windows if extra in w and w[extra] == w[extra]]
        out[extra] = float(np.mean(vals)) if vals else float("nan")
    out["skipped"] = sum(w.get("skipped", 0) for w in windows)
    out["window_fps"] = [round(fps_from_intervals(w["done"])["avg"], 1) for w in windows]
    out["window_cam_fps"] = [round(w.get("camera_fps", 0.0), 1) for w in windows]
    return out


def switch_test(manager: ModelManager, cam: CameraCapture, seconds: float = 12.0, every_s: float = 0.4) -> Dict[str, Any]:
    """Requests a switch every ``every_s`` from ANOTHER thread (like a key handler) while frames flow, and measures what it costs."""
    try:
        import psutil
        proc: Any = psutil.Process()
        io0 = proc.io_counters().read_bytes
    except Exception:
        proc, io0 = None, 0
    stop = threading.Event()
    requested = [0]

    def requester() -> None:
        rng = np.random.default_rng(3)
        while not stop.wait(every_s * (0.7 + 0.6 * rng.random())):
            manager.request_switch()
            requested[0] += 1

    th = threading.Thread(target=requester, name="switch-requester", daemon=True)
    last = (cam.slot.peek() or (0,))[0]
    frames: List[Tuple[str, float, float, bool]] = []                # (model key, latency ms, t_done, first-frame-after-switch)
    events: List[float] = []
    engines_before = {d.key: id(d.engine) for d in manager.detectors}
    after_switch = False
    t_end = time.perf_counter() + seconds
    th.start()
    try:
        while time.perf_counter() < t_end:
            item = cam.slot.get(last, timeout=1.0)
            if item is None:
                continue
            seq, pkt = item
            last = seq
            ev = manager.apply_pending()
            if ev is not None and ev.switched:
                events.append(ev.apply_us)
                after_switch = True
            r = manager.active.detect(pkt.frame, seq)
            frames.append((r.model_key, r.latency_ms, time.perf_counter(), after_switch))
            after_switch = False
    finally:
        stop.set()
        th.join(2.0)
    io1 = proc.io_counters().read_bytes if proc is not None else 0
    # latency of the first 3 frames after each switch vs the steady state of the same model
    first_idx = [i for i, f in enumerate(frames) if f[3]]
    steady = {k: [f[1] for j, f in enumerate(frames) if f[0] == k and not any(0 <= j - i < 3 for i in first_idx)] for k in {f[0] for f in frames}}
    post = []
    for i in first_idx:
        for j in range(i, min(i + 3, len(frames))):
            post.append(frames[j][1] - statistics.median(steady.get(frames[j][0]) or [frames[j][1]]))
    gaps = np.diff([f[2] for f in frames]) * 1000.0
    gap_at_switch = [float(gaps[i - 1]) for i in first_idx if 0 < i <= len(gaps)]
    return {"switches_requested": requested[0], "switches_applied": len(events), "apply_us": stats(events),
            "extra_latency_first3_ms": stats(post), "frame_gap_at_switch_ms": stats(gap_at_switch), "frame_gap_all_ms": stats(list(gaps)),
            "frames": len(frames), "engines_unchanged": engines_before == {d.key: id(d.engine) for d in manager.detectors},
            "disk_read_bytes_during_test": int(io1 - io0) if proc is not None else None}




def _er() -> Any:
    """scripts/eval_resolution.py (labelled-image loader + metrics shared with the resolution study); scripts/ is not a package."""
    scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import eval_resolution as ER
    return ER

# --------------------------------------------------------------------------- do the models detect the RAVAN targets?
def label_coverage(det: Detector, data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], conf: float = 0.25, iou_thr: float = 0.5) -> Dict[str, Any]:
    """For every labelled Foe box: is it covered (IoU >= 0.5) by ANY detection >= conf, whatever class that detection has? A generic model can score
    here without knowing what a 'Foe' is, so this is evidence about the OVERLAP of its boxes with the targets, never about class correctness."""
    ER = _er()
    assert det.engine is not None
    n_gt = covered = extra = 0
    classes: collections.Counter = collections.Counter()
    for frame, gt, gcls in data:
        dets, _ = det.engine.infer(frame)
        m = dets.conf >= conf
        boxes, cls = dets.xyxy[m], dets.cls[m]
        g = gt[gcls == 0]
        n_gt += len(g)
        if len(g) and len(boxes):
            ious = ER.iou_matrix(boxes, g)
            hit_g = (ious >= iou_thr).any(axis=0)
            covered += int(hit_g.sum())
            for bi in np.where((ious >= iou_thr).any(axis=1))[0]:
                classes[det.names.get(int(cls[bi]), str(int(cls[bi])))] += 1
            extra += int((~(ious >= iou_thr).any(axis=1)).sum())
        else:
            extra += len(boxes)
    return {"foe_boxes": n_gt, "covered_by_any_class": covered, "coverage": covered / max(n_gt, 1), "other_boxes_per_image": extra / max(len(data), 1),
            "classes_on_covered_boxes": dict(classes.most_common(5)), "confidence_floor": conf}


def quality_report(manager: ModelManager, datasets: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    ER = _er()
    out: Dict[str, Dict[str, Any]] = {}
    for d in manager.detectors:
        if d.engine is None:
            continue
        out[d.key] = {}
        for tag, path in datasets.items():
            if not os.path.exists(path):
                continue
            data = ER.load_dataset(path)
            row: Dict[str, Any] = {"images": len(data), "coverage": label_coverage(d, data)}
            if d.ravan_compatible:                                    # class 0 = Foe is only meaningful for a model that has the RAVAN classes
                m = ER.evaluate(d.engine, data, 0)
                row["foe"] = {"AP50": m["AP50"], "recall@0.5": m["recall@op"], "precision@0.5": m["precision@op"], "FP_per_image": m["FP_per_image"]}
            out[d.key][tag] = row
    return out


# --------------------------------------------------------------------------- orchestration + report
def model_facts(manager: ModelManager) -> List[Dict[str, Any]]:
    return [d.describe() for d in manager.detectors]


def print_model_facts(manager: ModelManager, rep: LoadReport, say: Callable[[str], None] = print) -> None:
    for d in manager.detectors:
        f = d.describe()
        say(f"\n  MODEL {d.key}: {d.label}   [{f['state']}]")
        say(f"    path        : {d.source_path}")
        if f["state"] != "ready":
            say(f"    NOT LOADED  : {f.get('unavailable_reason') or d.load_error or 'deferred (see VRAM guard)'}")
            continue
        say(f"    format      : {f.get('format', '?')}   file {f.get('file_mb', '?')} MB   SHA-256 {str(f.get('sha256', ''))[:16]}...")
        say(f"    classes     : {f['classes']}")
        say(f"    RAVAN target: {f['target_class']}   identity: {f.get('identity', '')}")
        say(f"    input       : {f['network_input']}   (trained at {f.get('trained_imgsz') or f.get('trained_imgsz_meta') or '?'})")
        say(f"    device/dtype: {f['model_device']} / {f['model_dtype']}   FP16 in use: {f['dtype'] == 'float16'}   parameters {f['parameters']:,}")
        say(f"    backend     : {f['backend']}" + (f"   head: {f['head_layout']}" if 'head_layout' in f else ""))
    s0 = rep.vram_start
    say(f"\n  GPU memory (device-wide, driver view): start {s0['device_used_mb']:.0f} MiB used of {s0['device_total_mb']:.0f} MiB")
    prev = s0["device_used_mb"]
    prev_t = s0["torch_reserved_mb"]
    for label, snap in rep.vram.items():
        say(f"    after loading + warming {label:<22s}: device used {snap['device_used_mb']:.0f} MiB (+{snap['device_used_mb'] - prev:.0f}), "
            f"PyTorch reserved {snap['torch_reserved_mb']:.0f} MiB (+{snap['torch_reserved_mb'] - prev_t:.0f}), free {snap['device_free_mb']:.0f} MiB")
        prev, prev_t = snap["device_used_mb"], snap["torch_reserved_mb"]
    for n in rep.notes:
        say(f"    NOTE: {n}")


def run_model_benchmark(manager: ModelManager, cam: CameraCapture, gpu_name: str, rounds: int = 3, ceiling_s: float = 4.0, live_s: float = 8.0,
                        n_frames: int = 90, say: Callable[[str], None] = print) -> Dict[str, Any]:
    """Interleaved A B / B A / A B ... windows on ONE camera, so drift (camera state, thermals, other apps) hits both models equally."""
    keys = [d.key for d in manager.detectors if d.state == DetectorState.READY]
    say(f"\nCapturing {n_frames} real camera frames for the identical-input ceiling test...")
    frames = capture_frames(cam, n_frames)
    ceil: Dict[str, List[Dict[str, Any]]] = {k: [] for k in keys}
    live: Dict[str, List[Dict[str, Any]]] = {k: [] for k in keys}
    for r in range(rounds):
        order = keys if r % 2 == 0 else list(reversed(keys))
        for k in order:
            ensure_active(manager, k)
            det = manager.active
            ceil[k].append(ceiling_window(det, frames, ceiling_s))
            line = f"  round {r + 1}/{rounds}  {det.label:<22s} ceiling {fps_from_intervals(ceil[k][-1]['done'])['avg']:7.1f} FPS"
            if live_s > 0:
                live[k].append(live_window(manager, cam, live_s))
                line += f" | live {fps_from_intervals(live[k][-1]['done'])['avg']:5.1f} FPS (camera {live[k][-1]['camera_fps']:.1f})"
            say(line)
    result: Dict[str, Any] = {"gpu": gpu_name, "rounds": rounds, "ceiling_s": ceiling_s, "live_s": live_s, "frames_for_ceiling": n_frames, "models": {}}
    for k in keys:
        d = manager.by_key(k)
        c = pool(ceil[k], ("lat", "pre", "fwd", "post"))
        lv = pool(live[k], ("lat", "e2e", "age")) if live[k] else None
        result["models"][k] = {"label": d.label, "path": d.source_path, "precision": "FP16" if d.engine and d.engine.dtype == d.engine.torch.float16 else "FP32",
                               "ceiling": {"fps": c["fps_avg"], "fps_low1": c["fps_low1"], "latency_ms": stats(c["lat"]), "pre_ms": float(np.mean(c["pre"])),
                                           "forward_ms": float(np.mean(c["fwd"])), "post_ms": float(np.mean(c["post"])), "frames": c["frames"],
                                           "gpu_util": c["gpu_util"], "gpu_clock": c["gpu_clock"], "gpu_power": c["gpu_power"], "cpu_proc": c["cpu_proc"],
                                           "window_fps": c["window_fps"]},
                               "live": ({"fps": lv["fps_avg"], "fps_low1": lv["fps_low1"], "latency_ms": stats(lv["lat"]), "e2e_ms": stats(lv["e2e"]),
                                         "frame_age_ms": stats(lv["age"]), "camera_fps": lv["camera_fps"], "window_camera_fps": lv["window_cam_fps"],
                                         "stale_dropped": lv["skipped"], "idle_fraction": lv["idle_fraction"], "gpu_util": lv["gpu_util"],
                                         "cpu_proc": lv["cpu_proc"], "frames": lv["frames"], "window_fps": lv["window_fps"]} if lv else None)}
    return result


def print_benchmark(res: Dict[str, Any], say: Callable[[str], None] = print) -> None:
    say("\n" + "=" * 78 + "\nBENCHMARK RESULTS (all values measured on this machine; nothing is theoretical)\n" + "=" * 78)
    for k, m in res["models"].items():
        c, lv = m["ceiling"], m["live"]
        say(f"\nMODEL {k}: {m['label']}   ({os.path.basename(m['path'])})")
        say(f"  FPS: {c['fps']:.1f}        <- detector speed, same {res['frames_for_ceiling']} real camera frames back-to-back, {c['frames']} frames, "
            f"{res['rounds']} interleaved windows")
        say(f"  Latency: {c['latency_ms']['mean']:.2f} ms   (p50 {c['latency_ms']['p50']:.2f}, p99 {c['latency_ms']['p99']:.2f}, max {c['latency_ms']['max']:.2f};  "
            f"pre {c['pre_ms']:.2f} + forward {c['forward_ms']:.2f} + post {c['post_ms']:.2f})")
        say(f"  GPU: {res['gpu']}   Precision: {m['precision']}   (GPU util {c['gpu_util']:.0f}%, {c['gpu_clock']:.0f} MHz, {c['gpu_power']:.0f} W while flat out)")
        if lv:
            flag = "   [CAMERA-LIMITED]" if lv["camera_fps"] < 33 else ""
            say(f"  Live pipeline (webcam -> newest frame -> this model): {lv['fps']:.1f} FPS (1% low {lv['fps_low1']:.1f}), camera delivered "
                f"{lv['camera_fps']:.1f} FPS{flag}")
            say(f"    inference {lv['latency_ms']['mean']:.2f} ms mean, capture->detections {lv['e2e_ms']['mean']:.2f} ms (p99 {lv['e2e_ms']['p99']:.2f}), "
                f"frame age at pick-up {lv['frame_age_ms']['mean']:.2f} ms, stale frames dropped {lv['stale_dropped']}, loop idle {100 * lv['idle_fraction']:.0f}%")
            say(f"    per-window live FPS {lv['window_fps']}   camera FPS in those windows {lv['window_camera_fps']}")
    say("=" * 78)
    ks = list(res["models"])
    if len(ks) == 2:
        a, b = (res["models"][k] for k in ks)
        say(f"Speed ratio (measured): {b['label']} / {a['label']} = {b['ceiling']['fps'] / a['ceiling']['fps']:.2f}x FPS, "
            f"{b['ceiling']['latency_ms']['mean'] / a['ceiling']['latency_ms']['mean']:.2f}x latency  (ceiling test)")


def save_json(path: str, payload: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, default=lambda o: None if o != o else str(o))
    return path


def vram_final() -> Dict[str, float]:
    return vram_snapshot()
