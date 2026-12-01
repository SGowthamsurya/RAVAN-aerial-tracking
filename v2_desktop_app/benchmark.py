"""Benchmark mode (``python main.py --benchmark``).

Runs the REAL pipeline (camera thread, GPU inference, tracker, controller, servo I/O thread) and reports measured numbers.
Nothing here can move a servo: the Arduino is a mock and the source is files unless ``--source camera`` is given explicitly.

Two regimes are measured because they answer different questions:
    unthrottled  - frames are available instantly; the measured FPS is what the machine can SUSTAIN (the true bottleneck)
    paced N FPS  - frames arrive like a real camera; latency here is what you will actually experience
Model loading, CUDA warm-up and graph capture happen before the measurement and are never counted.
"""
from __future__ import annotations

import glob
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from camera import FrameSource, ListSource, letterbox_to
from config import Config, PROJECT_ROOT
from diagnostics import CpuMonitor, GpuMonitor, finite, format_benchmark, save_benchmark, startup_report
from inference import GPUInference
from pipeline import Pipeline, RunOptions

log = logging.getLogger("ravan.benchmark")


def load_benchmark_frames(engine: GPUInference, cfg: Config, max_images: int = 24) -> List[np.ndarray]:
    """Real project images (letterboxed to the camera size) in which the model finds a confident Foe."""
    import cv2
    root = os.path.dirname(PROJECT_ROOT)
    paths = sorted(glob.glob(os.path.join(root, "Model", "Yolo", "Imag", "*.jp*g")))
    if not paths:
        raise RuntimeError(f"no benchmark images found under {root}\\Model\\Yolo\\Imag (use --source <folder|video>)")
    frames: List[np.ndarray] = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        fr = letterbox_to(img, cfg.camera_width, cfg.camera_height)
        dets, _ = engine.infer(fr)
        if np.any((dets.cls == engine.foe_id) & (dets.conf >= 0.6)):
            frames.append(fr)
        if len(frames) >= max_images:
            break
    if not frames:
        raise RuntimeError("the model found no confident Foe in any benchmark image")
    return frames


def _measure(cfg: Config, engine: GPUInference, make_source: Callable[[], FrameSource], title: str, duration: float, paced_fps: float,
             warm_s: float, source_name: str) -> Dict[str, Any]:
    opts = RunOptions(source_factory=make_source, serial="mock", display=False, paced=paced_fps > 0, paced_fps=paced_fps,
                      motion_at_start=True, engine=engine)
    pipe = Pipeline(cfg, opts)
    pipe.setup()
    pipe.start_threads()
    assert pipe.camera is not None and pipe.tracker is not None
    time.sleep(warm_s)                                            # let tracking lock, allocator/caches settle
    pipe.stats.reset()
    cam_frames0 = pipe.camera.frames
    gpu, cpu = GpuMonitor(5.0), CpuMonitor(2.0)
    gpu.start(); cpu.start()
    t0 = time.perf_counter()
    time.sleep(duration)
    t1 = time.perf_counter()
    st = pipe.stats
    serial = pipe.servo.stats() if pipe.servo else None
    cam_frames1 = pipe.camera.frames
    result: Dict[str, Any] = {
        "title": title, "source": source_name, "frames": st.processed, "duration_s": t1 - t0,
        "fps": st.fps_stats(),
        "camera_fps": (cam_frames1 - cam_frames0) / (t1 - t0), "skipped": st.skipped_frames,
        "ms": {k: finite(v.summary()) for k, v in st.ms.items() if len(v)},
        "serial": {"packets_sent": serial.packets_sent, "send_rate_hz": serial.send_rate_hz, "published": serial.commands_published,
                   "dropped": serial.commands_dropped, "publish_to_write_ms": serial.publish_to_write_ms,
                   "ping_rtt_ms": serial.ping_rtt_ms, "mode": "MOCK Arduino (software latency only)"} if serial else {},
        "gpu": finite(gpu.summary()), "cpu": {"proc_mean": cpu.proc.mean, "proc_max": cpu.proc.max, "sys_mean": cpu.system.mean},
        "tracking_state_final": pipe.tracker.state.value, "inference_errors": st.inference_errors,
        "notes": [],
    }
    gpu.stop(); cpu.stop()
    pipe.request_stop("benchmark finished")
    pipe.shutdown()
    return result


def run_benchmark(cfg: Config, duration: float = 15.0, source: Optional[str] = None, paced_fps: float = 30.0,
                  out_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    out_dir = out_dir or os.path.join(PROJECT_ROOT, "diagnostics")
    engine = GPUInference(cfg)
    engine.warmup((cfg.camera_height, cfg.camera_width))
    print(startup_report(cfg, engine))
    results: List[Dict[str, Any]] = []
    factory: Callable[[], FrameSource]
    if source in (None, "synthetic"):
        frames = load_benchmark_frames(engine, cfg)
        name = f"{len(frames)} real project images with a confident Foe (held 40 frames each), {cfg.camera_width}x{cfg.camera_height}"
        factory = lambda: ListSource(frames, fps=0, hold=40)
        scenarios = [("unthrottled (capacity)", 0.0), (f"paced at {paced_fps:g} FPS (camera-like)", paced_fps)]
    else:
        from camera import make_source
        src_path: str = source
        name = src_path
        real_camera = src_path == "camera"
        factory = lambda: make_source(cfg, src_path, realtime=real_camera)
        scenarios = [("source rate" if real_camera else "unthrottled (capacity)", 0.0)]
    for title, fps in scenarios:
        log.info("benchmark: %s for %.0fs", title, duration)
        res = _measure(cfg, engine, factory, f"{title} | inference {cfg.inference_width}x{cfg.inference_height} | {cfg.tracker_type}",
                       duration, fps, 3.0, name)
        res["config"] = {k: v for k, v in cfg.to_dict().items() if k in (
            "INFERENCE_WIDTH", "INFERENCE_HEIGHT", "HALF", "CUDA_GRAPH", "CHANNELS_LAST", "TRACKER_TYPE", "CAMERA_WIDTH", "CAMERA_HEIGHT")}
        res["inference_backend"] = engine.info()["backend"]
        res["gpu_name"] = engine.report.device_name
        results.append(res)
        print(format_benchmark(res))
        print(f"  saved: {save_benchmark(res, out_dir, 'benchmark')}")
    engine.close()
    return results
