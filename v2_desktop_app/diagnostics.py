"""Diagnostics: startup report, GPU / CPU monitors, pipeline statistics, benchmark report formatting.

Everything here is observation only; nothing in this module can move a servo.
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import sys
import time
from typing import Any, Dict, Optional

from concurrency import RateCounter, RollingStat
from monitors import CpuMonitor, GpuMonitor, GpuSample, driver_cuda_version, nvidia_smi_query  # noqa: F401  (re-exported)

log = logging.getLogger("ravan.diag")


# --------------------------------------------------------------------------- system / startup report
def startup_report(cfg: Any, engine: Any = None, extra: Optional[Dict[str, str]] = None) -> str:
    """Human-readable block: CUDA, GPU, versions, model, input size, backend."""
    from inference import probe_cuda
    rep = engine.report if engine is not None else probe_cuda(cfg.device)
    smi = nvidia_smi_query()
    lines = ["=" * 78, "RAVAN PC - startup report", "=" * 78,
             f"Python             : {platform.python_version()} ({sys.executable})",
             f"OS                 : {platform.platform()}"]
    lines += rep.lines()
    lines += [f"Driver             : {smi.get('driver_version', '?')} (driver supports up to CUDA {driver_cuda_version()})"]
    if smi:
        limit = smi.get("power.limit", "")
        limit_txt = f"{limit} W" if limit.replace(".", "", 1).isdigit() else "not reported by the driver"
        lines.append(f"GPU power / clocks : power limit {limit_txt}, max SM clock {smi.get('clocks.max.sm', '?')} MHz   "
                     "(laptop GPUs downclock at low load and throttle under sustained load)")
    try:
        import ultralytics
        import cv2
        import serial
        import numpy
        lines.append(f"Libraries          : ultralytics {ultralytics.__version__}, opencv {cv2.__version__}, pyserial {serial.__version__}, numpy {numpy.__version__}")
    except Exception as exc:
        lines.append(f"Libraries          : import problem: {exc}")
    if engine is not None:
        info = engine.info()
        lines += [f"Model              : {info['model']}",
                  f"Classes            : {info['classes']}   target = {info['target_class']}, friendly ids = {info['friendly_ids']}",
                  f"Model device/dtype : {info['model_device']} / {info['model_dtype']}  ({info['parameters']:,} parameters)",
                  f"FP16 available     : {rep.fp16_ok}   FP16 in use: {info['dtype'] == 'float16'}",
                  f"Network input      : {info['network_input']}   (trained at {info['trained_imgsz']})",
                  f"Inference backend  : {info['backend']}"]
    for k, v in (extra or {}).items():
        lines.append(f"{k:<19}: {v}")
    lines.append("=" * 78)
    return "\n".join(lines)


# --------------------------------------------------------------------------- pipeline statistics
STAGES = ("copy", "gpu_pre", "preprocess", "inference", "postprocess", "infer_total", "tracking", "control", "publish",
          "e2e", "display", "loop")


class PipelineStats:
    """All timing statistics of the vision loop (milliseconds unless stated). Single writer (vision thread)."""

    def __init__(self, window: int = 4000) -> None:
        self.ms: Dict[str, RollingStat] = {k: RollingStat(window) for k in STAGES}
        self.frame_intervals = RollingStat(window)             # seconds between processed frames
        self.capture_intervals = RollingStat(window)           # seconds between camera frames as seen by the vision loop
        self.pipeline_fps = RateCounter(2.0)
        self.processed = 0
        self.skipped_frames = 0                                # camera frames overwritten before inference could take them
        self.inference_errors = 0
        self._last_t: Optional[float] = None
        self._last_cap: Optional[float] = None
        self.started = time.perf_counter()

    def reset(self) -> None:
        """Forget everything measured so far (used after warm-up so start-up work never counts)."""
        self.__init__()                                       # type: ignore[misc]

    def add(self, stage: str, ms: float) -> None:
        self.ms[stage].add(ms)

    def frame_done(self, now: float, t_capture: float) -> None:
        if self._last_t is not None:
            self.frame_intervals.add(now - self._last_t)
        if self._last_cap is not None:
            self.capture_intervals.add(t_capture - self._last_cap)
        self._last_t, self._last_cap = now, t_capture
        self.pipeline_fps.tick(now)
        self.processed += 1

    def fps_stats(self) -> Dict[str, float]:
        fi = self.frame_intervals.values()
        if not fi:
            return {"avg": 0.0, "low1": 0.0, "low01": 0.0, "min": 0.0, "max": 0.0}
        s = sorted(fi)
        total = sum(fi)
        def low(frac: float) -> float:                         # mean FPS of the worst `frac` of frames (the "1% low" convention)
            n = max(1, int(math.ceil(len(s) * frac)))
            worst = s[-n:]
            return len(worst) / sum(worst) if sum(worst) > 0 else 0.0
        return {"avg": len(fi) / total if total > 0 else 0.0, "low1": low(0.01), "low01": low(0.001),
                "min": 1.0 / s[-1] if s[-1] > 0 else 0.0, "max": 1.0 / s[0] if s[0] > 0 else 0.0}


# --------------------------------------------------------------------------- benchmark report
def _row(name: str, st: Dict[str, float], unit: str = "ms") -> str:
    if not st or st.get("n", 0) == 0:
        return f"  {name:<28} (no samples)"
    return (f"  {name:<28} mean {st['mean']:8.3f}  p50 {st['p50']:8.3f}  p95 {st['p95']:8.3f}  "
            f"p99 {st['p99']:8.3f}  max {st['max']:8.3f} {unit}")


def format_benchmark(result: Dict[str, Any]) -> str:
    L = ["", "-" * 78, f"BENCHMARK: {result['title']}", "-" * 78]
    L.append(f"  frames processed: {result['frames']}   duration: {result['duration_s']:.1f} s   source: {result['source']}")
    f = result["fps"]
    L.append(f"  pipeline FPS  avg {f['avg']:.1f}   1% low {f['low1']:.1f}   0.1% low {f['low01']:.1f}   min {f['min']:.1f}   max {f['max']:.1f}")
    if result.get("camera_fps") is not None:
        L.append(f"  camera/source FPS (capture thread): {result['camera_fps']:.1f}   frames skipped (stale, overwritten): {result['skipped']}")
    L.append("  per-stage latency:")
    names = {"preprocess": "preprocessing (copy+GPU)", "inference": "inference (GPU forward)", "postprocess": "postprocessing (cand.+NMS)",
             "infer_total": "infer() total", "tracking": "tracking + state machine", "control": "control law",
             "publish": "servo publish (vision side)", "e2e": "end-to-end (capture -> command)", "loop": "whole loop iteration"}
    for k, label in names.items():
        L.append(_row(label, result["ms"].get(k, {})))
    L.append(_row("sync wait in D2H copy", result["ms"].get("sync", {})) if "sync" in result["ms"] else "")
    s = result.get("serial", {})
    if s:
        L.append(f"  serial/servo: packets {s.get('packets_sent')} ({s.get('send_rate_hz', 0):.0f}/s), commands published {s.get('published')}, "
                 f"dropped (latest-wins) {s.get('dropped')}, publish->write {s.get('publish_to_write_ms', float('nan')):.3f} ms, "
                 f"ping RTT {s.get('ping_rtt_ms', float('nan')):.3f} ms ({s.get('mode')})")
    g = result.get("gpu", {})
    if g and g.get("source") not in (None, "none"):
        L.append(f"  GPU ({g['source']}): util mean {g['gpu_util_mean']:.0f}% max {g['gpu_util_max']:.0f}%  mem {g['gpu_mem_used_mb']:.0f} MB  "
                 f"temp max {g['gpu_temp_max']:.0f} C  power {g['gpu_power_mean_w']:.1f} W  SM clock {g['gpu_sm_clock_mean_mhz']:.0f} MHz")
    c = result.get("cpu", {})
    if c:
        L.append(f"  CPU: this process mean {c['proc_mean']:.0f}% of one core (max {c['proc_max']:.0f}%), system mean {c['sys_mean']:.0f}%")
    for n in result.get("notes", []):
        L.append(f"  note: {n}")
    return "\n".join(x for x in L if x != "")


def save_benchmark(result: Dict[str, Any], out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else str(o))
    return path


def finite(d: Dict[str, float]) -> Dict[str, float]:
    return {k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v) for k, v in d.items()}  # type: ignore[misc]
