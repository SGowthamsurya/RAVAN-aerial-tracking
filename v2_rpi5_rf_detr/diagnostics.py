"""Diagnostics: startup report, Raspberry Pi system facts, pipeline statistics. Observation only.

Raspberry Pi build of the PC diagnostics.py: PipelineStats is unchanged (minus the GPU / serial stages); the NVIDIA / CUDA report is replaced by
what limits a Pi 5: CPU model and clock, temperature and throttling flags, free RAM.
"""
from __future__ import annotations

import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, Optional

from concurrency import RateCounter, RollingStat

log = logging.getLogger("ravan.diag")


# --------------------------------------------------------------------------- Raspberry Pi / Linux facts (all optional: missing files -> "?")
def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip().rstrip("\x00")
    except OSError:
        return ""


def board_model() -> str:
    return _read("/proc/device-tree/model") or platform.machine()


def cpu_temp_c() -> Optional[float]:
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    return int(t) / 1000.0 if t.isdigit() else None


def cpu_freq_mhz() -> Optional[float]:
    f = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return int(f) / 1000.0 if f.isdigit() else None


def throttled() -> str:
    """`vcgencmd get_throttled`: 0x0 = never throttled. Bits 0-3 = now (under-voltage, freq capped, throttled, soft temp limit), 16-19 = since boot."""
    exe = shutil.which("vcgencmd")
    if not exe:
        return "?"
    try:
        out = subprocess.run([exe, "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip()
        return out.split("=", 1)[-1] or "?"
    except Exception:
        return "?"


def mem_mb() -> Dict[str, float]:
    info: Dict[str, float] = {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable"):
            info[k] = int(v.split()[0]) / 1024.0
    return info


def rss_mb() -> Optional[float]:
    for line in _read("/proc/self/status").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def system_line() -> str:
    t, f, m = cpu_temp_c(), cpu_freq_mhz(), mem_mb()
    return (f"{board_model()} | {os.cpu_count()} CPUs @ {f:.0f} MHz" if f else f"{board_model()} | {os.cpu_count()} CPUs") + \
           (f" | {t:.1f} C" if t is not None else "") + f" | throttled={throttled()}" + \
           (f" | RAM available {m.get('MemAvailable', 0):.0f} / {m.get('MemTotal', 0):.0f} MB" if m else "")


# --------------------------------------------------------------------------- startup report
def startup_report(cfg: Any, engine: Any = None, extra: Optional[Dict[str, str]] = None) -> str:
    lines = ["=" * 78, "RAVAN RF-DETR (Raspberry Pi) - startup report", "=" * 78,
             f"Python             : {platform.python_version()} ({sys.executable})",
             f"OS                 : {platform.platform()}",
             f"System             : {system_line()}"]
    try:
        import cv2
        import numpy
        import onnxruntime
        lines.append(f"Libraries          : onnxruntime {onnxruntime.__version__}, opencv {cv2.__version__}, numpy {numpy.__version__}")
    except Exception as exc:
        lines.append(f"Libraries          : import problem: {exc}")
    if engine is not None:
        info = engine.info()
        lines += [f"Model              : {info['model']}  (from checkpoint SHA-256 {info['source_sha256'][:16]}...)",
                  f"Classes            : {info['classes']}   target = {info['target_class']}, friendly ids = {info['friendly_ids']}",
                  f"Precision          : {info['precision']}",
                  f"Network input      : {info['network_input']}   (trained at {info['trained_imgsz']})",
                  f"Inference backend  : {info['backend']}",
                  f"Head               : {info['head']}"]
    for k, v in (extra or {}).items():
        lines.append(f"{k:<19}: {v}")
    lines.append("=" * 78)
    return "\n".join(lines)


# --------------------------------------------------------------------------- pipeline statistics
STAGES = ("preprocess", "inference", "postprocess", "infer_total", "tracking", "e2e", "display", "loop")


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
