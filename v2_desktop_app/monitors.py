"""GPU / CPU utilisation monitors (observation only).

Kept in a module of its own with NO serial / servo / tracking imports, so that detection-only tools (detection_test.py) can use it
without pulling in anything that could talk to hardware.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Dict

from concurrency import RollingStat


def nvidia_smi_query(fields: str = "name,driver_version,memory.total,power.limit,clocks.max.sm") -> Dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        vals = [v.strip() for v in out.strip().splitlines()[0].split(",")]
        return dict(zip(fields.split(","), vals))
    except Exception:
        return {}


def driver_cuda_version() -> str:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "?"
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "CUDA Version" in line:
                return line.split("CUDA Version:")[1].split()[0]
    except Exception:
        pass
    return "?"


# --------------------------------------------------------------------------- monitors
@dataclass
class GpuSample:
    util: float = float("nan")
    mem_util: float = float("nan")
    mem_used_mb: float = float("nan")
    temp_c: float = float("nan")
    power_w: float = float("nan")
    sm_clock_mhz: float = float("nan")


class GpuMonitor(threading.Thread):
    """Polls NVML (nvidia-ml-py) at ``hz``; falls back to nvidia-smi if NVML is unavailable."""

    def __init__(self, hz: float = 5.0, index: int = 0) -> None:
        super().__init__(name="gpu-monitor", daemon=True)
        self.hz, self.index = hz, index
        self._halt = threading.Event()
        self.util = RollingStat(2000)
        self.mem_util = RollingStat(2000)
        self.power = RollingStat(2000)
        self.temp = RollingStat(2000)
        self.clock = RollingStat(2000)
        self.mem_used = RollingStat(2000)
        self.source = "none"
        self._nvml: Any = None
        self._handle: Any = None

    def _init_nvml(self) -> bool:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.source = "NVML"
            return True
        except Exception:
            return False

    def _sample_nvml(self) -> None:
        n, h = self._nvml, self._handle
        u = n.nvmlDeviceGetUtilizationRates(h)
        self.util.add(float(u.gpu))
        self.mem_util.add(float(u.memory))
        self.mem_used.add(n.nvmlDeviceGetMemoryInfo(h).used / 1e6)
        self.temp.add(float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)))
        try:
            self.power.add(n.nvmlDeviceGetPowerUsage(h) / 1000.0)
        except Exception:
            pass
        try:
            self.clock.add(float(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)))
        except Exception:
            pass

    def _sample_smi(self) -> None:
        q = nvidia_smi_query("utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.sm")
        try:
            self.util.add(float(q["utilization.gpu"]))
            self.mem_util.add(float(q["utilization.memory"]))
            self.mem_used.add(float(q["memory.used"]))
            self.temp.add(float(q["temperature.gpu"]))
            self.power.add(float(q["power.draw"]))
            self.clock.add(float(q["clocks.sm"]))
        except (KeyError, ValueError):
            pass

    def run(self) -> None:
        use_nvml = self._init_nvml()
        if not use_nvml:
            self.source = "nvidia-smi" if shutil.which("nvidia-smi") else "none"
            if self.source == "none":
                return
            self.hz = min(self.hz, 2.0)
        period = 1.0 / self.hz
        while not self._halt.wait(period):
            try:
                self._sample_nvml() if use_nvml else self._sample_smi()
            except Exception:
                pass
        if use_nvml:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(1.0)

    def summary(self) -> Dict[str, float]:
        return {"gpu_util_mean": self.util.mean, "gpu_util_max": self.util.max, "gpu_mem_used_mb": self.mem_used.mean,
                "gpu_temp_max": self.temp.max, "gpu_power_mean_w": self.power.mean, "gpu_sm_clock_mean_mhz": self.clock.mean,
                "source": self.source}  # type: ignore[dict-item]


class CpuMonitor(threading.Thread):
    """Process CPU % (of one core, can exceed 100) and system CPU %."""

    def __init__(self, hz: float = 2.0) -> None:
        super().__init__(name="cpu-monitor", daemon=True)
        self.hz = hz
        self._halt = threading.Event()
        self.proc = RollingStat(1000)
        self.system = RollingStat(1000)

    def run(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        p = psutil.Process()
        p.cpu_percent(None)
        psutil.cpu_percent(None)
        while not self._halt.wait(1.0 / self.hz):
            self.proc.add(p.cpu_percent(None))
            self.system.add(psutil.cpu_percent(None))

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(1.0)
