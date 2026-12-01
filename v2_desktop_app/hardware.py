"""Read-only hardware survey (CPU topology incl. hybrid P/E classes, firmware-vs-OS core count, RAM, GPU, display).

Everything here only READS Windows / driver state. It never changes a system setting, a GPU clock or a power limit; when something looks
mis-configured it only reports it (see ``cpu_limit_warning``). No serial / Arduino / servo imports.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from monitors import nvidia_smi_query


# --------------------------------------------------------------------------- CPU topology as the OS exposes it
@dataclass
class CpuTopology:
    logical: int = 0                                          # logical processors the OS scheduler can use
    cores: int = 0                                            # distinct physical cores among them
    classes: Dict[int, List[int]] = field(default_factory=dict)   # EfficiencyClass -> logical processor indexes (higher = faster class)
    source: str = "unknown"

    @property
    def hybrid(self) -> bool:
        return len(self.classes) > 1

    @property
    def performance_cpus(self) -> List[int]:
        """Logical processors of the fastest efficiency class (the P-cores). Empty on a non-hybrid CPU (no distinction to make)."""
        return sorted(self.classes[max(self.classes)]) if self.hybrid else []

    @property
    def efficiency_cpus(self) -> List[int]:
        return sorted(i for k, v in self.classes.items() if k != max(self.classes) for i in v) if self.hybrid else []


def os_cpu_topology() -> CpuTopology:
    """Windows ``GetSystemCpuSetInformation`` (the same table the scheduler uses); falls back to ``os.cpu_count()``."""
    n = os.cpu_count() or 1
    if sys.platform != "win32":
        return CpuTopology(logical=n, cores=n, source="os.cpu_count")
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        need = ctypes.c_ulong(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(need), h, 0)       # first call: ask for the buffer size
        buf = (ctypes.c_ubyte * need.value)()
        if not k32.GetSystemCpuSetInformation(buf, need.value, ctypes.byref(need), h, 0):
            raise OSError("GetSystemCpuSetInformation failed")
        raw = bytes(buf)
        classes: Dict[int, List[int]] = {}
        cores = set()
        off = 0
        while off + 24 <= need.value:
            size = int.from_bytes(raw[off:off + 4], "little")
            typ = int.from_bytes(raw[off + 4:off + 8], "little")
            if size < 24:
                break
            if typ == 0:                                          # CpuSetInformation
                group = int.from_bytes(raw[off + 12:off + 14], "little")
                logical, core, eff = raw[off + 14], raw[off + 15], raw[off + 18]
                classes.setdefault(eff, []).append(group * 64 + logical)
                cores.add((group, core))
            off += size
        count = sum(len(v) for v in classes.values())
        if count:
            return CpuTopology(logical=count, cores=len(cores), classes=classes, source="GetSystemCpuSetInformation")
    except Exception:
        pass
    return CpuTopology(logical=n, cores=n, source="os.cpu_count")


def _powershell_json(script: str, timeout: float = 20.0) -> Any:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=timeout).stdout.strip()
        return json.loads(out) if out else None
    except Exception:
        return None


def firmware_cpu() -> Dict[str, Any]:
    """What the firmware (SMBIOS) says the package contains: {name, cores, logical, max_mhz, hypervisor}. {} if unavailable.

    ``NumberOfEnabledCore`` / ``ThreadCount`` come from SMBIOS (firmware); ``NumberOfCores`` / ``NumberOfLogicalProcessors`` are what the
    OS counted. On this PC they differ (24 vs 8), which is what ``cpu_limit_warning`` reports."""
    if sys.platform != "win32":
        return {}
    d = _powershell_json("$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
                         "[pscustomobject]@{ Name=$p.Name; OsCores=$p.NumberOfCores; Enabled=$p.NumberOfEnabledCore; Threads=$p.ThreadCount; "
                         "OsLogical=$p.NumberOfLogicalProcessors; Mhz=$p.MaxClockSpeed; "
                         "Hyp=(Get-CimInstance Win32_ComputerSystem).HypervisorPresent } | ConvertTo-Json -Compress")
    if not isinstance(d, dict):
        return {}
    return {"name": str(d.get("Name", "")).strip(), "cores": int(d.get("Enabled") or d.get("OsCores") or 0),
            "logical": int(d.get("Threads") or d.get("OsLogical") or 0), "max_mhz": int(d.get("Mhz") or 0),
            "hypervisor": bool(d.get("Hyp"))}


def cpu_limit_warning(fw: Dict[str, Any], topo: CpuTopology) -> Optional[str]:
    """Text when the OS can schedule fewer logical processors than the package reports; None when they agree. Pure function (tested)."""
    fw_logical = int(fw.get("logical") or 0)
    if fw_logical and topo.logical and topo.logical < fw_logical:
        hyp = " Windows reports a hypervisor is present." if fw.get("hypervisor") else ""
        return (f"firmware (SMBIOS) lists {fw.get('cores', '?')} enabled cores / {fw_logical} threads but Windows only exposes "
                f"{topo.logical} logical processors to programs.{hyp} The cause is not established by this report (candidates: 'Number of "
                f"processors' in msconfig > Boot > Advanced options or `bcdedit` numproc, a BIOS/OEM setting, a virtualization limit); checking "
                f"them needs an administrator and RAVAN never changes them. The detector runs on the GPU with one Python thread, so this does "
                f"not limit RAVAN at 30 FPS.")
    return None


# --------------------------------------------------------------------------- memory / GPU / display
def ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except Exception:
        return 0.0


def gpu_info() -> Dict[str, str]:
    fields = ("name,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.mem,"
              "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max")
    return nvidia_smi_query(fields)


def display_info() -> str:
    d = _powershell_json("Get-CimInstance Win32_VideoController | Select-Object Name,CurrentHorizontalResolution,CurrentVerticalResolution,"
                         "CurrentRefreshRate | ConvertTo-Json -Compress", timeout=15.0)
    if d is None:
        return ""
    items = d if isinstance(d, list) else [d]
    parts = [f"{i.get('Name')}: {i.get('CurrentHorizontalResolution')}x{i.get('CurrentVerticalResolution')} @ {i.get('CurrentRefreshRate')} Hz"
             for i in items if i.get("CurrentHorizontalResolution")]
    return "; ".join(parts)


def survey() -> Dict[str, Any]:
    topo = os_cpu_topology()
    fw = firmware_cpu()
    gpu = gpu_info()
    return {"os": platform.platform(), "machine": platform.machine(), "cpu_firmware": fw,
            "cpu_os": {"logical": topo.logical, "cores": topo.cores, "hybrid": topo.hybrid, "classes": {str(k): v for k, v in topo.classes.items()},
                       "source": topo.source},
            "cpu_warning": cpu_limit_warning(fw, topo), "ram_gb": round(ram_gb(), 1), "gpu": gpu, "display": display_info()}


def format_survey(s: Dict[str, Any]) -> str:
    fw, o, g = s["cpu_firmware"], s["cpu_os"], s["gpu"]
    L = [f"CPU                : {fw.get('name', '?')} (firmware: {fw.get('cores', '?')} enabled cores / {fw.get('logical', '?')} threads)",
         f"CPU seen by Windows: {o['logical']} logical processors on {o['cores']} cores ({o['source']})"]
    if not fw:
        L[0] = "CPU                : firmware CPU info unavailable"
    if o["hybrid"]:
        cl = sorted(((int(k), v) for k, v in o["classes"].items()), reverse=True)
        L.append("  hybrid classes   : " + "; ".join(f"class {k} ({'performance' if i == 0 else 'efficiency'}) = CPUs {v}" for i, (k, v) in enumerate(cl)))
    if s["cpu_warning"]:
        L.append("  WARNING          : " + s["cpu_warning"])
    L.append(f"RAM                : {s['ram_gb']:.1f} GB")
    if g:
        L.append(f"GPU                : {g.get('name', '?')}, {g.get('memory.total', '?')} MiB, driver {g.get('driver_version', '?')}")
        L.append(f"  PCIe             : gen {g.get('pcie.link.gen.current', '?')} x{g.get('pcie.link.width.current', '?')} now "
                 f"(max gen {g.get('pcie.link.gen.max', '?')} x{g.get('pcie.link.width.max', '?')}; the link drops to a lower gen at idle)")
        def watts(key: str) -> str:
            v = g.get(key, "")
            return f"{float(v):.0f} W" if v.replace(".", "", 1).isdigit() else "not reported"
        L.append(f"  power / clocks   : limit {watts('power.limit')} (default {watts('power.default_limit')}, max {watts('power.max_limit')}); "
                 f"max SM {g.get('clocks.max.sm', '?')} MHz, max mem {g.get('clocks.max.mem', '?')} MHz  (reported only, never changed)")
    else:
        L.append("GPU                : nvidia-smi not available")
    if s["display"]:
        L.append(f"Display            : {s['display']}")
    return "\n".join(L)
