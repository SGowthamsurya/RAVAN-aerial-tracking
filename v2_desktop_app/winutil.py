"""Windows-specific runtime tuning (all functions are harmless no-ops on other platforms).

Why: on Windows, ``threading.Event.wait(timeout)`` / ``Condition.wait(timeout)`` round every timeout up to the system timer tick
(15.6 ms by default; measured 15.5 ms for a 2 ms wait on this machine) while ``time.sleep`` uses a high-resolution timer since
Python 3.11. Requesting 1 ms timer resolution for this process fixes all of them at once. It is released again at exit.
"""
from __future__ import annotations

import contextlib
import logging
import sys
from typing import Dict, Iterator, List, Sequence

log = logging.getLogger("ravan.win")

ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
NORMAL_PRIORITY_CLASS = 0x00000020
_POWER_THROTTLING_EXECUTION_SPEED = 0x1               # EcoQoS: lets Windows run the process on slow cores / low clocks
_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4       # Windows 11: ignore timeBeginPeriod for background/occluded processes
_thread_plan: Dict[str, List[int]] = {}               # thread role -> logical CPUs it is pinned to (empty = nobody is pinned)


def set_priority(above_normal: bool) -> bool:
    """ABOVE_NORMAL (not HIGH/REALTIME: those can starve the system) or back to NORMAL. Returns success."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        return bool(k32.SetPriorityClass(k32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS if above_normal else NORMAL_PRIORITY_CLASS))
    except Exception as exc:
        log.warning("cannot set process priority: %s", exc)
        return False


def set_power_throttling(allow_throttling: bool) -> bool:
    """False = opt this process OUT of EcoQoS execution-speed throttling and of timer-resolution being ignored; True = back to the OS default."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        class State(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        mask = _POWER_THROTTLING_EXECUTION_SPEED | _POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
        st = State(1, 0 if allow_throttling else mask, 0)       # ControlMask 0 = "system managed" (default)
        return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))   # 4 = ProcessPowerThrottling
    except Exception as exc:
        log.warning("cannot change power throttling: %s", exc)
        return False


def set_thread_plan(plan: Dict[str, Sequence[int]]) -> None:
    """Which logical CPUs each named thread ('vision', 'capture', ...) pins itself to when it calls ``pin_thread``. {} = no pinning."""
    _thread_plan.clear()
    _thread_plan.update({k: [int(c) for c in v] for k, v in plan.items() if v})


def pin_thread(role: str) -> bool:
    """Called at the top of a thread's run loop. Pins the CALLING thread per the plan; a no-op (False) when there is no plan for ``role``."""
    cpus = _thread_plan.get(role)
    if not cpus or sys.platform != "win32":
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetThreadAffinityMask.restype = ctypes.c_size_t
        mask = 0
        for c in cpus:
            mask |= 1 << c
        return bool(k32.SetThreadAffinityMask(k32.GetCurrentThread(), mask))
    except Exception as exc:
        log.warning("cannot pin the %s thread: %s", role, exc)
        return False


@contextlib.contextmanager
def high_resolution_timer(ms: int = 1) -> Iterator[bool]:
    """Request ``ms`` timer resolution (timeBeginPeriod) for the duration of the block."""
    ok = False
    if sys.platform == "win32":
        try:
            import ctypes
            ok = ctypes.windll.winmm.timeBeginPeriod(ms) == 0         # TIMERR_NOERROR
            if not ok:
                log.warning("timeBeginPeriod(%d) was refused; waits may be quantised to ~15 ms", ms)
        except Exception as exc:
            log.warning("cannot raise the timer resolution: %s", exc)
    try:
        yield ok
    finally:
        if ok:
            try:
                import ctypes
                ctypes.windll.winmm.timeEndPeriod(ms)
            except Exception:
                pass
