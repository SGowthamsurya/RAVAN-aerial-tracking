"""Windows scheduling helpers. They are NOT enabled by default (the A/B in docs/HARDWARE_TUNING.md showed no benefit); these tests only check
that they are safe no-ops without a plan and that the process settings round-trip."""
from __future__ import annotations

import sys
import threading

import pytest

import winutil


def test_pin_thread_is_a_noop_without_a_plan():
    winutil.set_thread_plan({})
    assert winutil.pin_thread("vision") is False
    winutil.set_thread_plan({"other": [0]})
    assert winutil.pin_thread("vision") is False
    winutil.set_thread_plan({})


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_pin_affects_only_the_calling_thread_and_priority_round_trips():
    import psutil
    p = psutil.Process()
    before = p.cpu_affinity()
    original_nice = p.nice()
    try:
        assert winutil.set_priority(True) and p.nice() == psutil.ABOVE_NORMAL_PRIORITY_CLASS
        assert winutil.set_priority(False) and p.nice() == psutil.NORMAL_PRIORITY_CLASS
        assert winutil.set_power_throttling(False) and winutil.set_power_throttling(True)
        winutil.set_thread_plan({"t": [before[0]]})
        ok: list = []
        th = threading.Thread(target=lambda: ok.append(winutil.pin_thread("t")))
        th.start()
        th.join()
        assert ok == [True]
        assert p.cpu_affinity() == before                  # the PROCESS mask is untouched; only that thread was pinned
    finally:
        winutil.set_thread_plan({})
        p.nice(original_nice)
