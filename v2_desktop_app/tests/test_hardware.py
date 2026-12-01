"""Hardware survey: pure logic only (the live queries are read-only and covered by running `main.py --check`)."""
from __future__ import annotations

import hardware as hw


def test_hybrid_classes_split_into_performance_and_efficiency():
    t = hw.CpuTopology(logical=8, cores=8, classes={1: [0, 1], 0: [2, 3, 4, 5, 6, 7]})
    assert t.hybrid and t.performance_cpus == [0, 1] and t.efficiency_cpus == [2, 3, 4, 5, 6, 7]


def test_non_hybrid_cpu_has_no_distinction():
    t = hw.CpuTopology(logical=8, cores=8, classes={0: list(range(8))})
    assert not t.hybrid and t.performance_cpus == [] and t.efficiency_cpus == []


def test_warning_only_when_os_exposes_fewer_than_firmware():
    t = hw.CpuTopology(logical=8, cores=8)
    msg = hw.cpu_limit_warning({"cores": 24, "logical": 24, "hypervisor": True}, t)
    assert msg and "24" in msg and "8 logical" in msg and "hypervisor" in msg and "never changes" in msg
    assert hw.cpu_limit_warning({"cores": 8, "logical": 8}, t) is None
    assert hw.cpu_limit_warning({}, t) is None                       # firmware info unavailable: say nothing


def test_live_topology_is_sane():
    t = hw.os_cpu_topology()
    assert t.logical >= 1 and t.cores >= 1
    if t.classes:
        assert sum(len(v) for v in t.classes.values()) == t.logical
