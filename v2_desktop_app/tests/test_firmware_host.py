"""Compile the REAL firmware core (ravan_core.h) with g++ and cross-check it against the Python mock Arduino.

Skipped automatically when no C++ compiler is available. Same byte stream in -> identical transcript out.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
from typing import List, Tuple

import pytest

import protocol as p
from mock_arduino import FirmwareConfig, MockArduino

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS_SRC = os.path.join(ROOT, "tests", "firmware_host", "harness.cpp")
GPP = shutil.which("g++") or (r"C:\msys64\mingw64\bin\g++.exe" if os.path.exists(r"C:\msys64\mingw64\bin\g++.exe") else None)

pytestmark = pytest.mark.skipif(GPP is None, reason="g++ not available")

Event = Tuple  # ("time", ms) | ("rx", bytes) | ("run", ms) | ("hello",) | ("state",)


@pytest.fixture(scope="module")
def harness(tmp_path_factory) -> str:
    exe = str(tmp_path_factory.mktemp("fw") / "harness.exe")
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(GPP) + os.pathsep + env.get("PATH", "")
    r = subprocess.run([GPP, "-std=c++11", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Werror", "-O1", "-o", exe, HARNESS_SRC],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return exe


def esc(b: bytes) -> str:
    return "".join(chr(c) if 32 <= c < 127 and c != 92 else f"\\x{c:02x}" for c in b)


def to_script(events: List[Event]) -> str:
    lines = []
    for e in events:
        if e[0] == "time":
            lines.append(f"TIME {e[1]}")
        elif e[0] == "rx":
            lines.append("RX " + esc(e[1]))
        elif e[0] == "run":
            lines.append(f"RUN {e[1]}")
        elif e[0] == "hello":
            lines.append("HELLO")
        elif e[0] == "state":
            lines.append("STATE")
    return "\n".join(lines) + "\n"


def run_cpp(harness: str, events: List[Event], *extra: str) -> List[str]:
    r = subprocess.run([harness, *extra], input=to_script(events).encode("ascii"), capture_output=True, timeout=60)
    assert r.returncode == 0
    return r.stdout.decode().splitlines()


def run_py(events: List[Event], cfg: FirmwareConfig | None = None) -> List[str]:
    out: List[str] = []
    fw = MockArduino(cfg, emit=lambda line: out.append("EMIT " + line),
                     write_us=lambda ch, us: out.append(f"US {ch} {us}"))
    now = 0
    fw.begin(now)
    for e in events:
        if e[0] == "time":
            now = e[1]
        elif e[0] == "rx":
            fw.feed(e[1], now)
        elif e[0] == "run":
            for _ in range(e[1]):
                now += 1
                fw.tick(now)
        elif e[0] == "hello":
            fw.send_hello()
        elif e[0] == "state":
            out.append(f"STATE pos={fw.pos[0]},{fw.pos[1]},{fw.pos[2]} tgt={fw.tgt[0]},{fw.tgt[1]},{fw.tgt[2]} acc={fw.rx} rej={fw.rej} wd={1 if fw.wd else 0}")
    return out


def motion(seq, x, y1, y2) -> bytes:
    return p.encode_motion(seq, x, y1, y2)


def state_of(lines: List[str]) -> str:
    return [ln for ln in lines if ln.startswith("STATE")][-1]


def test_hello_is_parseable_and_matches_python(harness):
    ev = [("hello",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    h = p.parse_line(cpp[0][5:].encode())
    assert isinstance(h, p.Hello) and h.protocol == p.PROTOCOL_VERSION and h.limits[0] == (50, 1750)


def test_valid_motion_is_slew_limited_and_reaches_target(harness):
    ev = [("time", 5), ("rx", motion(1, 140.0, 60.0, 120.0)), ("run", 400), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    assert "pos=1400,600,1200 tgt=1400,600,1200" in state_of(cpp)
    # no servo write may jump by more than the slew limit (48 tenths) in one tick
    last = {0: 900, 1: 900, 2: 900}
    for ln in cpp:
        if ln.startswith("US "):
            _, ch, us = ln.split()
            deg10 = round((int(us) - 544) * 1800 / (2400 - 544))
            assert abs(deg10 - last[int(ch)]) <= 48 + 1
            last[int(ch)] = deg10


def test_out_of_range_rejects_whole_packet_nothing_moves(harness):
    ev = [("time", 5), ("rx", p.frame("M,1,1200,800,1900")), ("run", 100), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    s = state_of(cpp)
    assert "pos=900,900,900 tgt=900,900,900" in s and "acc=0 rej=1" in s     # X must NOT have been half-applied


def test_checksum_failure_and_garbage_never_move_servos(harness):
    good = motion(1, 120.0, 70.0, 110.0)
    corrupted = bytearray(good)
    corrupted[4] ^= 0x01                                   # flip one payload bit
    ev = [("time", 5), ("rx", bytes(corrupted)), ("rx", b"\x00\xff\x01garbage\n"), ("rx", b"1abc\a"), ("run", 100), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    assert "pos=900,900,900" in state_of(cpp)
    assert "E,CS" in "\n".join(cpp)


def test_legacy_commands_work_and_junk_is_not_read_as_zero(harness):
    ev = [("time", 5), ("rx", b"1123\a"), ("rx", b"2100\a"), ("rx", b"1abc\a"), ("rx", b"3200\a"), ("run", 300), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    assert "pos=1230,1000,900" in state_of(cpp)          # junk '1abc' ignored (old firmware moved X to 0 deg); 3200 out of range
    assert any(ln == "EMIT 1123 0" for ln in cpp) and any(ln == "EMIT 2100 1" for ln in cpp)


def test_line_overflow_recovers(harness):
    ev = [("time", 5), ("rx", b"M," + b"9" * 200 + b"\n"), ("time", 400), ("rx", motion(2, 110.0, 80.0, 100.0)), ("run", 100), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    assert "E,OVF" in "\n".join(cpp) and "pos=1100,800,1000" in state_of(cpp)


def test_watchdog_stops_and_flags_then_recovers(harness):
    ev = [("time", 0), ("rx", motion(1, 170.0, 80.0, 100.0)), ("run", 20), ("rx", b"K*" + f"{ord('K'):02X}".encode() + b"\n"),
          ("run", 1200), ("state",), ("rx", motion(2, 100.0, 80.0, 100.0)), ("state",)]
    cpp = run_cpp(harness, ev, "--no-telemetry")
    assert cpp == run_py(ev, FirmwareConfig(telemetry_ms=0))
    states = [ln for ln in cpp if ln.startswith("STATE")]
    assert "wd=1" in states[0] and "wd=0" in states[1]


def test_trigger_channel_off_by_default_and_on_when_enabled(harness):
    ev = [("time", 5), ("rx", p.encode_trigger(1, 45.0)), ("rx", b"4045\a"), ("run", 50), ("state",)]
    cpp = run_cpp(harness, ev)
    assert cpp == run_py(ev)
    assert "E,TRIG" in "\n".join(cpp) and not any(ln.startswith("US 3") for ln in cpp)
    cpp2 = run_cpp(harness, [("time", 300), ("rx", p.encode_trigger(1, 45.0)), ("run", 40)], "--trigger")
    assert any(ln.startswith("US 3 ") for ln in cpp2)


def test_fuzz_cpp_and_python_agree_and_limits_always_hold(harness):
    rng = random.Random(20260930)
    ev: List[Event] = [("time", 0)]
    t = 0
    seq = 0
    for _ in range(400):
        kind = rng.random()
        if kind < 0.35:
            seq += 1
            blob = motion(seq, rng.uniform(0, 180), rng.uniform(0, 180), rng.uniform(0, 180))   # many out of firmware limits
        elif kind < 0.55:
            seq += 1
            blob = motion(seq, rng.uniform(40, 130), rng.uniform(40, 120), rng.uniform(40, 120))
        elif kind < 0.7:
            blob = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 90)))
        elif kind < 0.8:
            blob = f"{rng.randrange(1, 5)}{rng.choice(['', 'x', '9', '45', '123', '181', '1000', ' 7'])}".encode() + rng.choice([b"\a", b"\n"])
        elif kind < 0.9:
            b = bytearray(motion(seq, 100.0, 80.0, 100.0))
            b[rng.randrange(len(b) - 1)] ^= 1 << rng.randrange(7)
            blob = bytes(b)
        else:
            blob = p.encode_ping(seq)
        t += rng.randrange(1, 40)
        ev += [("time", t), ("rx", blob), ("run", rng.randrange(1, 25)), ("state",)]
    # RUN advances the harness clock by itself, so rebuild a strictly monotonic timeline: a TIME that would move the
    # clock backwards would be a test bug, not a firmware behaviour.
    mono: List[Event] = []
    now = 0
    for e in ev:
        if e[0] == "time":
            now = max(now, e[1])
            mono.append(("time", now))
        elif e[0] == "run":
            now += e[1]
            mono.append(e)
        else:
            mono.append(e)
    cpp = run_cpp(harness, mono)
    py = run_py(mono)
    assert cpp == py
    lim = ((50, 1750), (250, 1550), (250, 1550))
    for ln in cpp:
        if ln.startswith("STATE"):
            pos = [int(v) for v in ln.split("pos=")[1].split()[0].split(",")]
            for v, (lo, hi) in zip(pos, lim):
                assert lo <= v <= hi


def test_calibration_move_matches_python_and_confirms_only_when_settled(harness):
    """Firmware 2.1.0 start-up self-test: C -> A at once, D only after every output reached its target + the dwell."""
    ev = [("time", 5), ("rx", p.encode_calibrate(4, 90.0, 70.0, 110.0, 75.0)), ("run", 600), ("state",),
          ("rx", p.encode_calibrate(5, 90.0, 90.0, 90.0, 90.0)), ("run", 600), ("state",),
          ("rx", p.frame("C,6,1760,900,900,900")), ("run", 50), ("state",)]   # X 176 deg > firmware limit: rejected
    cpp = run_cpp(harness, ev, "--trigger")
    assert cpp == run_py(ev, FirmwareConfig(trigger_enabled=True))
    emits = [ln[5:] for ln in cpp if ln.startswith("EMIT ") and not ln.startswith("EMIT S,")]
    assert emits[0].startswith("A,4*") and emits[1].startswith("D,4,900,700,1100,750,")
    assert emits[2].startswith("A,5*") and emits[3].startswith("D,5,900,900,900,900,")
    assert emits[4].startswith("E,RANGE") and not any(e.startswith("A,6") for e in emits)
    done_ms = int(emits[1].split(",")[6].split("*")[0])
    assert done_ms >= 100 + 200              # 20 deg of slew = 5 ticks on the 20 ms grid, + 200 ms dwell: never early
