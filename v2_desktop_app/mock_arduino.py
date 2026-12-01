"""Mock Arduino for simulation / tests.

``MockArduino`` is a line-by-line Python model of ``firmware/RAVAN_Servo/ravan_core.h``. The test-suite compiles the real
C++ core with g++ and checks that both produce identical transcripts for the same byte stream, so this mock is a
faithful stand-in rather than an independent guess.

``MockSerialPort`` exposes the small pyserial-like surface used by ``servo_controller.SerialLink`` (write / read /
in_waiting / close / is_open) and can inject faults: disconnect, extra latency, corrupted bytes, silence.
"""
from __future__ import annotations

import collections
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

import protocol as proto

Limits = Tuple[int, int]


@dataclass
class FirmwareConfig:
    limits: Tuple[Limits, Limits, Limits] = ((50, 1750), (250, 1550), (250, 1550))   # X, Y1, Y2 (tenths of a degree)
    neutral: Tuple[int, int, int] = (900, 900, 900)          # same as firmware/RAVAN_Servo
    trig_limits: Limits = (0, 1800)
    trig_rest: int = 100
    slew_per_tick: int = 48
    tick_ms: int = 20
    watchdog_ms: int = 1000
    telemetry_ms: int = 100
    legacy_ack: bool = True
    trigger_enabled: bool = False
    fw_version: str = "2.1.0"


def _u16(v: int) -> int:
    return v & 0xFFFF


def _parse_uints(s: str, n: int) -> Optional[List[int]]:
    """Strict: digits and single commas only, <= 6 digits per field, nothing trailing (mirrors parseUInts)."""
    out: List[int] = []
    i = 0
    for k in range(n):
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        digits = j - i
        if digits == 0 or digits > 6:
            return None
        out.append(int(s[i:j]))
        i = j
        if k + 1 < n:
            if i >= len(s) or s[i] != ",":
                return None
            i += 1
    return out if i == len(s) else None


class MockArduino:
    LINE_MAX = 56
    CAL_DWELL_MS = 200

    def __init__(self, cfg: Optional[FirmwareConfig] = None, emit: Optional[Callable[[str], None]] = None,
                 write_us: Optional[Callable[[int, int], None]] = None) -> None:
        self.cfg = cfg or FirmwareConfig()
        self.emit_cb = emit or (lambda line: None)
        self.write_us_cb = write_us
        self.pos = [0, 0, 0, 0]
        self.tgt = [0, 0, 0, 0]
        self.us_log: Deque[Tuple[int, int]] = collections.deque(maxlen=4096)
        self._line = bytearray()
        self._overflow = False
        self.last_seq = 0
        self.rx = 0
        self.rej = 0
        self.legacy_counter = 0
        self.wd = False
        self._ever_valid = False
        self._ever_err = False
        self._last_valid = 0
        self._last_tick = 0
        self._last_telem = 0
        self._last_err = 0
        self.cal_active = False
        self.cal_settled = False
        self.cal_seq = 0
        self.cal_settled_at = 0

    # ------------------------------------------------------------------ lifecycle
    def channels(self) -> int:
        return 4 if self.cfg.trigger_enabled else 3

    def begin(self, now: int) -> None:
        for i in range(3):
            lo, hi = self.cfg.limits[i]
            self.pos[i] = self.tgt[i] = min(max(self.cfg.neutral[i], lo), hi)
        self.pos[3] = self.tgt[3] = self.cfg.trig_rest
        self._last_tick = self._last_telem = self._last_err = now
        self._line.clear()
        self._overflow = False

    def send_hello(self) -> None:
        c = self.cfg
        lim = [v for pair in c.limits for v in pair]
        self._emit_framed(f"HELLO,RAVAN,{proto.PROTOCOL_VERSION},{c.fw_version},{','.join(map(str, lim))},{1 if c.trigger_enabled else 0}")

    # ------------------------------------------------------------------ I/O
    def feed(self, data: bytes, now: int) -> None:
        for c in data:
            self._feed_byte(c, now)

    def _feed_byte(self, c: int, now: int) -> None:
        if c in (10, 13, 7):            # \n \r \a
            if self._overflow:
                self._overflow = False
                self._line.clear()
                self._error("OVF", now)
                return
            if self._line:
                line = bytes(self._line).decode("latin-1")
                self._line.clear()
                self._dispatch(line, now)
            return
        if self._overflow:
            return
        if len(self._line) >= self.LINE_MAX - 1:
            self._overflow = True
            self._line.clear()
            return
        self._line.append(c)

    def tick(self, now: int) -> None:
        cfg = self.cfg
        if (now - self._last_tick) & 0xFFFFFFFF >= cfg.tick_ms:
            self._last_tick = now
            if (not self.wd and cfg.watchdog_ms and self._ever_valid
                    and ((now - self._last_valid) & 0xFFFFFFFF) > cfg.watchdog_ms):
                self.wd = True
                for i in range(self.channels()):
                    self.tgt[i] = self.pos[i]
            for i in range(3):
                d = self.tgt[i] - self.pos[i]
                if d == 0:
                    continue
                s = cfg.slew_per_tick
                step = s if d > s else (-s if d < -s else d)
                self.pos[i] += step
                self._write_us(i)
            if cfg.trigger_enabled and self.pos[3] != self.tgt[3]:
                self.pos[3] = self.tgt[3]
                self._write_us(3)
            if self.cal_active:
                at = all(self.pos[i] == self.tgt[i] for i in range(self.channels()))
                if not at:
                    self.cal_settled = False
                elif not self.cal_settled:
                    self.cal_settled = True
                    self.cal_settled_at = now
                if self.cal_settled and ((now - self.cal_settled_at) & 0xFFFFFFFF) >= self.CAL_DWELL_MS:
                    self.cal_active = False
                    trig = self.pos[3] if cfg.trigger_enabled else -1
                    self._emit_framed(f"D,{self.cal_seq},{self.pos[0]},{self.pos[1]},{self.pos[2]},{trig},{now & 0xFFFFFFFF}")
        if cfg.telemetry_ms and ((now - self._last_telem) & 0xFFFFFFFF) >= cfg.telemetry_ms:
            self._last_telem = now
            self._emit_framed(f"S,{self.last_seq},{self.pos[0]},{self.pos[1]},{self.pos[2]},{self.rx},{self.rej},{1 if self.wd else 0},{now & 0xFFFFFFFF}")

    def _write_us(self, ch: int) -> None:
        us = self.angle_to_us(self.pos[ch])
        self.us_log.append((ch, us))
        if self.write_us_cb:
            self.write_us_cb(ch, us)

    @staticmethod
    def angle_to_us(tenths: int) -> int:
        return 544 + (tenths * (2400 - 544)) // 1800

    # ------------------------------------------------------------------ internals
    def _emit_framed(self, payload: str) -> None:
        self.emit_cb(payload + f"*{proto.checksum(payload.encode('ascii')):02X}")

    def _error(self, code: str, now: int) -> None:
        if self._ever_err and ((now - self._last_err) & 0xFFFFFFFF) < 100:
            return
        self._ever_err = True
        self._last_err = now
        self._emit_framed(f"E,{code}")

    def _alive(self, now: int) -> None:
        self._ever_valid = True
        self._last_valid = now
        self.wd = False

    def _within(self, lim: Limits, v: int) -> bool:
        return lim[0] <= v <= lim[1]

    def _dispatch(self, line: str, now: int) -> None:
        cfg = self.cfg
        if line and "1" <= line[0] <= "4":
            self._legacy(line, now)
            return
        star = line.rfind("*")
        if star < 0 or len(line) - star - 1 != 2:
            self._error("CS", now)
            return
        cs_txt = line[star + 1:]
        if not re.fullmatch(r"[0-9A-Fa-f]{2}", cs_txt) or int(cs_txt, 16) != proto.checksum(line[:star].encode("latin-1")):
            self._error("CS", now)
            return
        body = line[:star]
        cmd = body[:1]
        args = body[2:] if body[1:2] == "," else body[1:]
        if cmd == "M":
            v = _parse_uints(args, 4) if body[1:2] == "," else None
            if v is None or v[0] > 65535:
                self._error("PARSE", now)
                return
            if not (self._within(cfg.limits[0], v[1]) and self._within(cfg.limits[1], v[2]) and self._within(cfg.limits[2], v[3])):
                self.rej = _u16(self.rej + 1)
                self._error("RANGE", now)
                return
            for i in range(3):
                self.tgt[i] = v[1 + i]
            self.last_seq = v[0]
            self.rx = _u16(self.rx + 1)
            self._alive(now)
        elif cmd == "P":
            v = _parse_uints(args, 1) if body[1:2] == "," else None
            if v is None or v[0] > 65535:
                self._error("PARSE", now)
                return
            self._alive(now)
            self._emit_framed(f"R,{v[0]},{now & 0xFFFFFFFF}")
        elif cmd == "H":
            if len(body) != 1:
                self._error("PARSE", now)
                return
            self._alive(now)
            self.send_hello()
        elif cmd == "K":
            if len(body) != 1:
                self._error("PARSE", now)
                return
            for i in range(self.channels()):
                self.tgt[i] = self.pos[i]
            self._alive(now)
        elif cmd == "T":
            if not cfg.trigger_enabled:
                self._error("TRIG", now)
                return
            v = _parse_uints(args, 2) if body[1:2] == "," else None
            if v is None or v[0] > 65535:
                self._error("PARSE", now)
                return
            if not self._within(cfg.trig_limits, v[1]):
                self.rej = _u16(self.rej + 1)
                self._error("RANGE", now)
                return
            self.tgt[3] = v[1]
            self._alive(now)
        elif cmd == "C":
            v = _parse_uints(args, 5) if body[1:2] == "," else None
            if v is None or v[0] > 65535:
                self._error("PARSE", now)
                return
            if not (self._within(cfg.limits[0], v[1]) and self._within(cfg.limits[1], v[2]) and self._within(cfg.limits[2], v[3])
                    and (not cfg.trigger_enabled or self._within(cfg.trig_limits, v[4]))):
                self.rej = _u16(self.rej + 1)
                self._error("RANGE", now)
                return
            for i in range(3):
                self.tgt[i] = v[1 + i]
            if cfg.trigger_enabled:
                self.tgt[3] = v[4]
            self.cal_seq = v[0]
            self.cal_active = True
            self.cal_settled = False
            self.rx = _u16(self.rx + 1)
            self._alive(now)
            self._emit_framed(f"A,{self.cal_seq}")
        else:
            self._error("UNK", now)

    def _legacy(self, line: str, now: int) -> None:
        cfg = self.cfg
        ch = ord(line[0]) - ord("1")
        rest = line[1:]
        m = re.fullmatch(r"(\d{1,3}) *", rest)
        if not m:
            self._error("PARSE", now)
            return
        deg = int(m.group(1))
        t = deg * 10
        if ch == 3:
            if not cfg.trigger_enabled:
                self._error("TRIG", now)
                return
            if not self._within(cfg.trig_limits, t):
                self.rej = _u16(self.rej + 1)
                self._error("RANGE", now)
                return
        elif not self._within(cfg.limits[ch], t):
            self.rej = _u16(self.rej + 1)
            self._error("RANGE", now)
            return
        self.tgt[ch] = t
        self.rx = _u16(self.rx + 1)
        self._alive(now)
        if cfg.legacy_ack:
            self.emit_cb(f"{line[0]}{deg} {self.legacy_counter}")
            self.legacy_counter = _u16(self.legacy_counter + 1)


# ====================================================================================== serial facade
class MockSerialPort:
    """pyserial-like object backed by a MockArduino running in real time on its own thread.

    Fault injection (all thread-safe): ``disconnect()``, ``set_latency()``, ``corrupt_next_n_bytes()``, ``mute()``.
    Used by ``servo_controller.SerialLink`` when ``--mock-serial`` is selected and by the integration tests.
    """

    def __init__(self, cfg: Optional[FirmwareConfig] = None, boot_delay_s: float = 0.05, send_hello_on_open: bool = True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = "MOCK"
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self._rx = bytearray()                 # bytes the "Arduino" has sent to the PC
        self._pending: Deque[Tuple[float, bytes]] = collections.deque()   # (deliver_at, data) PC->Arduino with latency
        self._latency = 0.0
        self._corrupt = 0
        self._muted = False
        self._open = True
        self._connected = True
        self.bytes_written = 0
        self.writes = 0
        self.fw = MockArduino(cfg, emit=self._emit)
        self.fw.begin(self._now_ms())
        self._boot_at = self._t0 + boot_delay_s
        self._hello_sent = not send_hello_on_open
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mock-arduino", daemon=True)
        self._thread.start()

    # ---- pyserial-like surface
    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def in_waiting(self) -> int:
        self._check()
        with self._lock:
            return len(self._rx)

    def write(self, data: bytes) -> int:
        self._check()
        with self._lock:
            self.bytes_written += len(data)
            self.writes += 1
            self._pending.append((self._clock() + self._latency, bytes(data)))
        return len(data)

    def read(self, n: int = 1) -> bytes:
        self._check()
        with self._lock:
            out = bytes(self._rx[:n])
            del self._rx[:n]
        return out

    def reset_input_buffer(self) -> None:
        with self._lock:
            self._rx.clear()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self._open = False
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    # ---- fault injection
    def disconnect(self) -> None:
        """Simulate a yanked USB cable: every further call raises OSError."""
        self._connected = False

    def set_latency(self, seconds: float) -> None:
        self._latency = seconds

    def corrupt_next_n_bytes(self, n: int) -> None:
        self._corrupt = n

    def mute(self, muted: bool = True) -> None:
        """Arduino stops talking (no telemetry/replies) but still moves."""
        self._muted = muted

    # ---- internals
    def _check(self) -> None:
        if not self._connected:
            raise OSError("mock serial: device disconnected")
        if not self._open:
            raise OSError("mock serial: port closed")

    def _now_ms(self) -> int:
        return int((self._clock() - self._t0) * 1000.0) & 0xFFFFFFFF

    def _emit(self, line: str) -> None:
        if self._muted:
            return
        data = (line + "\r\n").encode("latin-1")
        with self._lock:
            self._rx.extend(data)

    def _run(self) -> None:
        while not self._stop.is_set():
            now = self._clock()
            if not self._hello_sent and now >= self._boot_at:
                self._hello_sent = True
                self.fw.send_hello()
            deliver: List[bytes] = []
            with self._lock:
                while self._pending and self._pending[0][0] <= now:
                    deliver.append(self._pending.popleft()[1])
            for chunk in deliver:
                if self._corrupt > 0:
                    b = bytearray(chunk)
                    for i in range(min(len(b), self._corrupt)):
                        b[i] ^= 0x55
                    self._corrupt = max(0, self._corrupt - len(b))
                    chunk = bytes(b)
                self.fw.feed(chunk, self._now_ms())
            self.fw.tick(self._now_ms())
            time.sleep(0.001)
