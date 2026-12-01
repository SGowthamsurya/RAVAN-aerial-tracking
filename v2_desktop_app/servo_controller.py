"""ServoController: the ONLY component that talks to the Arduino. Runs on its own I/O thread.

Vision side (never blocks):   publish(angles)  -> latest-command-wins slot
I/O thread:                   newest command -> one checksummed packet with all three angles -> serial
                              incoming lines (status / pong / errors) are parsed asynchronously; nothing waits for them

Guarantees
 * Every angle is clamped to the configured limits right before encoding (last software layer), non-finite values are refused.
 * No motion packet is ever sent unless the firmware handshake succeeded AND the configured limits lie inside the firmware limits.
 * No motion packet is sent while ``motion_enabled`` is False (only keep-alive pings).
 * If the link dies the thread stops sending, closes the port and (optionally) reconnects with back-off. The firmware holds
   its last position; after a reconnect the pipeline must re-synchronise from telemetry (``link_epoch`` changes).
"""
from __future__ import annotations

import dataclasses
import enum
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import collections

import protocol as proto
from concurrency import LatestSlot, RateCounter, RollingStat
from config import Config
from controller import ServoAngles

log = logging.getLogger("ravan.serial")

ARDUINO_VIDS = {0x2341: "Arduino", 0x2A03: "Arduino.org", 0x1A86: "CH340", 0x0403: "FTDI", 0x10C4: "CP210x", 0x239A: "Adafruit"}


class SerialSetupError(RuntimeError):
    """Port discovery / opening / handshake problems that the user must fix (not retried silently)."""


class LinkState(enum.Enum):
    STOPPED = "STOPPED"
    CONNECTING = "CONNECTING"
    HANDSHAKE = "HANDSHAKE"
    READY = "READY"
    RECONNECTING = "RECONNECTING"
    FAULT = "FAULT"


@dataclass
class _Command:
    seq: int
    x: float
    y1: float
    y2: float
    t_publish: float


@dataclass
class CalResult:
    """Outcome of one calibration move. ``ok`` only when the firmware ACKNOWLEDGED it and then reported DONE with its
    outputs at the commanded angles. Nothing here is inferred from having sent the packet."""
    ok: bool
    target: Tuple[float, float, float, float]
    reported: Optional[Tuple[float, float, float, float]] = None      # ACTUAL outputs from the D line (deg, trig -1 = none)
    ack_ms: Optional[float] = None                                    # send -> A
    done_ms: Optional[float] = None                                   # send -> D
    reason: str = ""
    tx: str = ""
    rx: List[str] = dataclasses.field(default_factory=list)


@dataclass
class LinkStats:
    state: LinkState = LinkState.STOPPED
    port: str = ""
    packets_sent: int = 0
    bytes_sent: int = 0
    commands_published: int = 0
    commands_dropped: int = 0          # overwritten before they were sent (latest-wins)
    angles_clamped: int = 0
    write_errors: int = 0
    reconnects: int = 0
    bad_lines: int = 0
    firmware_errors: int = 0
    firmware_rejected: int = 0
    watchdog_trips: int = 0
    send_rate_hz: float = 0.0
    publish_to_write_ms: float = float("nan")      # software latency inside this component
    ping_rtt_ms: float = float("nan")              # PC -> Arduino -> PC (no servo motion involved)
    last_status: Optional[proto.Status] = None
    last_status_age_s: float = float("inf")
    healthy: bool = False


# --------------------------------------------------------------------------- port discovery
def list_serial_ports() -> List[Tuple[str, str, Optional[int], str]]:
    """[(device, description, vid, hwid)] for every serial port the OS reports."""
    from serial.tools import list_ports
    return [(p.device, p.description or "", p.vid, p.hwid or "") for p in list_ports.comports()]


def find_arduino_port() -> str:
    ports = list_serial_ports()
    cands = [p for p in ports if p[2] in ARDUINO_VIDS or "arduino" in p[1].lower() or "ch340" in p[1].lower()]
    listing = "\n".join(f"    {d}  {desc}  (VID {vid:04X})" if vid else f"    {d}  {desc}" for d, desc, vid, _ in ports) or "    (none)"
    if len(cands) == 1:
        return cands[0][0]
    if not cands:
        raise SerialSetupError("SERIAL_PORT='auto' found no Arduino-like serial port. Plug the Arduino in or set SERIAL_PORT=COMx.\n"
                               f"  Ports seen:\n{listing}")
    raise SerialSetupError("SERIAL_PORT='auto' is ambiguous (several Arduino-like ports). Set SERIAL_PORT=COMx explicitly.\n"
                           f"  Ports seen:\n{listing}")


def open_pyserial(port: str, baud: int) -> Any:
    import serial
    # timeout=0 -> non-blocking reads; write_timeout stops a dead device from blocking us forever
    return serial.Serial(port, baud, timeout=0, write_timeout=0.5)


# --------------------------------------------------------------------------- safe latency test
def ping_test(cfg: Config, port: Optional[str] = None, count: int = 200, interval_s: float = 0.02,
              factory: Optional[Callable[[str, int], Any]] = None) -> Dict[str, Any]:
    """Measure Arduino round-trip time with PING packets only. This function can never send a motion packet,
    so it is safe to run with the servos connected."""
    name = port or (find_arduino_port() if cfg.serial_port.lower() == "auto" else cfg.serial_port)
    ser = (factory or open_pyserial)(name, cfg.baud_rate)
    reader = proto.LineReader()
    try:
        deadline = time.perf_counter() + cfg.serial_handshake_timeout_s
        next_ask = time.perf_counter() + 2.0
        hello: Optional[proto.Hello] = None
        while time.perf_counter() < deadline and hello is None:
            for line in reader.feed(ser.read(256) if ser.in_waiting else b""):
                try:
                    m = proto.parse_line(line)
                except proto.ProtocolError:
                    continue
                if isinstance(m, proto.Hello):
                    hello = m
            if hello is None and time.perf_counter() >= next_ask:
                ser.write(proto.encode_hello())
                next_ask = time.perf_counter() + 0.5
            time.sleep(0.005)
        if hello is None:
            raise SerialSetupError(f"no RAVAN firmware answered on {name}")
        rtts: List[float] = []
        lost = 0
        for i in range(count):
            seq = i % proto.SEQ_MOD
            t0 = time.perf_counter()
            ser.write(proto.encode_ping(seq))
            got = False
            while time.perf_counter() - t0 < 0.5 and not got:
                if ser.in_waiting:
                    for line in reader.feed(ser.read(256)):
                        try:
                            m = proto.parse_line(line)
                        except proto.ProtocolError:
                            continue
                        if isinstance(m, proto.Pong) and m.seq == seq:
                            rtts.append((time.perf_counter() - t0) * 1000.0)
                            got = True
                else:
                    time.sleep(0.0002)
            lost += 0 if got else 1
            time.sleep(interval_s)
        s = sorted(rtts)
        pick = lambda q: s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")
        return {"port": name, "firmware": hello.firmware, "sent": count, "lost": lost,
                "min_ms": s[0] if s else float("nan"), "mean_ms": sum(s) / len(s) if s else float("nan"),
                "p50_ms": pick(0.5), "p95_ms": pick(0.95), "p99_ms": pick(0.99), "max_ms": s[-1] if s else float("nan")}
    finally:
        try:
            ser.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- controller
class ServoController:
    PING_PERIOD_S = 0.5

    def __init__(self, cfg: Config, port_factory: Optional[Callable[[str, int], Any]] = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.cfg = cfg
        self._factory = port_factory or open_pyserial
        self._clock = clock
        self._slot: LatestSlot[_Command] = LatestSlot()
        self._seq = 0
        self._thread: Optional[threading.Thread] = None
        self._halt = threading.Event()
        self._wake = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._motion_enabled = False
        self._hold_requested = False
        self._stats = LinkStats()
        self._epoch = 0
        self._fatal: Optional[str] = None
        self._rate = RateCounter(2.0)
        self._pub_to_write = RollingStat(200)
        self._rtt = RollingStat(50)
        self._port: Any = None
        self._port_name = ""
        self._firmware: Optional[proto.Hello] = None
        self._sent_at: Dict[int, float] = {}
        self._last_status_time = 0.0
        self._last_err_log = 0.0
        self.on_state_change: Optional[Callable[[LinkState], None]] = None
        self.extra_tx: Deque[bytes] = collections.deque(maxlen=16)       # trigger packets etc., sent on the I/O thread
        self._last_sent: Optional[Tuple[float, float, float]] = None
        self._ping_seq = 0
        self._wd_flag = False
        self._cal_lock = threading.Lock()
        self._cal_pending: Dict[int, Dict[str, Any]] = {}
        self.on_wire: Optional[Callable[[str, str], None]] = None        # (direction, text): start-up console only

    # ------------------------------------------------------------------ public API (thread-safe, non-blocking)
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ServoController already started")
        self._thread = threading.Thread(target=self._run, name="serial-io", daemon=True)
        self._set_state(LinkState.CONNECTING)
        self._thread.start()

    def wait_ready(self, timeout: float) -> bool:
        """Block (startup only!) until the handshake completed, a fatal setup error occurred, or timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._ready.wait(0.05):
                return True
            if self._fatal:
                raise SerialSetupError(self._fatal)
        return False

    @property
    def fatal_error(self) -> Optional[str]:
        return self._fatal

    @property
    def link_epoch(self) -> int:
        """Increments every time the link (re)completes its handshake: the pipeline must re-sync servo positions."""
        return self._epoch

    @property
    def state(self) -> LinkState:
        return self._stats.state

    @property
    def firmware(self) -> Optional[proto.Hello]:
        return self._firmware

    def set_motion_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._motion_enabled and not enabled:
                self._hold_requested = True          # tell the firmware to stop slewing right now
            self._motion_enabled = enabled
        self._wake.set()

    @property
    def motion_enabled(self) -> bool:
        return self._motion_enabled

    def publish(self, angles: ServoAngles, t_publish: Optional[float] = None) -> None:
        """Newest target wins; a previous unsent target is discarded. Never blocks, never raises on a dead link."""
        self._seq = (self._seq + 1) % proto.SEQ_MOD
        self._slot.put(_Command(self._seq, angles.x, angles.y1, angles.y2, t_publish if t_publish is not None else self._clock()))
        self._wake.set()

    def request_hold(self) -> None:
        with self._lock:
            self._hold_requested = True
        self._wake.set()

    def send_trigger(self, angle_deg: float) -> bool:
        """Queue a trigger-servo target (firmware must be built with ENABLE_TRIGGER_SERVO). Non-blocking."""
        fw = self._firmware
        if fw is None or not fw.trigger_enabled or self._stats.state is not LinkState.READY:
            return False
        try:
            self._seq = (self._seq + 1) % proto.SEQ_MOD
            self.extra_tx.append(proto.encode_trigger(self._seq, angle_deg))
        except proto.ProtocolError as exc:
            log.error("refusing trigger command: %s", exc)
            return False
        self._wake.set()
        return True

    @property
    def supports_calibration(self) -> bool:
        fw = self._firmware
        return fw is not None and proto.firmware_supports_calibration(fw.firmware)

    def calibrate_move(self, x: float, y1: float, y2: float, trig: float, timeout_s: float = 2.0,
                       abort: Optional[threading.Event] = None) -> CalResult:
        """START-UP SELF-TEST ONLY (blocks the caller). Sends one C packet and waits for the firmware's A (accepted) and
        D (outputs settled) replies. ``ok`` requires both, and the reported outputs must equal the command (0.1 deg)."""
        target = (x, y1, y2, trig)
        if not self.supports_calibration:
            fw = self._firmware.firmware if self._firmware else "none"
            return CalResult(False, target, reason=f"firmware {fw} has no move confirmation (flash 2.1.0)")
        if self._stats.state is not LinkState.READY:
            return CalResult(False, target, reason=f"serial link {self._stats.state.value.lower()}")
        c = self.cfg
        if not (c.servo_x_min <= x <= c.servo_x_max and c.servo_y1_min <= y1 <= c.servo_y1_max
                and c.servo_y2_min <= y2 <= c.servo_y2_max):
            return CalResult(False, target, reason="calibration target outside the configured servo limits")
        with self._cal_lock:
            self._seq = (self._seq + 1) % proto.SEQ_MOD
            seq = self._seq
            entry: Dict[str, Any] = {"ack": threading.Event(), "done": threading.Event(), "t0": self._clock(), "msg": None,
                                     "t_ack": None, "t_done": None, "rx": []}
            self._cal_pending[seq] = entry
        try:
            pkt = proto.encode_calibrate(seq, x, y1, y2, trig)
        except proto.ProtocolError as exc:
            self._cal_pending.pop(seq, None)
            return CalResult(False, target, reason=str(exc))
        tx = pkt.decode("ascii").strip()
        self._wire("TX", tx)
        entry["t0"] = self._clock()
        self.extra_tx.append(pkt)
        self._wake.set()
        end = time.monotonic() + timeout_s
        try:
            while time.monotonic() < end and not entry["done"].is_set():
                if abort is not None and abort.is_set():
                    return CalResult(False, target, reason="aborted", tx=tx, rx=entry["rx"])
                entry["done"].wait(0.01)
            ack_ms = (entry["t_ack"] - entry["t0"]) * 1000.0 if entry["t_ack"] else None
            if not entry["ack"].is_set():
                return CalResult(False, target, reason="no acknowledgement from the Arduino", tx=tx, rx=entry["rx"])
            if not entry["done"].is_set():
                return CalResult(False, target, ack_ms=ack_ms, reason="Arduino accepted the move but never confirmed it",
                                 tx=tx, rx=entry["rx"])
            m: proto.CalDone = entry["msg"]
            rep = (m.x / 10.0, m.y1 / 10.0, m.y2 / 10.0, m.trig / 10.0 if m.trig >= 0 else -1.0)
            done_ms = (entry["t_done"] - entry["t0"]) * 1000.0
            want = [proto.deg_to_wire(v) for v in target]
            got = [m.x, m.y1, m.y2] + ([m.trig] if m.trig >= 0 else [])
            if got != want[:len(got)]:
                return CalResult(False, target, rep, ack_ms, done_ms, reason=f"Arduino reports outputs {rep} instead of {target}",
                                 tx=tx, rx=entry["rx"])
            return CalResult(True, target, rep, ack_ms, done_ms, tx=tx, rx=entry["rx"])
        finally:
            with self._cal_lock:
                self._cal_pending.pop(seq, None)

    def _wire(self, direction: str, text: str) -> None:
        cb = self.on_wire
        if cb is not None:
            try:
                cb(direction, text)
            except Exception:                               # pragma: no cover
                pass

    def stats(self) -> LinkStats:
        s = self._stats
        now = self._clock()
        s.commands_published = self._slot.total
        s.commands_dropped = self._slot.dropped
        s.send_rate_hz = self._rate.rate(now)
        s.publish_to_write_ms = self._pub_to_write.mean
        s.ping_rtt_ms = self._rtt.mean
        s.last_status_age_s = now - self._last_status_time if self._last_status_time else float("inf")
        s.healthy = s.state is LinkState.READY and s.last_status_age_s < self.cfg.telemetry_timeout_s
        return s

    @property
    def healthy(self) -> bool:
        return self.stats().healthy

    def stop(self, join_timeout: float = 2.0) -> None:
        """Stop the I/O thread, tell the firmware to hold, close the port. Safe to call repeatedly."""
        self._halt.set()
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(join_timeout)
            if t.is_alive():
                log.error("serial thread did not stop within %.1fs", join_timeout)
        self._set_state(LinkState.STOPPED)

    # ------------------------------------------------------------------ internals
    def _set_state(self, s: LinkState) -> None:
        if self._stats.state is s:
            return
        self._stats.state = s
        log.info("serial link: %s", s.value)
        cb = self.on_state_change
        if cb:
            try:
                cb(s)
            except Exception:                               # pragma: no cover
                log.exception("on_state_change callback failed")

    def _resolve_port(self) -> str:
        name = self.cfg.serial_port
        return find_arduino_port() if name.lower() == "auto" else name

    def _run(self) -> None:
        backoff = self.cfg.serial_reconnect_interval_s
        while not self._halt.is_set():
            try:
                self._connect_and_serve()
            except SerialSetupError as exc:                 # configuration problem: do not loop forever
                self._fatal = str(exc)
                log.error("serial setup error: %s", exc)
                self._set_state(LinkState.FAULT)
                return
            except Exception as exc:                        # link failure (cable pulled, write timeout, ...)
                self._stats.write_errors += 1
                log.error("serial link failure: %s", exc)
            finally:
                self._close_port()
            if self._halt.is_set():
                break
            self._ready.clear()
            if not self.cfg.serial_reconnect:
                self._fatal = "serial link lost and SERIAL_RECONNECT is false"
                self._set_state(LinkState.FAULT)
                return
            self._set_state(LinkState.RECONNECTING)
            if self._halt.wait(backoff):
                break
        self._set_state(LinkState.STOPPED)

    def _close_port(self) -> None:
        p, self._port = self._port, None
        if p is not None:
            try:
                p.close()
            except Exception:
                pass

    def _connect_and_serve(self) -> None:
        cfg = self.cfg
        name = self._resolve_port()
        self._port_name = self._stats.port = name
        self._set_state(LinkState.CONNECTING if self._epoch == 0 else LinkState.RECONNECTING)
        try:
            port = self._factory(name, cfg.baud_rate)
        except Exception as exc:
            if self._epoch == 0:
                raise SerialSetupError(f"cannot open serial port {name}: {exc}\n"
                                       f"  (is the Arduino IDE serial monitor open? wrong COM port? try --list-ports)") from exc
            raise
        self._port = port
        reader = proto.LineReader()
        self._set_state(LinkState.HANDSHAKE)
        hello = self._handshake(port, reader)
        self._firmware = hello
        self._verify_limits(hello)
        self._epoch += 1
        if self._epoch > 1:
            self._stats.reconnects += 1
        self._last_status_time = self._clock()
        self._set_state(LinkState.READY)
        self._ready.set()
        self._serve(port, reader)

    def _handshake(self, port: Any, reader: proto.LineReader) -> proto.Hello:
        """Wait for the firmware banner (the Arduino resets when the port opens), asking again if it is late."""
        deadline = self._clock() + self.cfg.serial_handshake_timeout_s
        next_ask = self._clock() + 2.0              # an Uno needs ~1.5-2 s after the reset
        while self._clock() < deadline and not self._halt.is_set():
            data = port.read(256) if port.in_waiting else b""
            for line in reader.feed(data):
                try:
                    msg = proto.parse_line(line)
                except proto.ProtocolError:
                    continue                          # boot noise / bootloader chatter
                if isinstance(msg, proto.Hello):
                    problem = proto.hello_expected_limits(msg)
                    if problem:
                        raise SerialSetupError(f"incompatible firmware: {problem}. Flash firmware/RAVAN_Servo from this project.")
                    log.info("firmware %s protocol %d, limits(deg) X%s Y1%s Y2%s trigger=%s", msg.firmware, msg.protocol,
                             *[f"{lo:.1f}-{hi:.1f}" for lo, hi in msg.limits_deg()], msg.trigger_enabled)
                    return msg
            now = self._clock()
            if now >= next_ask:
                port.write(proto.encode_hello())
                next_ask = now + 0.5
            time.sleep(0.01)
        raise SerialSetupError(f"no RAVAN firmware answered on {self._port_name} within {self.cfg.serial_handshake_timeout_s:.0f}s. "
                               "Is firmware/RAVAN_Servo flashed (not the old 'Servo control.ino')? Is another program using the port?")

    def _verify_limits(self, hello: proto.Hello) -> None:
        c = self.cfg
        mine = ((c.servo_x_min, c.servo_x_max), (c.servo_y1_min, c.servo_y1_max), (c.servo_y2_min, c.servo_y2_max))
        for name, (lo, hi), (flo, fhi) in zip(("X", "Y1", "Y2"), mine, hello.limits_deg()):
            if lo < flo - 1e-6 or hi > fhi + 1e-6:
                raise SerialSetupError(
                    f"configured SERVO_{name} limits {lo}..{hi} deg exceed the firmware hard limits {flo}..{fhi} deg. "
                    "Narrow the PC configuration or change the limits in firmware/RAVAN_Servo/RAVAN_Servo.ino and re-flash.")

    def _serve(self, port: Any, reader: proto.LineReader) -> None:
        cfg = self.cfg
        last_seq_seen = 0
        last_send = 0.0
        last_ping = 0.0
        while not self._halt.is_set():
            self._idle(0.002)
            now = self._clock()
            self._drain(port, reader, now)
            if now - self._last_status_time > max(cfg.telemetry_timeout_s * 3.0, 3.0):
                raise ConnectionError("no telemetry from Arduino for too long - link considered dead")

            with self._lock:
                enabled = self._motion_enabled
                hold = self._hold_requested
                self._hold_requested = False
            if hold:
                self._write(port, proto.encode_hold())
            while self.extra_tx:
                self._write(port, self.extra_tx.popleft())

            sent = False
            if enabled and now - last_send >= cfg.min_command_interval_s:
                item = self._slot.get(last_seq_seen, timeout=0)
                if item is not None:
                    last_seq_seen, cmd = item
                    self._send_motion(port, cmd, now)
                    last_send = now
                    sent = True
            # keep-alive when idle; a ping every PING_PERIOD_S even while busy so the latency statistic stays fresh
            idle_for = now - max(last_send, last_ping)
            if (not sent and idle_for >= cfg.keepalive_interval_s) or now - last_ping >= self.PING_PERIOD_S:
                self._ping_seq = (self._ping_seq + 1) % proto.SEQ_MOD
                self._sent_at[self._ping_seq] = now
                self._write(port, proto.encode_ping(self._ping_seq))
                last_ping = now
                if len(self._sent_at) > 64:
                    self._sent_at.clear()
        # clean shutdown: stop the firmware slewing where it is; nothing more is ever sent after this
        try:
            self._write(port, proto.encode_hold())
        except Exception:
            pass

    def _idle(self, max_s: float) -> None:
        """Wait at most ``max_s`` for a publish/stop wake-up.

        Short ``time.sleep`` slices instead of ``Event.wait(timeout)``: on Windows the latter rounds up to the 15.6 ms timer tick
        (measured), which would delay telemetry reads and inflate every round-trip measurement. Worst-case wake latency ~1.5 ms."""
        end = time.perf_counter() + max_s
        while not self._wake.is_set() and time.perf_counter() < end:
            time.sleep(0.0005)
        self._wake.clear()

    def _send_motion(self, port: Any, cmd: _Command, now: float) -> None:
        c = self.cfg
        vals = (cmd.x, cmd.y1, cmd.y2)
        if not all(math.isfinite(v) for v in vals):
            log.error("refusing non-finite servo command %s", vals)
            return
        x = min(max(cmd.x, c.servo_x_min), c.servo_x_max)
        y1 = min(max(cmd.y1, c.servo_y1_min), c.servo_y1_max)
        y2 = min(max(cmd.y2, c.servo_y2_min), c.servo_y2_max)
        if (x, y1, y2) != vals:
            self._stats.angles_clamped += 1
            if now - self._last_err_log > 2.0:
                self._last_err_log = now
                log.warning("servo command %s outside limits, clamped to %s (upstream bug?)", vals, (x, y1, y2))
        pkt = proto.encode_motion(cmd.seq, x, y1, y2)
        self._write(port, pkt)
        self._pub_to_write.add((self._clock() - cmd.t_publish) * 1000.0)
        self._last_sent = (x, y1, y2)

    def _write(self, port: Any, data: bytes) -> None:
        n = port.write(data)                              # raises on disconnect / write timeout -> handled by _run
        self._stats.packets_sent += 1
        self._stats.bytes_sent += len(data)
        self._rate.tick(self._clock())
        if n is not None and n != len(data):
            raise ConnectionError(f"short write {n}/{len(data)}")

    def _drain(self, port: Any, reader: proto.LineReader, now: float) -> None:
        n = port.in_waiting
        if not n:
            return
        for line in reader.feed(port.read(min(n, 512))):
            try:
                msg = proto.parse_line(line)
            except proto.ProtocolError:
                self._stats.bad_lines += 1
                continue
            if isinstance(msg, proto.Status):
                self._stats.last_status = msg
                self._last_status_time = now
                self._stats.firmware_rejected = msg.rejected
                if msg.watchdog and not self._wd_flag:
                    self._stats.watchdog_trips += 1
                self._wd_flag = msg.watchdog
            elif isinstance(msg, proto.Pong):
                self._last_status_time = now
                t0 = self._sent_at.pop(msg.seq, None)
                if t0 is not None:
                    self._rtt.add((now - t0) * 1000.0)
            elif isinstance(msg, proto.Err):
                self._stats.firmware_errors += 1
                if now - self._last_err_log > 1.0:
                    self._last_err_log = now
                    log.warning("firmware reported error: %s", msg.code)
            elif isinstance(msg, proto.Hello):
                self._last_status_time = now
            elif isinstance(msg, (proto.Ack, proto.CalDone)):
                self._last_status_time = now
                with self._cal_lock:
                    entry = self._cal_pending.get(msg.seq)
                if entry is not None:
                    text = line.decode("ascii", "replace")
                    entry["rx"].append(text)
                    self._wire("RX", text)
                    if isinstance(msg, proto.Ack):
                        entry["t_ack"] = now
                        entry["ack"].set()
                    else:
                        entry["msg"] = msg
                        entry["t_done"] = now
                        if entry["t_ack"] is None:
                            entry["t_ack"] = now
                            entry["ack"].set()
                        entry["done"].set()
