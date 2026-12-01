"""Start-up self-test handshake (firmware 2.1.0): C -> A (accepted) -> D (outputs settled), and every way it must NOT say OK."""
import dataclasses

import pytest

import config as C
import protocol as p
from mock_arduino import FirmwareConfig, MockArduino
from servo_controller import ServoController
from tests.test_servo_controller import make


@pytest.fixture
def trig_ctl():
    sc, ports = make(FirmwareConfig(trigger_enabled=True, trig_rest=900))
    sc.start()
    assert sc.wait_ready(5.0)
    yield sc, ports
    sc.stop()


def test_protocol_roundtrip():
    pkt = p.encode_calibrate(7, 90.0, 70.0, 110.0, 75.0)
    assert pkt.startswith(b"C,7,900,700,1100,750*")
    assert p.parse_line(p.frame("A,7").strip()) == p.Ack(7)
    assert p.parse_line(p.frame("D,7,900,700,1100,750,1234").strip()) == p.CalDone(7, 900, 700, 1100, 750, 1234)
    assert p.firmware_supports_calibration("2.1.0") and not p.firmware_supports_calibration("2.0.0")


def test_firmware_confirms_only_after_outputs_settle():
    out = []
    fw = MockArduino(FirmwareConfig(trigger_enabled=True, trig_rest=900), emit=out.append)
    fw.begin(0)
    fw.feed(p.encode_calibrate(3, 90.0, 70.0, 110.0, 90.0), 0)
    assert out[-1].startswith("A,3*")
    t = 0
    while not any(l.startswith("D,") for l in out) and t < 2000:
        t += 20
        fw.tick(t)
    done = [l for l in out if l.startswith("D,")]
    assert done and done[0].startswith("D,3,900,700,1100,900,")
    # 20 deg at 4.8 deg / 20 ms = 5 ticks of travel, then the 200 ms dwell: never confirmed before the output got there
    assert t >= 100 + MockArduino.CAL_DWELL_MS


def test_tilt_move_is_confirmed(trig_ctl):
    sc, ports = trig_ctl
    assert sc.supports_calibration
    r = sc.calibrate_move(90.0, 70.0, 110.0, 90.0)
    assert r.ok, r.reason
    assert r.reported == (90.0, 70.0, 110.0, 90.0)
    assert r.ack_ms is not None and r.done_ms is not None and r.done_ms >= r.ack_ms
    assert ports[0].fw.pos[:3] == [900, 700, 1100]


def test_trigger_test_returns_to_rest(trig_ctl):
    sc, ports = trig_ctl
    assert sc.calibrate_move(90.0, 90.0, 90.0, 75.0).ok
    assert ports[0].fw.pos[3] == 750
    r = sc.calibrate_move(90.0, 90.0, 90.0, 90.0)
    assert r.ok and ports[0].fw.pos[3] == 900


def test_old_firmware_is_never_reported_ok():
    sc, _ = make(FirmwareConfig(fw_version="2.0.0"))
    sc.start()
    try:
        assert sc.wait_ready(5.0)
        r = sc.calibrate_move(90.0, 70.0, 110.0, 90.0)
        assert not r.ok and "2.0.0" in r.reason
    finally:
        sc.stop()


def test_silent_arduino_fails_with_a_reason(trig_ctl):
    sc, ports = trig_ctl
    ports[0].mute(True)
    r = sc.calibrate_move(90.0, 70.0, 110.0, 90.0, timeout_s=0.4)
    assert not r.ok and "acknowledgement" in r.reason


def test_overridden_move_is_not_ok(trig_ctl):
    """A HOLD arriving mid-move makes the firmware report where it actually stopped: the PC must call that a failure."""
    sc, ports = trig_ctl
    fw = ports[0].fw
    orig = fw._dispatch

    def dispatch(line, now):
        orig(line, now)
        if line.startswith("C,"):
            orig(p.frame("K").decode().strip(), now)          # hold immediately: outputs freeze short of the target
    fw._dispatch = dispatch
    r = sc.calibrate_move(130.0, 90.0, 90.0, 90.0)
    assert not r.ok and "instead of" in r.reason


def test_targets_outside_limits_are_refused():
    sc = ServoController(dataclasses.replace(C.Config(), serial_port="MOCK"))
    r = sc.calibrate_move(200.0, 90.0, 90.0, 90.0)
    assert not r.ok
