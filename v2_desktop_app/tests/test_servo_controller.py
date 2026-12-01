import dataclasses
import time
from typing import List

import pytest

import config as C
from controller import ServoAngles
from mock_arduino import FirmwareConfig, MockSerialPort
from servo_controller import LinkState, SerialSetupError, ServoController

FAST = dict(serial_handshake_timeout_s=3.0, min_command_interval_s=0.01, keepalive_interval_s=0.05,
            serial_reconnect_interval_s=0.1, telemetry_timeout_s=0.5, serial_port="MOCK")


def make(fw_cfg: FirmwareConfig = None, boot_delay=0.02, silent=False, **cfg_over):
    ports: List[MockSerialPort] = []

    def factory(name, baud):
        p = MockSerialPort(fw_cfg, boot_delay_s=boot_delay, send_hello_on_open=not silent)
        if silent:
            p.mute(True)                                     # silent from the very first byte
        ports.append(p)
        return p

    cfg = dataclasses.replace(C.Config(), **{**FAST, **cfg_over})
    sc = ServoController(cfg, port_factory=factory)
    return sc, ports


def wait_for(cond, timeout=3.0, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def ctl():
    sc, ports = make()
    sc.start()
    assert sc.wait_ready(5.0)
    yield sc, ports
    sc.stop()


def test_handshake_then_motion_roundtrip(ctl):
    sc, ports = ctl
    assert sc.state is LinkState.READY and sc.firmware.protocol == 2
    sc.set_motion_enabled(True)
    sc.publish(ServoAngles(120.0, 70.0, 110.0))
    fw = ports[0].fw
    assert wait_for(lambda: fw.tgt[:3] == [1200, 700, 1100])
    assert wait_for(lambda: sc.stats().last_status is not None and sc.healthy)
    assert wait_for(lambda: fw.pos[:3] == [1200, 700, 1100], 3.0)       # slew-limited firmware arrives


def test_motion_disabled_sends_no_motion(ctl):
    sc, ports = ctl
    sc.publish(ServoAngles(150.0, 40.0, 140.0))
    time.sleep(0.3)
    fw = ports[0].fw
    assert fw.rx == 0 and fw.tgt[:3] == [900, 900, 900]
    assert sc.stats().packets_sent > 0                                  # keep-alive pings still flow


def test_disable_sends_hold_to_firmware(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    sc.publish(ServoAngles(170.0, 80.0, 100.0))
    fw = ports[0].fw
    assert wait_for(lambda: fw.pos[0] > 1100)
    sc.set_motion_enabled(False)                                        # operator disables motion mid-move
    assert wait_for(lambda: fw.tgt[0] == fw.pos[0])                     # firmware told to stop where it is
    stopped_at = fw.pos[0]
    time.sleep(0.2)
    assert fw.pos[0] == stopped_at


def test_latest_command_wins_and_publish_never_blocks(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    t0 = time.perf_counter()
    for i in range(2000):
        sc.publish(ServoAngles(90.0 + (i % 50) * 0.1, 80.0, 100.0))
    publish_time = time.perf_counter() - t0
    assert publish_time < 0.25                                          # 2000 publishes: no waiting on serial
    sc.publish(ServoAngles(133.3, 71.1, 108.9))
    fw = ports[0].fw
    assert wait_for(lambda: fw.tgt[:3] == [1333, 711, 1089])            # the NEWEST one is what arrives
    st = sc.stats()
    assert st.commands_dropped > 1000                                   # stale commands were discarded, not queued
    assert st.packets_sent < 400


def test_clamp_is_the_last_line_of_defence(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    cfg = sc.cfg
    sc.publish(ServoAngles(500.0, -50.0, 1e9))
    fw = ports[0].fw
    assert wait_for(lambda: fw.rx >= 1)
    assert fw.tgt[0] == int(cfg.servo_x_max * 10) and fw.tgt[1] == int(cfg.servo_y1_min * 10) and fw.tgt[2] == int(cfg.servo_y2_max * 10)
    assert sc.stats().angles_clamped >= 1


def test_non_finite_commands_are_refused(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    sc.publish(ServoAngles(float("nan"), 80.0, 100.0))
    sc.publish(ServoAngles(100.0, float("inf"), 100.0))
    time.sleep(0.3)
    assert ports[0].fw.rx == 0 and sc.state is LinkState.READY


def test_firmware_limits_narrower_than_config_is_fatal_and_sends_nothing():
    narrow = FirmwareConfig(limits=((900, 1100), (250, 1550), (250, 1550)))        # X only 90..110 deg
    sc, ports = make(narrow)
    sc.start()
    with pytest.raises(SerialSetupError, match="exceed the firmware hard limits"):
        sc.wait_ready(5.0)
    sc.set_motion_enabled(True)
    sc.publish(ServoAngles(100.0, 80.0, 100.0))
    time.sleep(0.2)
    assert ports[0].fw.rx == 0
    sc.stop()
    assert sc.state in (LinkState.STOPPED, LinkState.FAULT)


def test_no_firmware_answer_is_a_clear_error():
    sc, ports = make(silent=True, serial_handshake_timeout_s=1.0)       # e.g. the OLD sketch is flashed
    sc.start()
    with pytest.raises(SerialSetupError, match="no RAVAN firmware"):
        sc.wait_ready(6.0)
    sc.stop()


def test_cannot_open_port_is_a_clear_error():
    def factory(name, baud):
        raise OSError("access denied")
    cfg = dataclasses.replace(C.Config(), **FAST)
    sc = ServoController(cfg, port_factory=factory)
    sc.start()
    with pytest.raises(SerialSetupError, match="cannot open serial port"):
        sc.wait_ready(3.0)
    sc.stop()


def test_disconnect_reconnects_and_bumps_epoch(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    e0 = sc.link_epoch
    ports[0].disconnect()                                                # cable pulled
    assert wait_for(lambda: sc.state is not LinkState.READY, 2.0)
    assert wait_for(lambda: sc.state is LinkState.READY and sc.link_epoch == e0 + 1, 6.0)
    assert sc.stats().reconnects == 1 and len(ports) == 2
    sc.publish(ServoAngles(111.0, 75.0, 105.0))
    assert wait_for(lambda: ports[1].fw.tgt[:3] == [1110, 750, 1050])


def test_publish_never_blocks_or_raises_while_link_is_down(ctl):
    sc, ports = ctl
    ports[0].disconnect()
    wait_for(lambda: sc.state is not LinkState.READY, 2.0)
    t0 = time.perf_counter()
    for i in range(500):
        sc.publish(ServoAngles(100.0, 80.0, 100.0))
    assert time.perf_counter() - t0 < 0.1


def test_telemetry_silence_marks_unhealthy(ctl):
    sc, ports = ctl
    assert wait_for(lambda: sc.healthy)
    ports[0].mute(True)
    assert wait_for(lambda: not sc.healthy, 2.0)
    ports[0].mute(False)
    assert wait_for(lambda: sc.healthy, 2.0)


def test_corrupted_packet_is_rejected_by_firmware_and_next_one_applies(ctl):
    sc, ports = ctl
    sc.set_motion_enabled(True)
    ports[0].corrupt_next_n_bytes(3)
    sc.publish(ServoAngles(130.0, 60.0, 120.0))
    time.sleep(0.15)
    fw = ports[0].fw
    assert fw.tgt[:3] == [900, 900, 900]                               # corrupted packet did NOT move anything
    sc.publish(ServoAngles(131.0, 61.0, 119.0))
    assert wait_for(lambda: fw.tgt[:3] == [1310, 610, 1190])


def test_ping_rtt_is_measured_without_motion(ctl):
    sc, ports = ctl
    assert wait_for(lambda: sc.stats().ping_rtt_ms == sc.stats().ping_rtt_ms, 2.0)   # not NaN
    assert sc.stats().ping_rtt_ms < 50.0
    assert ports[0].fw.rx == 0


def test_trigger_requires_firmware_support(ctl):
    sc, ports = ctl
    assert sc.send_trigger(45.0) is False                                # default firmware has no trigger channel


def test_trigger_works_when_firmware_enables_it():
    sc, ports = make(FirmwareConfig(trigger_enabled=True))
    sc.start()
    assert sc.wait_ready(5.0)
    assert sc.send_trigger(45.0) is True
    assert wait_for(lambda: ports[0].fw.tgt[3] == 450)
    sc.stop()


def test_stop_is_prompt_and_leaves_no_thread_behind(ctl):
    sc, ports = ctl
    t = sc._thread
    t0 = time.perf_counter()
    sc.stop()
    assert time.perf_counter() - t0 < 1.0
    assert not t.is_alive() and sc.state is LinkState.STOPPED
    assert not ports[0].is_open
    n = ports[0].writes
    sc.set_motion_enabled(True)
    sc.publish(ServoAngles(100.0, 80.0, 100.0))                          # after stop nothing may ever be sent again
    time.sleep(0.15)
    assert ports[0].writes == n


def test_auto_port_discovery_messages(monkeypatch):
    import servo_controller as S
    monkeypatch.setattr(S, "list_serial_ports", lambda: [("COM3", "USB Serial Device (CH340)", 0x1A86, "")])
    assert S.find_arduino_port() == "COM3"
    monkeypatch.setattr(S, "list_serial_ports", lambda: [])
    with pytest.raises(SerialSetupError, match="no Arduino-like"):
        S.find_arduino_port()
    monkeypatch.setattr(S, "list_serial_ports", lambda: [("COM3", "Arduino Uno", 0x2341, ""), ("COM4", "CH340", 0x1A86, "")])
    with pytest.raises(SerialSetupError, match="ambiguous"):
        S.find_arduino_port()
