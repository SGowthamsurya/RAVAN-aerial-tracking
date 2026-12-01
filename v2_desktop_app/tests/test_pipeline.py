"""End-to-end and fault-injection tests of the REAL pipeline (GPU inference, tracker, controller, serial thread) with a MOCK Arduino.
Nothing here can touch hardware. Skipped when CUDA is not usable."""
import dataclasses
import threading
import time

import pytest

import config as C
import mock_arduino
from camera import ListSource
from controller import ControlError
from inference import InferenceError, probe_cuda
from pipeline import (EXIT_CAMERA, EXIT_CONTROL, EXIT_INFERENCE, EXIT_OK, Pipeline, RunOptions)
from servo_controller import LinkState
from tracker import TargetState

OUR_THREADS = ("camera-capture", "vision", "serial-io", "trigger-sequencer", "mock-arduino")


@pytest.fixture(scope="module")
def cuda():
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable: " + rep.error)


@pytest.fixture(scope="module")
def engine(cuda):
    from inference import GPUInference
    eng = GPUInference(dataclasses.replace(C.Config(), warmup_iterations=5))
    eng.warmup((720, 1280))
    yield eng
    eng.close()


@pytest.fixture(scope="module")
def frames(engine):
    from benchmark import load_benchmark_frames
    try:
        return load_benchmark_frames(engine, C.Config(), max_images=6)
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def ports(monkeypatch):
    """Record every MockSerialPort the pipeline creates (so tests can pull the cable)."""
    made = []
    orig = mock_arduino.MockSerialPort

    class Rec(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(mock_arduino, "MockSerialPort", Rec)
    return made


def build(engine, frames, motion=True, fail_after=None, cfg_over=None, fps=30.0, **opt):
    over = dict(trigger_startup_hold_s=0.3)                     # detections are ignored while loading: keep the launch load short here
    over.update(cfg_over or {})
    cfg = dataclasses.replace(C.Config(), park_on_exit=True, serial_reconnect_interval_s=0.2, telemetry_timeout_s=0.5,
                              frame_stall_timeout_s=0.5, **over)

    def src():
        s = ListSource(frames, fps=0, hold=60)
        s.fail_after = fail_after
        return s

    opts = RunOptions(source_factory=src, serial="mock", display=False, paced=True, paced_fps=fps, motion_at_start=motion,
                      engine=engine, **opt)
    p = Pipeline(cfg, opts)
    p.setup()
    return p


def wait_for(cond, timeout=6.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return False


def no_leftover_threads():
    return not [t for t in threading.enumerate() if t.name in OUR_THREADS and t.is_alive()]


def fw(p):
    return p.servo._port.fw


def test_end_to_end_tracks_moves_servos_inside_limits_and_shuts_down_clean(engine, frames, ports):
    p = build(engine, frames)
    p.start_threads()
    cfg = p.cfg
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    assert wait_for(lambda: fw(p).rx > 5)                       # motion packets reached the (mock) firmware
    for _ in range(40):                                         # sample positions: always inside the hard limits
        pos = fw(p).pos
        assert cfg.servo_x_min * 10 - 1 <= pos[0] <= cfg.servo_x_max * 10 + 1
        assert cfg.servo_y1_min * 10 - 1 <= pos[1] <= cfg.servo_y1_max * 10 + 1
        assert abs(pos[1] + pos[2] - 1800) <= 2                  # Y2 = 180 - Y1 at every instant (mirror kept)
        time.sleep(0.02)
    stats_before = p.stats.processed
    assert stats_before > 30
    p.request_stop("test done")
    p.shutdown()
    assert p.exit_code == EXIT_OK and no_leftover_threads()
    p.shutdown()                                                 # idempotent


def test_motion_is_off_by_default_nothing_moves(engine, frames, ports):
    p = build(engine, frames, motion=False)
    p.start_threads()
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    time.sleep(0.8)
    assert fw(p).rx == 0 and fw(p).pos[:3] == [900, 900, 900]
    assert "OFF" in p._motion_text()
    p.request_stop("done")
    p.shutdown()
    assert no_leftover_threads()


def test_operator_toggle_enables_then_disables_immediately(engine, frames, ports):
    p = build(engine, frames, motion=False)
    p.start_threads()
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    p.toggle_motion()
    assert wait_for(lambda: fw(p).rx > 3)
    p.toggle_motion()
    assert wait_for(lambda: not p.servo.motion_enabled)
    time.sleep(0.3)
    n = fw(p).rx
    time.sleep(0.5)
    assert fw(p).rx == n                                         # nothing more after disabling
    p.request_stop("done")
    p.shutdown()


def test_camera_loss_is_fatal_exit_code_and_servos_hold_not_park(engine, frames, ports):
    p = build(engine, frames, fail_after=90)                     # camera dies after 3 s
    p.start_threads()
    assert wait_for(lambda: p._stop.is_set(), 10.0)
    assert p.exit_code == EXIT_CAMERA
    mock_fw = ports[-1].fw                                       # the pipeline drops its port reference at shutdown
    pos_at_fault = list(mock_fw.pos[:3])
    p.shutdown()
    assert no_leftover_threads()
    assert mock_fw.tgt[:3] == mock_fw.pos[:3]                    # held where it was: NOT parked after a fault (PARK_ON_FAULT=false)
    assert abs(mock_fw.pos[0] - pos_at_fault[0]) < 60
    assert mock_fw.pos[:3] != [900, 900, 900] or pos_at_fault == [900, 900, 900]


def test_serial_unplug_goes_safe_idle_stops_motion_then_recovers_and_resyncs(engine, frames, ports):
    p = build(engine, frames)
    p.start_threads()
    assert wait_for(lambda: fw(p).rx > 5)
    first = ports[0]
    first.disconnect()                                           # USB cable pulled
    assert wait_for(lambda: p.servo.state is not LinkState.READY, 2.0)
    assert wait_for(lambda: p.tracker.state is TargetState.SAFE_IDLE, 3.0)
    assert not p.servo.motion_enabled                            # motion gated while unsafe
    rx_old = first.fw.rx
    time.sleep(0.4)
    assert first.fw.rx == rx_old                                 # nothing reaches the dead port
    # the "Arduino" comes back (rebooted to neutral): link re-established, controller re-synchronised, tracking resumes
    assert wait_for(lambda: p.servo.state is LinkState.READY and len(ports) >= 2, 8.0)
    assert wait_for(lambda: p.tracker.state is not TargetState.SAFE_IDLE, 5.0)
    assert wait_for(lambda: ports[-1].fw.rx > 3, 8.0)            # moving again on the NEW link
    assert not p._safe_reasons
    p.request_stop("done")
    p.shutdown()
    assert no_leftover_threads()


def test_transient_inference_error_recovers_but_repeated_ones_are_fatal(engine, frames, ports, monkeypatch):
    p = build(engine, frames, cfg_over=dict(max_inference_errors=4))
    real = p.engine.infer
    state = {"fail": 0}

    def flaky(frame):
        if state["fail"] > 0:
            state["fail"] -= 1
            raise InferenceError("injected CUDA error")
        return real(frame)

    monkeypatch.setattr(p.engine, "infer", flaky)
    p.start_threads()
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    state["fail"] = 2                                            # transient: below the limit
    assert wait_for(lambda: state["fail"] == 0)
    assert wait_for(lambda: p.tracker.state is not TargetState.SAFE_IDLE, 3.0)
    assert not p._stop.is_set() and p.stats.inference_errors == 2
    state["fail"] = 10                                           # persistent
    assert wait_for(lambda: p._stop.is_set(), 6.0)
    assert p.exit_code == EXIT_INFERENCE
    p.shutdown()
    assert no_leftover_threads()


def test_control_fault_is_fatal_not_silent(engine, frames, ports, monkeypatch):
    p = build(engine, frames)

    def boom(*a, **k):
        raise ControlError("non-finite servo angle (injected)")

    monkeypatch.setattr(p.ctrl, "update", boom)
    p.start_threads()
    assert wait_for(lambda: p._stop.is_set(), 8.0)
    assert p.exit_code == EXIT_CONTROL
    p.shutdown()
    assert no_leftover_threads()


def test_normal_exit_parks_servos_at_neutral(engine, frames, ports):
    p = build(engine, frames)
    p.start_threads()
    assert wait_for(lambda: fw(p).rx > 10)
    mock_fw = ports[-1].fw
    moved = list(mock_fw.pos[:3])
    assert moved != [900, 900, 900]
    p.request_stop("operator quit")
    p.shutdown()
    assert abs(mock_fw.pos[0] - 900) <= 15 and abs(mock_fw.pos[1] - 900) <= 15      # ramped back to the neutral pose
    assert abs(mock_fw.pos[1] + mock_fw.pos[2] - 1800) <= 2
    assert no_leftover_threads()


def test_keyboard_interrupt_in_main_loop_still_shuts_down(engine, frames, ports, monkeypatch):
    p = build(engine, frames)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(p, "_main_loop", interrupted)
    code = p.run()
    assert code == EXIT_OK and p._shutdown_done and no_leftover_threads()


def test_run_returns_exit_code_when_stop_requested_from_another_thread(engine, frames, ports):
    p = build(engine, frames)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("code", p.run()))
    t.start()
    time.sleep(1.0)
    p.request_stop("test")
    t.join(8.0)
    assert not t.is_alive() and out["code"] == EXIT_OK and no_leftover_threads()


def test_mock_serial_never_opens_a_real_port(engine, frames, ports, monkeypatch):
    import servo_controller
    called = []
    monkeypatch.setattr(servo_controller, "open_pyserial", lambda *a, **k: called.append(a) or None)
    p = build(engine, frames)
    p.start_threads()
    time.sleep(0.5)
    p.request_stop("x")
    p.shutdown()
    assert called == []


def test_vision_stall_tells_firmware_to_hold(engine, frames, ports, monkeypatch):
    p = build(engine, frames)
    real = p.engine.infer
    gate = threading.Event()

    def hang(frame):
        if gate.is_set():
            time.sleep(1.5)                                      # a GPU hang
        return real(frame)

    monkeypatch.setattr(p.engine, "infer", hang)
    p.start_threads()
    assert wait_for(lambda: fw(p).rx > 5)
    gate.set()
    # drive the main-thread watchdog manually (the real main loop calls it every iteration)
    assert wait_for(lambda: (p._watchdogs() or True) and getattr(p, "_vision_stall_logged", False), 4.0)
    gate.clear()
    p.request_stop("done")
    p.shutdown()


def test_manual_mode_arrows_drive_the_gimbal_tracking_stops_and_a_solution_is_shown(engine, frames, ports):
    p = build(engine, frames, cfg_over=dict(trigger_startup_hold_s=0.3))
    p.start_threads()
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    p.toggle_manual()
    assert wait_for(lambda: p._manual and p.shot.manual)
    time.sleep(0.4)
    x0 = p.ctrl.angles.x
    time.sleep(0.6)
    assert abs(p.ctrl.angles.x - x0) < 0.05                      # no key: the gimbal stays put although a target is in view
    assert wait_for(lambda: p._manual_sol is not None)           # ... and the firing solution for it is computed
    from detections import Detections
    from tracker import TargetObservation
    snap = p._web_snapshot((720, 1280), Detections.empty(), TargetObservation(TargetState.SEARCHING), None, p.ctrl.angles, 1.0, 1.0)
    assert snap["manual"]["on"] is True and set(snap["manual"]) >= {"jog", "ret", "tol", "sol"} and "confirm" in snap["shot"]
    end = time.perf_counter() + 0.8                              # hold RIGHT for 0.8 s (HUD repeat every 60 ms), then release
    while time.perf_counter() < end:
        p._on_key(0x2192, None)
        time.sleep(0.06)
    p._on_key(0x2192 | 0x20000, None)
    time.sleep(0.5)
    turned = p.cfg.servo_x_direction * (p.ctrl.angles.x - x0)    # + = camera turned right
    assert 8.0 < turned < 30.0, turned
    x1 = p.ctrl.angles.x
    time.sleep(0.5)
    assert abs(p.ctrl.angles.x - x1) < 0.05                      # released: stopped
    assert p.shot.shots == 0                                     # manual control never shoots by itself
    p.toggle_manual()
    assert wait_for(lambda: not p._manual)
    p.request_stop("done")
    p.shutdown()
    assert no_leftover_threads()


def test_R_homes_reloads_then_returns_to_the_last_target_pose(engine, frames, ports):
    p = build(engine, frames, cfg_over=dict(trigger_startup_hold_s=1.0, max_servo_speed=200.0))
    p.start_threads()
    assert wait_for(lambda: p.shot is not None and p.shot.locked, 8.0)
    p.shot.toggle_auto(time.perf_counter())                      # no automatic shot during the test
    assert wait_for(lambda: p.tracker.state is TargetState.TRACKING)
    p.toggle_manual()                                            # aim somewhere off-centre by hand, with the target in view
    assert wait_for(lambda: p._manual)
    end = time.perf_counter() + 0.6
    while time.perf_counter() < end:
        p._on_key(0x2190, None)                                  # LEFT
        p._on_key(0x2191, None)                                  # UP
        time.sleep(0.06)
    p._on_key(0x2190 | 0x20000, None)
    p._on_key(0x2191 | 0x20000, None)
    time.sleep(0.6)
    assert wait_for(lambda: p._last_track is not None and time.perf_counter() - p._last_track[0] < 0.5)
    p.request_reload()                                           # loaded: first R only asks for confirmation
    assert p.shot.locked and p._pending_return is None
    p.request_reload()
    assert p.shot.loading and p._pending_return is not None
    pose = p._pending_return
    assert abs(pose[0] - 90.0) > 3 and abs(pose[1] - 90.0) > 3
    assert wait_for(lambda: abs(p.ctrl.angles.x - 90.0) < 0.3 and abs(p.ctrl.angles.y1 - 90.0) < 0.3, 3.0)   # homed to 90 / 90
    assert p.shot.loading                                        # ... during the countdown
    assert wait_for(lambda: p._return_pose is not None, 3.0)     # locked -> going back
    assert wait_for(lambda: p._return_pose is None, 3.0)
    a = p.ctrl.angles
    assert abs(a.x - pose[0]) < 0.5 and abs(a.y1 - pose[1]) < 0.5, (a, pose)
    assert p.shot.locked and p.shot.shots == 0
    p.request_stop("done")
    p.shutdown()
    assert no_leftover_threads()
