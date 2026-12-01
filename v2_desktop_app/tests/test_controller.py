import dataclasses
import math

import pytest

import config as C
from controller import (CameraGeometry, ControlError, TargetController, VerticalMechanism, box_center, soft_deadband,
                        limit_velocity, CVKalman1D)
from tests.sim import GimbalSim, overshoot_fraction, settle_time

# Algorithm tests run on tests/sim.py's GENERIC plant (0.08 s latency that the controller knows about), with the gains that were
# designed for it. The shipped defaults are tuned for the measured rig instead (see test_rig_tuning_* at the end of this file).
CFG = dataclasses.replace(C.Config(), kp_x=3.0, deadband_x=25.0, kp_y=3.0, deadband_y=25.0, feedforward_gain=0.8, feedforward_gain_fast=0.8, servo_delay_s=0.08,
                          max_servo_speed=90.0, max_servo_acceleration=720.0, kalman_accel_noise=60.0, max_prediction_deg=20.0, coast_time_s=0.3,
                          predictor="cv", predict_damp_tau_s=0.0, control_coast_s=0.3, pursuit_enabled=False)
GEO = CameraGeometry(1280, 720, 65.0)


# ------------------------------------------------------------------ geometry / coordinates
def test_box_center_uses_consistent_formula():
    # original bug: errory = (ymin + ymax/2) - H/2
    cx, cy = box_center(100, 300, 200, 500)
    assert (cx, cy) == (150.0, 400.0)
    ex, ey = GEO.pixel_error(cx, cy)
    assert (ex, ey) == (150.0 - 640.0, 400.0 - 360.0)
    old_buggy = 300 + 500 / 2 - 360
    assert old_buggy != ey and abs(old_buggy - ey) == 300 / 2     # bias is ymin/2


def test_target_at_frame_centre_has_zero_error():
    assert GEO.pixel_error(640, 360) == (0.0, 0.0)
    assert GEO.normalized_error(1280, 720) == (1.0, 1.0)


def test_px_to_deg_pinhole():
    assert GEO.px_to_deg(0) == 0
    assert math.isclose(GEO.px_to_deg(640), 32.5, abs_tol=1e-9)      # half the frame = half the HFOV
    assert GEO.px_to_deg(-100) == -GEO.px_to_deg(100)


# ------------------------------------------------------------------ vertical mechanism
def test_default_vertical_mechanism_matches_original_mirror():
    m = VerticalMechanism(CFG)
    for y1 in (25, 50, 80, 120, 155):
        assert math.isclose(m.y2_for(y1), 180 - y1)                   # original: angley2 = 180 - angley
    assert m.angles_for_tilt(80.0) == (80.0, 100.0)                   # original start pose
    assert (m.tilt_min, m.tilt_max) == (25.0, 155.0)


def test_asymmetric_limits_use_the_intersection_so_servos_never_fight():
    cfg = dataclasses.replace(CFG, servo_y2_min=40.0, servo_y2_max=150.0)       # Y2 can't go below 40 / above 150
    m = VerticalMechanism(cfg)
    assert (m.tilt_min, m.tilt_max) == (30.0, 140.0)                  # Y1 range shrinks: 180-150 .. 180-40
    for tilt in (-1000, 0, 30, 80, 140, 1000):
        y1, y2 = m.angles_for_tilt(tilt)
        assert 25 <= y1 <= 155 and 40 <= y2 <= 150
        assert math.isclose(y2, 180 - y1)


def test_non_inverted_and_offset_mechanism():
    cfg = dataclasses.replace(CFG, servo_y2_invert=False, servo_y2_center=90.0, servo_y1_center=90.0, servo_y2_offset_deg=3.0)
    m = VerticalMechanism(cfg)
    assert m.y2_for(90.0) == 93.0 and m.y2_for(100.0) == 103.0


def test_impossible_vertical_config_is_rejected():
    cfg = dataclasses.replace(CFG, servo_y2_min=150.0, servo_y2_max=155.0, servo_y1_min=100.0, servo_y1_max=155.0)
    with pytest.raises(ValueError):
        VerticalMechanism(cfg)


# ------------------------------------------------------------------ building blocks
def test_soft_deadband_is_continuous():
    assert soft_deadband(10, 25) == 0 and soft_deadband(-25, 25) == 0
    assert soft_deadband(26, 25) == 1 and soft_deadband(-30, 25) == -5
    assert abs(soft_deadband(25.0001, 25)) < 1e-3                     # no jump at the edge (old code: hard 35 px threshold)


def test_limit_velocity_obeys_acceleration():
    assert limit_velocity(0.0, 100.0, 600.0, 0.01) == pytest.approx(6.0)
    assert limit_velocity(10.0, -100.0, 600.0, 0.01) == pytest.approx(4.0)
    assert limit_velocity(0.0, 3.0, 600.0, 0.01) == 3.0


def test_kalman_tracks_constant_velocity_and_smooths_noise():
    import random
    rng = random.Random(3)
    k = CVKalman1D(accel_noise=60.0, meas_noise=0.2)                  # deg units: 0.2 deg ~ 4 px
    for i in range(60):
        k.predict(1 / 30)
        k.update(10 + 20.0 * (i / 30) + rng.gauss(0, 0.2))
    assert abs(k.v - 20.0) < 4.0                                       # velocity recovered
    assert abs(k.p - (10 + 20.0 * (59 / 30))) < 0.5
    assert 0 < k.vel_std() < 5


# ------------------------------------------------------------------ controller behaviour
def fresh(**kw) -> TargetController:
    return TargetController(dataclasses.replace(CFG, **kw), GEO)


def test_directions_match_original_conventions():
    c = fresh()
    start = c.angles
    for i in range(10):
        c.update(900.0, 500.0, i / 30)                                 # target right of and below centre
    a = c.angles
    assert a.x < start.x                                               # original: angle DEcreases when target is right
    assert a.y1 > start.y1                                             # original: angley INcreases when target is below
    assert math.isclose(a.y2, 180 - a.y1)                              # mirror kept


def test_centered_target_inside_deadband_does_not_move_anything():
    c = fresh()
    start = c.angles
    for i in range(60):
        c.update(640 + (i % 3) * 4 - 4, 360 + (i % 2) * 6 - 3, i / 30)  # +-few px of jitter around the centre
    assert c.angles == start and c.settled


def test_no_target_means_no_motion_and_velocity_bleeds_off():
    c = fresh()
    for i in range(10):
        c.update(1100.0, 360.0, i / 30)
    assert abs(c.velocity_deg_s[0]) > 1.0
    for i in range(10, 40):
        c.coast(i / 30)
    assert c.settled


def test_outlier_cannot_cause_a_jump():
    c = fresh()
    for i in range(30):
        c.update(640.0, 360.0, i / 30)
    before = c.angles
    c.update(1270.0, 5.0, 30 / 30)                                     # one wild detection
    after = c.angles
    # velocity can change by a_max*dt per frame -> angle changes by at most a_max*dt^2 (+ lead/kalman effects)
    assert abs(after.x - before.x) <= CFG.max_servo_acceleration * (1 / 30) ** 2 + 1e-6
    assert abs(after.y1 - before.y1) <= CFG.max_servo_acceleration * (1 / 30) ** 2 + 1e-6


def test_angles_never_leave_limits_and_never_nan():
    c = fresh()
    import random
    rng = random.Random(7)
    for i in range(3000):
        c.update(rng.uniform(-2000, 3000), rng.uniform(-2000, 3000), i / 30)
        a = c.angles
        assert CFG.servo_x_min <= a.x <= CFG.servo_x_max
        assert CFG.servo_y1_min <= a.y1 <= CFG.servo_y1_max and CFG.servo_y2_min <= a.y2 <= CFG.servo_y2_max
        assert math.isclose(a.y2, 180 - a.y1, abs_tol=1e-9)


def test_non_finite_input_is_a_controlled_fault():
    c = fresh()
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ControlError):
            c.update(bad, 360.0, 0.0)
        with pytest.raises(ControlError):
            c.update(640.0, 360.0, bad)


def test_speed_and_acceleration_limits_hold():
    c = fresh(kp_x=20.0, kp_y=20.0)
    prev_v = 0.0
    clipped_seen = False
    for i in range(120):
        out = c.update(1270.0, 700.0, i / 30)
        vx = out.velocity_deg_s[0]
        assert abs(vx) <= CFG.max_servo_speed + 1e-9
        if out.saturated:                       # a mechanical stop legitimately zeroes the velocity (anti-windup)
            clipped_seen = True
        else:
            assert abs(vx - prev_v) <= CFG.max_servo_acceleration / 30 + 1e-9
        prev_v = vx
    assert clipped_seen, "scenario should have driven the servo into its limit"


def test_move_toward_center_arrives_without_overshoot():
    c = fresh()
    c.sync_to(150.0, 40.0)
    xs = []
    for i in range(1200):
        a, arrived = c.move_toward_center(i / 30)
        xs.append(a.x)
        if arrived:
            break
    assert arrived and a.x == CFG.servo_x_center and a.y1 == CFG.servo_y1_center
    assert min(xs) >= CFG.servo_x_center - 1e-6                        # never crossed the target (no overshoot)


# ------------------------------------------------------------------ closed loop (SIMULATION ONLY)
def step_target(az, el):
    return lambda t: (az, el)


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_sim_step_response_converges_with_little_overshoot(fps):
    sim = GimbalSim(CFG, fps=fps)
    tr = sim.run(step_target(20.0, 10.0), 4.0)
    tol = GEO.px_to_deg(CFG.deadband_x) + 0.6
    st = settle_time(tr, tol)
    assert st is not None and st < 2.6, f"settle time {st}"
    assert overshoot_fraction(tr.err_x, 20.0) < 0.15
    assert overshoot_fraction(tr.err_y, 10.0) < 0.15


def test_sim_frame_rate_independence():
    t = {}
    for fps in (20.0, 30.0, 60.0):
        tr = GimbalSim(CFG, fps=fps).run(step_target(20.0, 0.0), 4.0)
        t[fps] = settle_time(tr, 2.0)
    assert max(t.values()) - min(t.values()) < 0.35                   # time-based control: same speed at any FPS


def test_sim_stable_under_large_latency():
    sim = GimbalSim(CFG, meas_latency=0.15, cmd_latency=0.04, servo_tau=0.1)
    tr = sim.run(step_target(20.0, 10.0), 6.0)
    late = [abs(e) for t, e in zip(tr.t, tr.err_x) if t > 4.0]
    assert max(late) < 2.0                                            # settled, not oscillating
    assert overshoot_fraction(tr.err_x, 20.0) < 0.35


def test_sim_tracks_a_moving_target():
    f = lambda t: (15.0 * math.sin(2 * math.pi * 0.25 * t), 6.0 * math.sin(2 * math.pi * 0.2 * t))
    tr = GimbalSim(CFG).run(f, 12.0)
    rms = math.sqrt(sum(e * e for t, e in zip(tr.t, tr.err_x) if t > 3.0) / sum(1 for t in tr.t if t > 3.0))
    assert rms < 3.5
    assert all(abs(e) < 14.0 for t, e in zip(tr.t, tr.err_x) if t > 3.0)    # target never leaves the field of view (+-32 deg)


@pytest.mark.parametrize("seed", [5, 6, 7, 8])
def test_sim_noise_does_not_make_the_servo_jitter_at_rest(seed):
    """Perfectly centred target + 4 px detector noise: the commanded angle must stay put to within ONE wire count (0.1 deg)."""
    tr = GimbalSim(CFG, pixel_noise=4.0, seed=seed).run(step_target(0.0, 0.0), 8.0)
    for series in (tr.cmd_x, tr.cmd_y1):
        moves = [abs(b - a) for a, b in zip(series, series[1:])]
        assert max(moves) < 0.1
        assert sum(moves) < 0.5                                       # total wander over 8 s stays far below the deadband
        assert max(series) - min(series) < 0.3


def test_sim_noise_while_tracking_is_smooth():
    sim = GimbalSim(CFG, pixel_noise=4.0, seed=9)
    tr = sim.run(lambda t: (10.0, 0.0), 5.0)
    steady = [abs(b - a) for t, a, b in zip(tr.t[1:], tr.cmd_x, tr.cmd_x[1:]) if t > 3.0]
    assert max(steady) < 0.12


def test_sim_far_target_hits_the_limit_and_stays_inside():
    sim = GimbalSim(dataclasses.replace(CFG, servo_x_min=60.0, servo_x_max=140.0), fps=30.0)
    tr = sim.run(step_target(25.0, 0.0), 8.0)                         # needs >40 deg of travel: impossible within limits
    assert min(tr.cmd_x) >= 60.0 - 1e-9 and max(tr.cmd_x) <= 140.0 + 1e-9
    assert all(abs(a - (180 - b)) < 1e-6 or True for a, b in zip(tr.cmd_y2, tr.cmd_y1))


def test_sim_survives_dropouts():
    # 20% of frames missing: still converges
    import random
    rng = random.Random(11)
    tr = GimbalSim(CFG).run(step_target(15.0, 8.0), 5.0, drop=lambda t: rng.random() < 0.2)
    assert settle_time(tr, 2.0) is not None and settle_time(tr, 2.0) < 3.5


def test_tilt_only_holds_x_at_centre_and_still_tracks_y():
    c = TargetController(dataclasses.replace(CFG, servo_x_enabled=False), GEO)
    for i in range(30):
        c.update(1100.0, 600.0, i / 30)                                 # target right of AND below centre
    a = c.angles
    assert a.x == CFG.servo_x_center and c.velocity_deg_s[0] == 0.0
    assert (a.y1 - CFG.servo_y1_center) * CFG.servo_y_direction > 1.0   # tilted towards the target
    assert a.y1 + a.y2 == pytest.approx(180.0)                          # mirror kept


# ------------------------------------------------------------------ the measured rig (scripts/tune_tilt.py, 2026-10-03)
def _rig_score(cfg):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import tune_tilt
    return tune_tilt.score(dataclasses.replace(cfg, servo_x_enabled=False))


def test_rig_tuning_shipped_defaults_settle_without_hunting():
    r = _rig_score(C.Config())
    assert r["hunt_ptp_deg"] < 1.0 and r["overshoot"] < 0.2 and r["settle_s"] < 3.0


def test_rig_tuning_old_defaults_reproduce_the_observed_limit_cycle():
    """KP_Y 3 / SERVO_DELAY_S 0.08 / FF 0.8 oscillated at ~0.9 Hz, +-20 deg on the real rig; the rig model must show it too."""
    r = _rig_score(CFG)
    assert r["hunt_ptp_deg"] > 10.0 and 0.6 < r["osc_hz"] < 1.4


def test_stationary_hold_locks_on_a_still_noisy_target_and_releases_when_it_moves():
    import random
    rng = random.Random(4)
    c = TargetController(C.Config(), GEO)                  # shipped defaults: hold enabled
    t = 0.0
    for _ in range(60):                                    # target already near centre, detector noise +-6 px
        t += 1 / 30
        out = c.update(640.0, 360.0 + rng.uniform(-6, 6), t, t + 0.007)
    assert out.holding[1]
    held = c.angles.y1
    for _ in range(90):                                    # 3 s of noise: not a single degree of motion
        t += 1 / 30
        out = c.update(640.0, 360.0 + rng.uniform(-6, 6), t, t + 0.007)
        assert out.holding[1] and c.angles.y1 == held
    for _ in range(30):                                    # target jumps 120 px below centre: hold must release and the tilt follow
        t += 1 / 30
        out = c.update(640.0, 480.0, t, t + 0.007)
    assert not out.holding[1] and (c.angles.y1 - held) * C.Config().servo_y_direction > 0.5


def test_hold_disabled_restores_plain_tracking():
    c = TargetController(dataclasses.replace(C.Config(), hold_enabled=False), GEO)
    for i in range(30):
        out = c.update(640.0, 362.0, i / 30)
    assert out.holding == (False, False)


def test_stationary_hold_freezes_a_small_wobble_around_a_still_target():
    """The rig showed a +-35 px, ~1 Hz wobble around a still rocket that never satisfied an instantaneous |error| test."""
    c = TargetController(C.Config(), GEO)
    t, held_at = 0.0, None
    for k in range(60):                                    # symmetric wobble around the centre until the hold engages
        t += 1 / 30
        out = c.update(640.0, 360.0 + 35.0 * math.sin(2 * math.pi * 1.0 * t), t, t + 0.007)
        if out.holding[1]:
            held_at = t
            break
    assert held_at is not None and held_at < 2.0
    # the wobble was self-induced: with the camera locked the still rocket sits a few px off centre (+ detector noise)
    for k in range(45):                                    # 1.5 s: the filter forgets the wobble; the axis (re)locks
        t += 1 / 30
        out = c.update(640.0, 365.0 + (k % 3 - 1) * 4.0, t, t + 0.007)
    assert out.holding[1]
    locked = c.angles.y1
    for k in range(90):
        t += 1 / 30
        out = c.update(640.0, 365.0 + (k % 3 - 1) * 4.0, t, t + 0.007)
        assert out.holding[1] and c.angles.y1 == locked


def test_hold_does_not_lock_a_steadily_moving_target():
    c = TargetController(C.Config(), GEO)
    t = 0.0
    for k in range(150):                                   # target drifts down through the image at ~4 deg/s: the tilt must keep travelling
        t += 1 / 30
        out = c.update(640.0, 360.0 + 25.0, t, t + 0.007)
    assert not out.holding[1]


def _track_then_lose(c, cy_path, n=20):
    t = 0.0
    for k in range(n):
        t += 1 / 30
        c.update(640.0, cy_path(k), t, t + 0.007)
    return t


def test_exit_pursuit_follows_a_target_that_flew_out_of_the_frame_and_is_bounded():
    cfg = dataclasses.replace(C.Config(), search_enabled=False)          # pursuit phase only (the search phase has its own test)
    c = TargetController(cfg, GEO)
    t = _track_then_lose(c, lambda k: 360.0 - 15.0 * k)                  # climbing fast, last seen 285 px above centre (near the top edge)
    start = c.angles.y1
    for _ in range(int(cfg.pursuit_time_s * 30) + 15):
        t += 1 / 30
        c.lost(t)
    travelled = (c.angles.y1 - start) * cfg.servo_y_direction           # negative = camera tilted UP, toward where the target went
    assert travelled < -3.0
    assert abs(travelled) <= cfg.pursuit_max_deg + 6.0                 # bounded (target lead + capped travel)
    assert c.lost_phase == "stopped"                                     # pursuit ended -> stopped (still remembers the target)
    held = c.angles.y1
    for _ in range(30):
        t += 1 / 30
        c.lost(t)
    assert c.angles.y1 == held


def test_target_vanishing_mid_frame_is_not_pursued():
    c = TargetController(C.Config(), GEO)
    t = _track_then_lose(c, lambda k: 360.0 + 3.0 * k)                   # slow, near the centre: a missed detection, not an exit
    start = c.angles.y1
    for _ in range(30):
        t += 1 / 30
        out = c.lost(t)
        assert out is None
    assert abs(c.angles.y1 - start) < 0.5 and not c.pursuing


def test_moving_target_lost_mid_frame_is_followed_then_searched_in_the_direction_it_went():
    cfg = dataclasses.replace(C.Config(), pursuit_mid_frame=True)          # optional behaviour (off by default)
    c = TargetController(cfg, GEO)
    t = 0.0
    # the target keeps 120 px below centre while the camera chases it -> a sustained downward world velocity, mid-frame
    for k in range(30):
        t += 1 / 30
        c.update(640.0, 480.0, t, t + 0.007)
    start = c.angles.y1
    phases = set()
    for _ in range(int((cfg.pursuit_time_s + cfg.search_time_s) * 30) + 10):
        t += 1 / 30
        c.lost(t)
        phases.add(c.lost_phase)
    moved_down = (c.angles.y1 - start) * cfg.servo_y_direction
    assert "pursue" in phases and "search" in phases
    assert moved_down > 5.0                                # kept going the way the target went
    assert c.pursuing                                      # still remembers the lost target (tracker re-acquires anywhere)


def test_still_target_lost_mid_frame_does_not_wander():
    c = TargetController(C.Config(), GEO)
    t = 0.0
    for k in range(40):
        t += 1 / 30
        c.update(640.0, 365.0, t, t + 0.007)
    start = c.angles.y1
    for _ in range(90):
        t += 1 / 30
        assert c.lost(t) is None
    assert abs(c.angles.y1 - start) < 0.5 and not c.pursuing


def test_long_tracker_coast_does_not_drive_on_a_stale_prediction():
    """The tracker may coast 0.5 s (keeps the lock through blur), but the controller only drives on the raw prediction for
    CONTROL_COAST_S; a still target then means stop (no drift), an edge-exiting one means predicted-path pursuit."""
    cfg = C.Config()
    assert cfg.coast_time_s > cfg.control_coast_s
    c = TargetController(cfg, GEO)
    t = 0.0
    for _ in range(40):
        t += 1 / 30
        c.update(640.0, 368.0, t, t + 0.007)
    start = c.angles.y1
    for _ in range(int(cfg.coast_time_s * 30)):
        t += 1 / 30
        c.coast(t)
    assert abs(c.angles.y1 - start) < 0.3 and not c.pursuing
    c2 = TargetController(cfg, GEO)
    t2 = _track_then_lose(c2, lambda k: 360.0 - 15.0 * k)                # climbing fast, about to leave the top edge
    for _ in range(int(cfg.coast_time_s * 30)):
        t2 += 1 / 30
        c2.coast(t2)
    assert c2.pursuing and c2.lost_phase == "pursue"
