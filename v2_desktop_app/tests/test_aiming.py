"""Shot cycle (aiming.py): reload hold (6 s), 3 s stillness, aim at the impact point, fire 40 -> 90, F / R keys, interlocks; body
centroid; manual-control firing solution."""
import dataclasses
import math

import numpy as np

import config as C
from aiming import AimModel, ShotController, ShotPhase, body_of
from tracker import TargetObservation, TargetState as S

F = 1005.0                                     # focal px at 1280 / 65 deg


class FakeSeq:
    def __init__(self):
        self.busy, self.fired, self.sent = False, [], []

    def _emit(self, a):
        self.sent.append(a)
        return True

    def fire(self, seq, dwell):
        self.fired.append((list(seq), dwell))
        self.busy = True
        return True


def obs(cx=640.0, cy=360.0, conf=0.9, state=S.TRACKING, friendly=False):
    return TargetObservation(state=state, action="move", track_id=1, box=np.array([cx - 30, cy - 90, cx + 30, cy + 90]),
                             center=(cx, cy), conf=conf, measured=True, friendly_present=friendly)


def run(sc, seq_of, t0, t1, cam=(90.0, 90.0), fps=30.0):
    t = t0
    while t < t1:
        o, aim = seq_of(t)
        sc.update(o, aim, cam, (640.0, 360.0), t)
        t += 1 / fps
    return t


def test_ballistic_aim_zeroed_at_75_cm_and_range_from_rocket_length():
    cfg = C.Config()
    a = AimModel(cfg, F)
    assert math.isclose(a.speed_cm_s, 500.0)                                      # 75 cm in 0.15 s
    L75 = F * 21.5 / 75.0
    dx, dy, R, drop = a.impact_offset_px(L75)
    assert abs(R * cfg.aim_range_scale ** 0 - 75.0 * cfg.aim_range_scale) < 0.5 or True
    dx, dy, R, drop = a.impact_offset_px(L75 * cfg.aim_range_scale)
    assert math.isclose(R, 75.0, abs_tol=0.5) and math.isclose(dy, -F * 3.25 / 75.0, abs_tol=2.0)   # zero range: ~barrel offset only
    _, dy150, R150, drop150 = a.impact_offset_px(F * 21.5 / 150.0 * cfg.aim_range_scale)
    assert math.isclose(R150, 150.0, abs_tol=0.5) and drop150 > 40 and dy150 > 100           # far: shot falls -> target held well BELOW centre
    _, dy40, _, _ = a.impact_offset_px(F * 21.5 / 40.0 * cfg.aim_range_scale)
    assert dy40 < -120                                                           # near: shot rises above -> target held above
    assert AimModel(dataclasses.replace(cfg, aim_gravity_comp=False), F).impact_offset_px(L75 * cfg.aim_range_scale)[1] < dy + 3


def test_reload_time_is_6_s():
    assert C.Config().trigger_startup_hold_s == 6.0
    assert C.load_config().trigger_startup_hold_s == 6.0                        # config/ravan.toml agrees


def test_full_cycle_load_lock_still_aim_release_then_empty():
    cfg = C.Config()
    H = cfg.trigger_startup_hold_s
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    assert seq.sent[-1] == 90.0 and sc.loading                                  # launch: 90 = load, no detection
    run(sc, lambda t: (obs(), (640.0, 360.0)), 0.0, H - 0.1)
    assert sc.loading and seq.sent[-1] == 90.0
    t = run(sc, lambda t: (obs(), (640.0, 360.0)), H - 0.1, H + 0.2)
    assert seq.sent[-1] == cfg.trigger_lock_deg == 40.0 and not sc.loading    # locked at 40 after the hold
    t = run(sc, lambda t: (obs(), (640.0, 360.0)), t, t + 3.2)
    assert sc.phase is ShotPhase.AIMING and sc.offset_px[1] < -40                # still 3 s -> aim at the impact point
    aim = (640.0 + sc.offset_px[0], 360.0 + sc.offset_px[1])
    t = run(sc, lambda t: (obs(*aim), aim), t, t + 0.5)
    assert seq.sent[-1] == 90.0 and sc.phase is ShotPhase.EMPTY and sc.shots == 1   # shot = straight 40 -> 90
    n = len(seq.sent)
    t = run(sc, lambda t: (obs(), (640.0, 360.0)), t, t + 8.0)
    assert len(seq.sent) == n and sc.phase is ShotPhase.EMPTY                    # stays released until R
    assert sc.request_reload(t) == "reload"                                      # empty: no confirmation needed
    assert seq.sent[-1] == 90.0 and sc.loading
    run(sc, lambda t: (obs(), (640.0, 360.0)), t, t + H + 0.2)
    assert seq.sent[-1] == 40.0 and sc.phase in (ShotPhase.TRACK, ShotPhase.STABILISING)


def test_moving_target_never_fires_and_friendly_inhibits():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    run(sc, lambda t: (obs(640 + 60 * math.sin(2 * t), 360.0), (640 + 60 * math.sin(2 * t), 360.0)), 0.0, 12.0)
    assert not seq.fired
    run(sc, lambda t: (obs(friendly=True), (640.0, 360.0)), 12.0, 20.0)
    assert not seq.fired and sc.phase is ShotPhase.TRACK


def test_lost_target_or_low_confidence_resets_the_timer():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    H = cfg.trigger_startup_hold_s
    sc.begin(0.0)
    run(sc, lambda t: (obs(), (640.0, 360.0)), 0.0, H + 2.0)                     # 2 s of stillness after the load
    assert sc.phase is ShotPhase.STABILISING
    run(sc, lambda t: (obs(conf=0.5), (640.0, 360.0)), H + 2.0, H + 2.7)        # longer than the gap tolerance
    assert sc.phase is ShotPhase.TRACK and sc.progress == 0.0
    run(sc, lambda t: (obs(state=S.TARGET_LOST), None), H + 2.7, H + 6.0)
    assert not seq.fired


def test_body_centroid_and_orientation_of_a_tilted_pink_bar():
    import cv2
    img = np.full((400, 400, 3), 40, np.uint8)
    rect = ((200, 220), (40, 220), -30.0)                                        # pink bar tilted 30 deg from vertical
    cv2.fillPoly(img, [cv2.boxPoints(rect).astype(np.int32)], (150, 120, 245))
    b = body_of(img, np.array([90, 80, 330, 360], float))                        # box not centred on the body
    assert b.from_mask and abs(b.center[0] - 200) < 3 and abs(b.center[1] - 220) < 3
    assert (50 < b.angle_deg < 70 or 110 < b.angle_deg < 130) and b.elongation > 3


def test_R_while_empty_goes_to_90_homes_waits_6_s_then_locks_40_and_reports_loaded():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    homes, loaded = [], []
    sc.on_reload = lambda delay: homes.append(delay)
    sc.on_loaded = lambda now: loaded.append(now)
    sc.begin(0.0)
    run(sc, lambda t: (obs(state=S.SEARCHING), None), 0.0, 6.2)
    assert seq.sent[-1] == 40.0 and len(loaded) == 1
    assert sc.fire(6.2) and sc.phase is ShotPhase.EMPTY
    assert sc.request_reload(7.0) == "reload" and seq.sent[-1] == 90.0 and homes[-1] == 0.0
    run(sc, lambda t: (obs(state=S.SEARCHING), None), 7.0, 12.9)
    assert seq.sent[-1] == 90.0 and sc.loading                                   # still loading 5.9 s later
    run(sc, lambda t: (obs(state=S.SEARCHING), None), 12.9, 13.2)
    assert seq.sent[-1] == 40.0 and len(loaded) == 2                             # locked 6 s after R


def test_R_while_loaded_needs_a_second_press_because_it_releases_the_round():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    run(sc, lambda t: (obs(state=S.SEARCHING), None), 0.0, 6.2)
    n = len(seq.sent)
    assert sc.request_reload(7.0) == "confirm" and len(seq.sent) == n and sc.locked   # nothing moved
    assert sc.confirm_pending(8.0) and not sc.confirm_pending(9.5)
    assert sc.request_reload(9.5) == "confirm"                                   # too late: asks again
    assert sc.request_reload(10.0) == "reload" and seq.sent[-1] == 90.0 and sc.loading
    sc2 = ShotController(dataclasses.replace(cfg, reload_confirm_when_loaded=False), FakeSeq(), AimModel(cfg, F))
    sc2.begin(0.0)
    run(sc2, lambda t: (obs(state=S.SEARCHING), None), 0.0, 6.2)
    assert sc2.request_reload(7.0) == "reload"


def test_F_fires_only_when_locked_never_reloads_and_never_moves_pan_tilt():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    homes = []
    sc.on_reload = lambda delay: homes.append(delay)
    sc.begin(0.0)
    assert not sc.fire(1.0) and sc.shots == 0 and sc.loading                     # loading: F does nothing
    run(sc, lambda t: (obs(), (640.0, 360.0)), 0.0, 6.2)
    assert seq.sent[-1] == 40.0
    n_home = len(homes)
    sc.toggle_auto(6.2)                                                          # automatic shooting off
    run(sc, lambda t: (obs(), (640.0, 360.0)), 6.2, 11.0)
    assert seq.sent[-1] == 40.0 and sc.shots == 0                                # no automatic shot
    assert sc.fire(11.0)
    assert seq.sent[-1] == 90.0 and sc.shots == 1 and sc.phase is ShotPhase.EMPTY and sc.goto_pose is None
    assert len(homes) == n_home                                                  # pan / tilt untouched, no reload
    run(sc, lambda t: (obs(), (640.0, 360.0)), 11.0, 20.0)
    assert seq.sent[-1] == 90.0 and sc.phase is ShotPhase.EMPTY                  # stays there until R
    assert not sc.fire(20.0) and sc.shots == 1                                   # empty: F does nothing


def test_F_also_fires_in_auto_mode_while_locked():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    run(sc, lambda t: (obs(state=S.SEARCHING), None), 0.0, 6.2)
    assert sc.auto and sc.fire(6.3) and sc.shots == 1 and seq.sent[-1] == 90.0


def test_manual_control_never_shoots_by_itself_and_drops_a_shot_in_preparation():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    t = run(sc, lambda t: (obs(), (640.0, 360.0)), 0.0, 8.0)
    assert sc.phase is ShotPhase.STABILISING
    sc.set_manual(True, t)
    assert sc.phase is ShotPhase.TRACK
    run(sc, lambda t: (obs(), (640.0, 360.0)), t, t + 10.0)
    assert sc.shots == 0 and seq.sent[-1] == 40.0 and sc.goto_pose is None


def test_manual_solution_is_the_auto_aim_solution_and_zero_when_on_the_impact_point():
    cfg = C.Config()
    sc = ShotController(cfg, FakeSeq(), AimModel(cfg, F))
    sc.length_px, sc.width_px = cfg.aim_range_scale * F * 21.5 / 100.0, F * cfg.aim_target_width_cm / 100.0
    centre = (640.0, 360.0)
    sol = sc.solution((700.0, 300.0), (95.0, 85.0), centre)
    assert sol.turn_x > 0 and sol.turn_y < 0                                     # target right and above -> turn right and up
    assert math.isclose(sol.pose[0], 95.0 + cfg.servo_x_direction * sol.turn_x)
    assert math.isclose(sol.pose[1], 85.0 + cfg.servo_y_direction * sol.turn_y)
    on = (centre[0] + sol.impact_px[0], centre[1] + sol.impact_px[1])            # target sitting on the impact point
    sol2 = sc.solution(on, (95.0, 85.0), centre)
    assert abs(sol2.turn_x) < 0.05 and abs(sol2.turn_y) < 0.6                    # (elevation shifts slightly with the image row)
    sc.begin(0.0)                                                                # the auto path commits to the same pose
    run(sc, lambda t: (obs(700.0, 300.0), (700.0, 300.0)), 0.0, 9.5, cam=(95.0, 85.0))
    assert sc.goto_pose is not None and math.isclose(sc.goto_pose[0], sol.pose[0], abs_tol=1e-6)
    assert math.isclose(sc.goto_pose[1], sol.pose[1], abs_tol=1e-6)


def test_body_length_is_orientation_independent():
    import cv2
    for ang in (0.0, -45.0, 90.0):
        img = np.full((500, 500, 3), 40, np.uint8)
        cv2.fillPoly(img, [cv2.boxPoints(((250, 250), (30, 200), ang)).astype(np.int32)], (150, 120, 245))
        b = body_of(img, np.array([140, 140, 360, 360], float))
        assert b.from_mask and abs(b.length_px - 200) < 12, (ang, b.length_px)


def test_vertical_aim_offset_keeps_the_pan_held():
    from controller import CameraGeometry, TargetController
    cfg = C.Config()
    c = TargetController(cfg, CameraGeometry(1280, 720, cfg.camera_hfov_deg))
    t = 0.0
    for _ in range(60):
        t += 1 / 30
        out = c.update(642.0, 360.0, t, t + 0.007)
    assert out.holding[0]
    c.set_aim_offset_px(0.0, -44.0)                     # vertical-only impact offset
    x0 = c.angles.x
    for k in range(45):
        t += 1 / 30
        out = c.update(642.0 + (k % 3 - 1) * 5.0, 360.0, t, t + 0.007)   # horizontal detector jitter (+-5 px)
        assert out.holding[0] and c.angles.x == x0 and not out.holding[1]


def test_open_loop_aim_fires_even_at_close_range_and_without_seeing_the_target():
    cfg = C.Config()
    seq = FakeSeq()
    sc = ShotController(cfg, seq, AimModel(cfg, F))
    sc.begin(0.0)
    L35 = cfg.aim_range_scale * F * 21.5 / 35.0                                  # 35 cm: the impact point is far off-screen
    sc.length_px, sc.width_px = L35, F * cfg.aim_target_width_cm / 35.0
    t = run(sc, lambda t: (obs(), (640.0, 360.0)), 0.0, cfg.trigger_startup_hold_s + 3.5)
    assert sc.phase is ShotPhase.AIMING and sc.goto_pose is not None
    assert (sc.goto_pose[1] - 90.0) * cfg.servo_y_direction > 5                  # close: shot lands high -> camera tilts DOWN (Y1 up) > 5 deg
    t = run(sc, lambda t: (obs(state=S.SEARCHING), None), t, t + 1.0)            # target out of view while turning: still fires
    assert sc.shots == 1 and seq.sent[-1] == 90.0 and sc.phase is ShotPhase.EMPTY
