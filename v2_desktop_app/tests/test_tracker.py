import dataclasses

import numpy as np
import pytest

import config as C
from detections import Detections, Track, iou
from tracker import NoTracker, TargetState as S, TargetTracker, make_backend

FOE, FRIEND = 0, 1
# The mechanism tests use the classic split thresholds (acquire 0.5 / retain 0.3); the shipped config tracks ONLY >= 0.80
# (user decision 2026-10-03), checked by test_only_detections_above_0_80_are_tracked.
CFG = dataclasses.replace(C.Config(), confidence_threshold=0.5, retain_confidence_threshold=0.3, nms_confidence_floor=0.25)
FPS = 30.0


def box(cx, cy, w=80, h=60):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def dets(*items):
    """items: (cls, conf, cx, cy[, w, h])"""
    if not items:
        return Detections.empty()
    rows = []
    for it in items:
        cls, conf, cx, cy = it[:4]
        w, h = (it[4], it[5]) if len(it) > 4 else (80, 60)
        rows.append([*box(cx, cy, w, h), conf, cls])
    return Detections.from_rows(np.array(rows, dtype=np.float32))


def make(backend=None, **over):
    cfg = dataclasses.replace(CFG, **over)
    return TargetTracker(cfg, backend or NoTracker(), (1280, 720), FOE, [FRIEND]), cfg


class Run:
    """Feeds frames at 30 FPS and records every observation."""

    def __init__(self, tt):
        self.tt, self.t, self.obs = tt, 0.0, []

    def frame(self, *items, n=1):
        for _ in range(n):
            self.t += 1 / FPS
            self.obs.append(self.tt.update(dets(*items), self.t))
        return self.obs[-1]

    def states(self):
        return [o.state for o in self.obs]


def test_confirmation_needed_before_servos_may_move():
    tt, cfg = make()
    r = Run(tt)
    o1 = r.frame((FOE, 0.9, 640, 360))
    assert o1.state is S.ACQUIRING and o1.action == "hold"
    o2 = r.frame((FOE, 0.9, 640, 360))
    assert o2.state is S.ACQUIRING and o2.action == "hold"
    o3 = r.frame((FOE, 0.9, 640, 360))
    assert o3.state is S.TRACKING and o3.action == "move" and o3.measured
    assert o3.center == (640.0, 360.0)


def test_single_false_detection_never_moves_anything():
    tt, _ = make()
    r = Run(tt)
    r.frame((FOE, 0.95, 300, 200))
    r.frame(n=10)
    assert all(o.action == "hold" for o in r.obs)
    assert r.obs[-1].state is S.SEARCHING


def test_friendly_never_commands_the_servos():
    tt, _ = make()
    r = Run(tt)
    for _ in range(30):
        o = r.frame((FRIEND, 0.99, 640, 360))
    assert o.state is S.SEARCHING and o.action == "hold" and o.friendly_present and o.n_foe == 0


def test_low_confidence_foe_cannot_acquire_but_can_be_retained():
    tt, _ = make()
    r = Run(tt)
    for _ in range(10):
        o = r.frame((FOE, 0.35, 640, 360))                   # below CONFIDENCE_THRESHOLD (0.5): no lock
    assert o.state is S.SEARCHING
    r.frame((FOE, 0.9, 640, 360), n=3)
    assert r.obs[-1].state is S.TRACKING
    o = r.frame((FOE, 0.35, 642, 361), n=5)                  # confidence dips to 0.35 (>= retain 0.3): still tracked
    assert o.state is S.TRACKING and o.measured


def test_no_switching_to_a_better_looking_second_target():
    tt, _ = make()
    r = Run(tt)
    r.frame((FOE, 0.6, 300, 300), n=3)
    assert r.obs[-1].state is S.TRACKING
    for _ in range(60):                                       # a second Foe appears with HIGHER confidence
        o = r.frame((FOE, 0.6, 302, 300), (FOE, 0.99, 900, 400))
    assert o.state is S.TRACKING and abs(o.center[0] - 302) < 1.0       # still the original


def test_deterministic_choice_of_new_target():
    runs = []
    for _ in range(2):
        tt, _ = make()
        r = Run(tt)
        r.frame((FOE, 0.8, 900, 400), (FOE, 0.8, 300, 200), n=3)       # equal confidence & size: tie broken by position
        runs.append((r.obs[-1].center, [(a.value, b.value) for _, a, b, _ in tt.transitions]))
    assert runs[0] == runs[1]


def test_highest_confidence_is_picked_first_and_size_breaks_near_ties():
    tt, _ = make()
    r = Run(tt)
    r.frame((FOE, 0.7, 200, 200), (FOE, 0.9, 1000, 500), n=3)
    assert r.obs[-1].center[0] == 1000.0
    tt2, _ = make()
    r2 = Run(tt2)
    r2.frame((FOE, 0.80, 200, 200, 60, 40), (FOE, 0.80, 1000, 500, 200, 150), n=3)    # same conf: the larger box wins
    assert r2.obs[-1].center[0] == 1000.0


def test_coast_then_lost_then_reacquire_near_last_position():
    tt, cfg = make()
    r = Run(tt)
    r.frame((FOE, 0.9, 640, 360), n=5)
    assert r.obs[-1].state is S.TRACKING
    o = r.frame(n=3)                                          # ~0.1 s without detections: coasting, still TRACKING
    assert o.state is S.TRACKING and o.action == "coast" and not o.measured
    o = r.frame(n=int(cfg.coast_time_s * FPS) + 3)
    assert o.state is S.TARGET_LOST and o.action == "hold"
    o = r.frame((FOE, 0.9, 700, 380))                         # reappears close to where it vanished
    assert o.state is S.REACQUIRING and o.action == "hold"
    o = r.frame((FOE, 0.9, 702, 381))
    assert o.state is S.TRACKING and o.action == "move"


def test_far_reappearance_is_ignored_until_window_expires_then_normal_acquisition():
    tt, cfg = make(reacquire_window_s=1.0)
    r = Run(tt)
    r.frame((FOE, 0.9, 200, 200), n=5)
    r.frame(n=int(cfg.coast_time_s * FPS) + 3)
    assert r.obs[-1].state is S.TARGET_LOST
    for _ in range(10):
        o = r.frame((FOE, 0.95, 1200, 650))                   # far outside the gate: must not steal the lock
    assert o.state is S.TARGET_LOST
    r.frame((FOE, 0.95, 1200, 650), n=40)                     # window (1 s) expires -> SEARCHING -> new acquisition
    assert r.obs[-1].state is S.TRACKING and r.obs[-1].center == (1200.0, 650.0)


def test_reacquire_candidate_that_flickers_goes_back_to_lost():
    tt, cfg = make(reacquire_hits=3)
    r = Run(tt)
    r.frame((FOE, 0.9, 640, 360), n=5)
    r.frame(n=int(cfg.coast_time_s * FPS) + 3)
    r.frame((FOE, 0.9, 650, 360))
    assert r.obs[-1].state is S.REACQUIRING
    o = r.frame()                                             # vanished again
    assert o.state is S.TARGET_LOST


def test_spatial_continuity_keeps_lock_when_ids_change():
    class Relabel(NoTracker):                                 # a tracker that assigns a NEW id every frame
        def __init__(self):
            self.n = 0

        def update(self, det, frame=None):
            out = []
            for i in range(len(det)):
                self.n += 1
                out.append(Track(1000 + self.n, det.xyxy[i].copy(), float(det.conf[i]), int(det.cls[i])))
            return out

    tt, _ = make(Relabel())
    r = Run(tt)
    # the id changes every frame, so both confirmation and keeping the lock rely on spatial continuity
    for i in range(10):
        o = r.frame((FOE, 0.8, 300 + 4 * i, 300))
    assert o.state is S.TRACKING
    for i in range(10, 50):                                   # a second, MORE confident Foe appears far away
        o = r.frame((FOE, 0.8, 300 + 4 * i, 300), (FOE, 0.95, 900, 500))
    assert o.state is S.TRACKING and abs(o.center[0] - (300 + 4 * 49)) < 1.0


def test_safe_idle_ignores_everything_and_clears_lock():
    tt, _ = make()
    r = Run(tt)
    r.frame((FOE, 0.9, 640, 360), n=5)
    tt.set_safe_idle(True, "camera lost", r.t)
    o = r.frame((FOE, 0.99, 640, 360))
    assert o.state is S.SAFE_IDLE and o.action == "hold" and o.box is None
    tt.set_safe_idle(False, "ok", r.t)
    o = r.frame((FOE, 0.99, 640, 360))
    assert o.state is S.ACQUIRING                              # must be re-confirmed from scratch


def test_every_transition_is_logged_with_a_reason():
    tt, cfg = make()
    r = Run(tt)
    r.frame((FOE, 0.9, 640, 360), n=5)
    r.frame(n=int(cfg.coast_time_s * FPS) + 3)
    kinds = [(a, b) for _, a, b, _ in tt.transitions]
    assert (S.SEARCHING, S.ACQUIRING) in kinds and (S.ACQUIRING, S.TRACKING) in kinds and (S.TRACKING, S.TARGET_LOST) in kinds
    assert all(why for *_, why in tt.transitions)


def test_single_missed_detection_does_not_hand_the_lock_to_a_nearby_second_foe():
    """Regression for the evaluation finding: one missed frame + another Foe ~300 px away must NOT transfer the lock."""
    class IdBackend(NoTracker):                                   # stable ids: target id 1, anything else id 2
        def update(self, det, frame=None):
            return [Track(1 if abs((det.xyxy[i, 0] + det.xyxy[i, 2]) / 2 - self.tx) < 60 else 2, det.xyxy[i].copy(),
                          float(det.conf[i]), int(det.cls[i])) for i in range(len(det))]
    be = IdBackend()
    be.tx = 600.0
    tt, _ = make(be)
    r = Run(tt)
    for i in range(10):
        be.tx = 600.0 + 4 * i
        r.frame((FOE, 0.8, be.tx, 400))
    assert r.obs[-1].state is S.TRACKING
    be.tx = 600.0 + 4 * 10
    o = r.frame((FOE, 0.95, 900, 330))                            # the target is missed this frame; an intruder appears ~300 px away
    assert o.state is S.TRACKING and not o.measured               # coasting, the intruder was NOT adopted
    for i in range(11, 20):
        be.tx = 600.0 + 4 * i
        o = r.frame((FOE, 0.8, be.tx, 400), (FOE, 0.95, 900, 330))
    assert o.state is S.TRACKING and abs(o.center[0] - be.tx) < 1.0


def test_different_id_needs_confirmation_but_same_box_new_label_does_not():
    cfg_frames = C.Config().relabel_confirm_frames
    assert cfg_frames == 3
    class Relabel(NoTracker):
        def __init__(self):
            self.n = 0
        def update(self, det, frame=None):
            self.n += 1
            return [Track(100 + self.n, det.xyxy[i].copy(), float(det.conf[i]), int(det.cls[i])) for i in range(len(det))]
    tt, _ = make(Relabel())
    r = Run(tt)
    r.frame((FOE, 0.9, 640, 360), n=6)
    o = r.frame((FOE, 0.9, 642, 360))                            # same physical box, new id: accepted immediately (IoU >= 0.7)
    assert o.state is S.TRACKING and o.measured


def test_iou_helper():
    a = np.array([0, 0, 10, 10.0])
    assert iou(a, a) == 1.0 and iou(a, np.array([20, 20, 30, 30.0])) == 0.0
    assert iou(a, np.array([5, 0, 15, 10.0])) == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- real Ultralytics backends (skipped if unavailable)
def _ultra(kind):
    try:
        cfg = dataclasses.replace(CFG, tracker_type=kind)
        return make_backend(cfg)
    except Exception as exc:
        pytest.skip(f"{kind} unavailable: {exc}")


@pytest.mark.parametrize("kind", ["ocsort", "bytetrack", "botsort", "fasttrack"])
def test_ultralytics_backend_keeps_ids_through_short_gaps(kind):
    be = _ultra(kind)
    tt, _ = make(be)
    r = Run(tt)
    ids = set()
    for i in range(60):
        items = [] if 20 <= i < 24 else [(FOE, 0.85, 300 + 5 * i, 300)]
        o = r.frame(*items)
        if o.state is S.TRACKING and o.measured:
            ids.add(o.track_id)
    assert r.obs[-1].state is S.TRACKING and len(ids) == 1     # one identity across the 4-frame dropout


def test_only_detections_above_0_80_are_tracked():
    cfg = C.Config()
    assert cfg.confidence_threshold == cfg.retain_confidence_threshold == 0.8
    assert cfg.model_b_confidence_threshold == cfg.model_b_retain_confidence_threshold == cfg.model_b_conf_floor == 0.8
    tt = TargetTracker(cfg, NoTracker(), (1280, 720), FOE, [FRIEND])
    r = Run(tt)
    o = r.frame((FOE, 0.79, 640, 360), n=10)                 # just below 0.80: never acquired
    assert o.state is S.SEARCHING
    r.frame((FOE, 0.85, 640, 360), n=3)
    assert r.obs[-1].state is S.TRACKING
    o = r.frame((FOE, 0.79, 642, 361), n=1)                  # dips below 0.80: no longer measured (only coasting)
    assert not o.measured
