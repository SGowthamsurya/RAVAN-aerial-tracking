"""path_prediction: image-space Kalman prediction for the detection-only view."""
import math

import pytest

from detectors import Detection
from path_prediction import PathPredictor


def det(cx, cy, conf=0.9, w=40, h=120, name="Foe"):
    return Detection.make(0, name, conf, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


@pytest.mark.parametrize("model", ["cv", "ca"])
def test_constant_velocity_motion_is_predicted(model):
    p = PathPredictor(model=model, horizons_s=(0.1, 0.2))
    vx, vy = 900.0, -300.0                                  # px/s (~ a fast swing across a 1280 px frame)
    out = None
    for k in range(30):
        t = k / 30.0
        out = p.update([det(100 + vx * t, 500 + vy * t)], t)
    assert out.status == "tracking"
    assert out.velocity[0] == pytest.approx(vx, rel=0.05) and out.velocity[1] == pytest.approx(vy, rel=0.08)
    t_last = 29 / 30.0
    for h, x, y, s in out.future:
        assert x == pytest.approx(100 + vx * (t_last + h), abs=6) and y == pytest.approx(500 + vy * (t_last + h), abs=6)
        assert s > 0


def test_coasts_through_a_short_dropout_then_reacquires():
    p = PathPredictor(max_coast_s=0.35)
    for k in range(15):
        p.update([det(200 + 30 * k, 300)], k / 30.0)
    mid = p.update([], 15 / 30.0)                            # missed frame (motion blur)
    assert mid.status == "coasting" and mid.position[0] == pytest.approx(200 + 30 * 15, abs=5)
    back = p.update([det(200 + 30 * 16, 300, conf=0.45)], 16 / 30.0)    # weak but consistent detection is retained
    assert back.status == "tracking"


def test_track_is_dropped_after_max_coast_and_waits_for_a_confident_detection():
    p = PathPredictor(max_coast_s=0.2, acquire_conf=0.7)
    for k in range(10):
        p.update([det(300, 300)], k / 30.0)
    out = None
    for k in range(10, 20):
        out = p.update([], k / 30.0)
    assert out.status == "idle"
    assert p.update([det(600, 300, conf=0.5)], 21 / 30.0).status == "idle"    # below acquire threshold: no new track
    assert p.update([det(600, 300, conf=0.8)], 22 / 30.0).status == "tracking"


def test_gate_rejects_a_far_away_false_detection():
    p = PathPredictor()
    for k in range(20):
        p.update([det(400 + 10 * k, 300)], k / 30.0)
    out = p.update([det(1200, 650, conf=0.95)], 20 / 30.0)  # jump across the frame = a different object, not this rocket
    assert out.status == "coasting"
    assert out.position[0] == pytest.approx(400 + 10 * 20, abs=10)


def test_uncertainty_grows_with_horizon_and_while_coasting():
    p = PathPredictor(horizons_s=(0.1, 0.3))
    for k in range(10):
        p.update([det(300 + 20 * k, 300)], k / 30.0)
    a = p.update([det(300 + 20 * 10, 300)], 10 / 30.0)
    assert a.future[1][3] > a.future[0][3]
    b = p.update([], 11 / 30.0)
    assert b.future[0][3] > a.future[0][3]


def test_no_actuation_dependencies():
    import path_prediction
    src = open(path_prediction.__file__, encoding="utf-8").read()
    for bad in ("import serial", "servo_controller", "import controller", "from controller", "import trigger", "from trigger", "import tracker", "from tracker"):
        assert bad not in src
    assert math.isfinite(PathPredictor().predict_at.__code__.co_argcount)


def test_draw_path_handles_every_status_without_error():
    import numpy as np
    from path_prediction import draw_path
    p = PathPredictor()
    frame = np.zeros((720, 1280, 3), np.uint8)
    draw_path(frame, p.update([], 0.0))                      # idle: draws nothing
    assert frame.sum() == 0
    for k in range(5):
        out = p.update([det(300 + 40 * k, 360)], k / 30.0)
    draw_path(frame, out)                                    # tracking
    assert frame.sum() > 0
    draw_path(frame, p.update([], 5 / 30.0))                 # coasting
    edge = p.update([det(1279, 719)], 6 / 30.0)              # predictions may leave the image: drawing must not fail
    draw_path(frame, edge)


def test_prediction_is_independent_per_model_after_reset():
    p = PathPredictor()
    for k in range(10):
        p.update([det(100 + 50 * k, 300)], k / 30.0)
    p.reset()                                                # what the live loop does on every model switch
    assert p.update([det(900, 500, conf=0.5)], 11 / 30.0).status == "idle"     # a fresh track needs a confident detection again
