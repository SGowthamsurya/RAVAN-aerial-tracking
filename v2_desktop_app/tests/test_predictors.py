"""IMM predictor (Path Prediction variant): mode switching and forecasts on synthetic 30 FPS measurements."""
import random

from predictors import IMM1D


def _feed(f, zs, dt=1 / 30):
    for i, z in enumerate(zs):
        if i:
            f.predict(dt)
        f.update(z)


def test_still_target_selects_the_still_model_and_does_not_jitter():
    rng = random.Random(1)
    f = IMM1D(0.25, q_cv=250.0, models="still,cv")
    _feed(f, [10.0 + rng.gauss(0, 0.25) for _ in range(90)])
    assert f.mode_probabilities[0] > 0.6                       # STILL dominates
    assert abs(f.predict_ahead(0.23) - 10.0) < 0.5             # forecast stays on the rocket
    assert abs(f.v) < 2.0


def test_steady_sweep_selects_the_cv_model_and_forecasts_ahead():
    f = IMM1D(0.25, q_cv=250.0, models="still,cv")
    _feed(f, [40.0 * i / 30 for i in range(60)])               # 40 deg/s sweep
    assert f.mode_probabilities[1] > 0.6                       # CV dominates
    assert abs(f.v - 40.0) < 5.0
    p_now = 40.0 * 59 / 30
    assert abs(f.predict_ahead(0.25) - (p_now + 10.0)) < 2.0   # 0.25 s ahead ~ +10 deg


def test_switches_from_still_to_moving_within_a_few_frames():
    f = IMM1D(0.25, q_cv=250.0, models="still,cv")
    zs = [0.0] * 60 + [60.0 * i / 30 for i in range(1, 16)]     # starts moving at 60 deg/s
    _feed(f, zs)
    assert f.mode_probabilities[1] > 0.5 and f.v > 30.0
