"""Manual control (manual.py): arrow key codes, tap / hold / release, lost key-up, fine speed; HUD key names."""
import dataclasses

import pytest

import config as C
from manual import ARROW_DOWN, ARROW_LEFT, ARROW_RIGHT, ARROW_UP, FINE, RELEASE, ManualJog, decode


def drive(jog, t0, t1, held=None, repeat=0.06, dt=1 / 30):
    """Step the jog from t0 to t1 (vision loop at 30 FPS). `held` = (axis, sign, fine) re-pressed every `repeat` s, like the HUD's
    key repeat. Returns the summed camera turn (right, down)."""
    total = [0.0, 0.0]
    t, last = t0, t0
    while t < t1 - 1e-9:
        t += dt
        if held is not None and t - last >= repeat:
            jog.press(*held, t)
            last = t
        r, d = jog.step(t)
        total[0] += r
        total[1] += d
    return total


def test_decode_arrows_fine_and_release():
    assert decode(ARROW_LEFT) == (0, -1, False, False)
    assert decode(ARROW_RIGHT | FINE) == (0, +1, True, False)
    assert decode(ARROW_UP | RELEASE) == (1, -1, False, True)
    assert decode(ARROW_DOWN) == (1, +1, False, False)
    assert decode(ord("m")) is None and decode(13) is None and decode(ARROW_LEFT | 0x40000) is None


def test_hud_key_names_map_to_the_manual_codes():
    import webhud
    assert webhud.KEYS["m"] == ord("m") and webhud.KEYS["r"] == ord("r") and webhud.KEYS["f"] == ord("f")
    assert decode(webhud.KEYS["left"]) == (0, -1, False, False)
    assert decode(webhud.KEYS["up_fine"]) == (1, -1, True, False)
    assert decode(webhud.KEYS["down_release"]) == (1, +1, False, True)


def test_tap_moves_one_step_only():
    cfg = C.Config()
    jog = ManualJog(cfg)
    jog.step(0.0)
    jog.press(0, +1, False, 0.0)
    jog.release(0)                                                   # released before the hold delay
    r, d = drive(jog, 0.0, 1.0)
    assert r == pytest.approx(cfg.manual_tap_deg) and d == 0.0
    jog.press(1, -1, True, 2.0)                                       # SHIFT tap: a fifth
    jog.release(1)
    r, d = drive(jog, 2.0, 3.0)
    assert d == pytest.approx(-cfg.manual_tap_deg * 0.2) and r == 0.0


def test_hold_turns_at_the_jog_speed_and_stops_on_release():
    cfg = C.Config()
    jog = ManualJog(cfg)
    jog.step(0.0)
    jog.press(0, -1, False, 0.0)
    r, _ = drive(jog, 0.0, 1.25, held=(0, -1, False))                 # held 1.25 s
    expect = -(cfg.manual_tap_deg + cfg.manual_jog_speed_deg_s * (1.25 - cfg.manual_hold_delay_s))
    assert r == pytest.approx(expect, abs=1.2)
    jog.release(0)
    r2, _ = drive(jog, 1.25, 2.0)
    assert r2 == 0.0 and not jog.active


def test_fine_hold_is_slower():
    cfg = C.Config()
    jog = ManualJog(cfg)
    jog.step(0.0)
    jog.press(1, +1, True, 0.0)
    _, d = drive(jog, 0.0, 1.25, held=(1, +1, True))
    assert d == pytest.approx(cfg.manual_tap_deg * 0.2 + cfg.manual_fine_speed_deg_s * (1.25 - cfg.manual_hold_delay_s), abs=0.4)


def test_lost_key_up_stops_within_the_timeout():
    cfg = C.Config()
    jog = ManualJog(cfg)
    jog.step(0.0)
    jog.press(0, +1, False, 0.0)
    jog.press(0, +1, False, 0.3)                                      # held past the hold delay, then the repeats stop (focus lost)
    r, _ = drive(jog, 0.0, 3.0)
    assert r < cfg.manual_tap_deg + cfg.manual_jog_speed_deg_s * (0.3 + cfg.manual_key_timeout_s - cfg.manual_hold_delay_s) + 0.5
    assert not jog.active


def test_clear_drops_everything():
    jog = ManualJog(C.Config())
    jog.press(0, +1, False, 0.0)
    jog.clear()
    assert jog.step(0.1) == (0.0, 0.0) and not jog.active


def test_config_validation_rejects_bad_manual_speeds():
    assert C.validate(dataclasses.replace(C.Config(), manual_fine_speed_deg_s=50.0, manual_jog_speed_deg_s=30.0))
    assert not C.validate(C.Config())
