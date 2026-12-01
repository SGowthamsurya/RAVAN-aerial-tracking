"""Tilt-loop tuning on a simulated rig whose plant parameters were MEASURED on the real hardware (scripts/tilt_step_test.py and a
recorded run analysed with scripts/analyze_run.py, 2026-10-03):

  * command -> visible camera motion ~0.22 s in total, made of: serial+firmware ~0.02 s, servo first-order lag ~0.05 s,
    and camera latency that the PC CANNOT see (the frame timestamp is when the driver returned it, not when it was exposed) ~0.15 s
  * ~16.5 image px per commanded degree at 1280x720, 25-30 FPS, firmware slew limit 240 deg/s

Unlike tests/sim.py, the controller is given the frame ARRIVAL time, exactly like the real pipeline, so the hidden camera latency is
modelled. The current configuration must reproduce the ~0.9 Hz limit cycle seen on the rig before any suggestion is trusted.

    .venv\\Scripts\\python scripts\\tune_tilt.py
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import os
import random
import sys
from typing import Callable, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from config import Config, load_config  # noqa: E402
from controller import CameraGeometry, TargetController  # noqa: E402

PLANT = dict(cam_latency=0.15, cmd_latency=0.02, servo_tau=0.05, slew=240.0, fps=26.0, px_noise=3.0)


def simulate(cfg: Config, target: Callable[[float], float], duration: float, seed: int = 1, plant: Dict[str, float] = PLANT) -> Dict[str, np.ndarray]:
    """Tilt only. target(t) -> elevation (deg, down +) in the world. Returns time series."""
    geo = CameraGeometry(cfg.camera_width, cfg.camera_height, cfg.camera_hfov_deg)
    ctrl = TargetController(cfg, geo)
    rng = random.Random(seed)
    dt = 0.001
    theta = cfg.servo_y1_center                       # physical Y1 angle
    cmd = theta
    queue: List[Tuple[float, float]] = []
    hist: List[Tuple[float, float]] = []
    next_frame = 0.0
    last_seen = -1e9
    lost = False
    n_lost = 0
    seen_run = 0
    prev_rel = None
    T, ERR, CMD, PHYS = [], [], [], []
    half_v = math.degrees(math.atan((cfg.camera_height / 2) / geo.focal_px))
    for i in range(int(duration / dt)):
        t = i * dt
        el_cam = cfg.servo_y_direction * (theta - cfg.servo_y1_center)
        hist.append((t, el_cam))
        if t >= next_frame:
            next_frame += 1.0 / plant["fps"] * (1 + 0.15 * (rng.random() - 0.5))
            t_exp = t - plant["cam_latency"]
            pose = next((p for ts, p in reversed(hist) if ts <= t_exp), hist[0][1])
            ey = target(t_exp) - pose
            visible = abs(ey) < half_v * 0.98
            # detector misses: random + motion blur (fast relative motion in the image), then the tracker needs REACQ frames
            rel_speed = 0.0 if prev_rel is None else abs(ey - prev_rel) * plant.get("fps", 26.0)
            prev_rel = ey
            if visible and (rng.random() < plant.get("drop_prob", 0.0)
                            or (rel_speed > plant.get("blur_dps", 1e9) and rng.random() < plant.get("blur_p", 0.0))):
                visible = False
            if visible and lost:
                seen_run += 1
                if seen_run < plant.get("reacq_frames", 1):
                    visible = False
            if visible:
                lost, seen_run = False, 0
            if visible:
                cy = cfg.camera_height / 2 + geo.focal_px * math.tan(math.radians(ey)) + rng.gauss(0, plant["px_noise"])
                out = ctrl.update(cfg.camera_width / 2, cy, t, t + 0.007)    # frame ARRIVAL time, like the real pipeline
                last_seen = t
            elif not lost and t - last_seen < cfg.coast_time_s:                            # like the tracker: coast briefly, then TARGET_LOST holds
                out = ctrl.coast(t + 0.007)
            else:
                if not lost:
                    n_lost += 1
                lost = True
                out = ctrl.lost(t + 0.007)                                    # pursue the predicted exit path, or hold
                out = None
            if out is None:
                queue.append((t + 0.007 + plant["cmd_latency"], ctrl.angles.y1))
                continue_after = True
            else:
                continue_after = False
            if not continue_after:
                queue.append((t + 0.007 + plant["cmd_latency"], out.angles.y1))
        while queue and queue[0][0] <= t:
            cmd = queue.pop(0)[1]
        step = (cmd - theta) * (1 - math.exp(-dt / plant["servo_tau"]))
        theta += max(-plant["slew"] * dt, min(plant["slew"] * dt, step))
        if i % 5 == 0:
            T.append(t); ERR.append(target(t) - cfg.servo_y_direction * (theta - cfg.servo_y1_center)); CMD.append(cmd); PHYS.append(theta)
    return {"t": np.array(T), "err": np.array(ERR), "cmd": np.array(CMD), "theta": np.array(PHYS), "n_lost": n_lost}


def osc_freq(x: np.ndarray, fs: float) -> float:
    x = x - x.mean()
    if np.std(x) < 0.3:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    band = f > 0.2
    return float(f[band][np.argmax(spec[band])])


def score(cfg: Config) -> Dict[str, float]:
    fs = 200.0
    # 1) target appears 12 deg below the axis and stays: settling, overshoot, residual hunting
    s = simulate(cfg, lambda t: 12.0, 6.0)
    tail = s["t"] > 3.0
    e = s["err"]
    over = max(0.0, -e.min()) / 12.0
    hunt = float(np.ptp(s["theta"][tail]))
    inside = np.abs(e) > 1.0
    settle = float(s["t"][np.nonzero(inside)[0][-1]]) if inside.any() else 0.0
    # 2) hand-swung rocket: +-15 deg at 0.35 Hz plus a slower drift
    m = simulate(cfg, lambda t: 15 * math.sin(2 * math.pi * 0.35 * t) + 5 * math.sin(2 * math.pi * 0.11 * t), 14.0, seed=2)
    mt = m["t"] > 3.0
    rms = float(np.sqrt(np.mean(m["err"][mt] ** 2)))
    # 3) still target with detector noise: servo jitter
    q = simulate(cfg, lambda t: 2.0, 6.0, seed=3)
    jit = float(np.std(np.diff(q["theta"][q["t"] > 3.0])) * fs)
    return {"overshoot": over, "settle_s": settle, "hunt_ptp_deg": hunt, "osc_hz": osc_freq(s["cmd"][tail], fs),
            "track_rms_deg": rms, "track_osc_ptp": float(np.ptp(m["cmd"][mt] - np.interp(m["t"][mt], m["t"], m["theta"]))),
            "still_jitter_dps": jit}


def main() -> int:
    base = load_config()
    base = dataclasses.replace(base, servo_x_enabled=False)
    print("plant:", PLANT)
    cur = score(base)
    print(f"CURRENT  KP_Y={base.kp_y} SERVO_DELAY_S={base.servo_delay_s} FF={base.feedforward_gain} DB={base.deadband_y}:",
          {k: round(v, 3) for k, v in cur.items()})
    rows = []
    for kp, delay, ff, db in itertools.product([1.0, 1.5, 2.0, 2.5, 3.0], [0.08, 0.15, 0.2, 0.22, 0.25], [0.0, 0.3, 0.5, 0.8], [15.0, 25.0]):
        c = dataclasses.replace(base, kp_y=kp, servo_delay_s=delay, feedforward_gain=ff, deadband_y=db)
        r = score(c)
        stable = r["hunt_ptp_deg"] < 1.0 and r["overshoot"] < 0.25
        cost = r["track_rms_deg"] + 4 * r["overshoot"] + 0.3 * r["settle_s"] + 0.05 * r["still_jitter_dps"] + (100 if not stable else 0)
        rows.append((cost, kp, delay, ff, db, r))
    rows.sort(key=lambda r: r[0])
    print("\nbest 12 (cost = track RMS deg + 4*overshoot + 0.3*settle + 0.05*jitter; unstable +100):")
    for cost, kp, delay, ff, db, r in rows[:12]:
        print(f"cost {cost:6.2f}  KP_Y {kp:3.1f}  SERVO_DELAY_S {delay:4.2f}  FF {ff:3.1f}  DB {db:4.1f}  ", {k: round(v, 3) for k, v in r.items()})
    return 0


if __name__ == "__main__" and len(sys.argv) == 1:
    sys.exit(main())


# ---------------------------------------------------------------- fast targets (added after the servo top-speed test: ~210 deg/s down, ~280 up)
def jumps(t: float) -> float:
    """Rocket flicked 25 deg in 0.25 s (100 deg/s), held 1.5 s, flicked back, ..."""
    ph = t % 3.5
    if ph < 1.0:
        return 0.0
    if ph < 1.25:
        return 25.0 * (ph - 1.0) / 0.25
    if ph < 2.75:
        return 25.0
    if ph < 3.0:
        return 25.0 * (1 - (ph - 2.75) / 0.25)
    return 0.0


def fast_score(cfg: Config) -> Dict[str, float]:
    half_v = math.degrees(math.atan((cfg.camera_height / 2) / CameraGeometry(cfg.camera_width, cfg.camera_height, cfg.camera_hfov_deg).focal_px))
    s = simulate(cfg, lambda t: 25 * math.sin(2 * math.pi * 0.7 * t), 10.0, seed=5)        # swing, peak 110 deg/s
    m = s["t"] > 2.0
    j = simulate(cfg, jumps, 10.5, seed=6)
    out_sw = float(np.mean(np.abs(s["err"][m]) > 0.9 * half_v))
    out_j = float(np.mean(np.abs(j["err"]) > 0.9 * half_v))
    # overshoot after each flick: error on the far side once the rocket has stopped
    over = 0.0
    for t_stop, target in ((1.25, 25.0), (3.0, 0.0), (4.75, 25.0), (6.5, 0.0), (8.25, 25.0)):
        w = (j["t"] > t_stop) & (j["t"] < t_stop + 1.4)
        sgn = 1.0 if target == 25.0 else -1.0                       # direction of travel
        over = max(over, float(np.max(-sgn * j["err"][w])))
    return {"swing_rms_deg": float(np.sqrt(np.mean(s["err"][m] ** 2))), "swing_out_of_frame": out_sw,
            "jump_out_of_frame": out_j, "jump_overshoot_deg": over}


def search_fast() -> None:
    base = dataclasses.replace(load_config(), servo_x_enabled=False)
    PLANT.update(slew=220.0)                                         # measured: ~210 deg/s down, ~280 up (firmware cap 240)
    rows = []
    for vmax, acc, fff, boost in itertools.product([90.0, 150.0, 200.0], [720.0, 1500.0, 3000.0], [0.5, 0.7, 0.85], [0.0, 2.0, 4.0]):
        c = dataclasses.replace(base, max_servo_speed=vmax, max_servo_acceleration=acc, feedforward_gain_fast=fff, kp_boost=boost)
        slow, fast = score(c), fast_score(c)
        ok = slow["hunt_ptp_deg"] < 1.0 and slow["overshoot"] < 0.2 and fast["jump_overshoot_deg"] < 10.0
        cost = 20 * (fast["swing_out_of_frame"] + fast["jump_out_of_frame"]) + fast["swing_rms_deg"] / 3 + slow["track_rms_deg"] / 3 \
            + 0.3 * fast["jump_overshoot_deg"] + (100 if not ok else 0)
        rows.append((cost, vmax, acc, fff, boost, slow, fast))
    rows.sort(key=lambda r: r[0])
    cur = [r for r in rows if r[1:5] == (90.0, 720.0, 0.5, 0.0)][0]
    fmt = lambda r: (f"cost {r[0]:6.2f} VMAX {r[1]:5.0f} ACC {r[2]:5.0f} FF_FAST {r[3]:4.2f} BOOST {r[4]:3.1f} | "
                     + " ".join(f"{k} {v:.2f}" for k, v in {**r[6], 'hunt': r[5]['hunt_ptp_deg'], 'step_os': r[5]['overshoot'], 'slow_rms': r[5]['track_rms_deg']}.items()))
    print("CURRENT", fmt(cur))
    for r in rows[:12]:
        print(fmt(r))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "fast":
    search_fast()


def flythrough(t: float) -> float:
    """Rocket climbs out of the top of the frame and keeps going: 0 for 1 s, then -90 deg/s for 0.5 s, then -30 deg/s (decelerating flight)."""
    if t < 1.0:
        return 0.0
    if t < 1.5:
        return -90.0 * (t - 1.0)
    return -45.0 - 30.0 * (t - 1.5)


def pursuit_score(cfg: Config) -> Dict[str, float]:
    half_v = math.degrees(math.atan((cfg.camera_height / 2) / CameraGeometry(cfg.camera_width, cfg.camera_height, cfg.camera_hfov_deg).focal_px))
    f = simulate(cfg, flythrough, 3.0, seed=8)
    m = f["t"] > 1.0
    j = simulate(cfg, jumps, 10.5, seed=6)
    over = 0.0
    for t_stop, target in ((1.25, 25.0), (3.0, 0.0), (4.75, 25.0), (6.5, 0.0), (8.25, 25.0)):
        w = (j["t"] > t_stop) & (j["t"] < t_stop + 1.4)
        sgn = 1.0 if target == 25.0 else -1.0
        over = max(over, float(np.max(-sgn * j["err"][w])))
    return {"fly_out_of_frame": float(np.mean(np.abs(f["err"][m]) > 0.98 * half_v)), "fly_final_err": float(abs(f["err"][-1])),
            "flick_out_of_frame": float(np.mean(np.abs(j["err"]) > 0.98 * half_v)), "flick_overshoot": over}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pursuit":
    base = dataclasses.replace(load_config(), servo_x_enabled=False)
    for tag, c in (("pursuit OFF", dataclasses.replace(base, pursuit_enabled=False)), ("pursuit ON (defaults)", base),
                   ("tau .4 max 25", dataclasses.replace(base, pursuit_tau_s=0.4, pursuit_max_deg=25.0)),
                   ("tau .15 max 10", dataclasses.replace(base, pursuit_tau_s=0.15, pursuit_max_deg=10.0)),
                   ("edge .5", dataclasses.replace(base, pursuit_edge_fraction=0.5))):
        r = pursuit_score(c); s_ = score(c)
        print(f"{tag:24s}", {k: round(v, 2) for k, v in r.items()}, "| hunt", round(s_["hunt_ptp_deg"], 2), "jitter", round(s_["still_jitter_dps"], 3))
