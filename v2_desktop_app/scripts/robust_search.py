"""Most aggressive control settings that stay robust on the measured rig (camera delay measured 0.19 s onset / 0.23 s half).

Scores every candidate on (a) replays of REAL recorded rocket paths (tilt swing run 191345, 2-axis sweep runs 194927/195351), (b) the
synthetic fly-through / flick / stationary tests of tune_tilt.py, across plant variants (camera latency 0.13-0.20, servo 180-240 dps, lag).
A candidate is rejected if it hunts (> 0.5 deg) or overshoots a step (> 15 %) in ANY plant variant.
"""
from __future__ import annotations
import dataclasses, itertools, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tune_tilt as T
from analyze_run import load
from config import load_config

def real_path(trace, col, ang, half, sign, t0, t1):
    c = load(trace); t = c["t_capture"] - c["t_capture"][0]
    w = sign * (np.interp(t - 0.2, t, c[ang]) - 90.0) + (c[col] - half) / 16.5
    m = (t > t0) & (t < t1) & np.isfinite(w)
    tw, ww = t[m] - t0, np.convolve(w[m], np.ones(5) / 5, mode="same")
    return (lambda s: float(np.interp(s, tw, ww))), t1 - t0

OUT = os.path.join(r"E:\RAVAN\RAVAN_PC", "output")
PATHS = [real_path(os.path.join(OUT, "trace_20261003_191345.csv"), "cy", "ang_y1", 360, 1, 23.5, 44.5),
         real_path(os.path.join(OUT, "trace_20261003_195351.csv"), "cx", "ang_x", 640, -1, 18.0, 40.0),
         real_path(os.path.join(OUT, "trace_20261003_194927.csv"), "cx", "ang_x", 640, -1, 0.0, 30.0)]

def replay_rms(cfg):
    out = []
    for f, dur in PATHS:
        r = T.simulate(cfg, f, dur, seed=7); k = r["t"] > 1.0
        out.append(float(np.sqrt(np.mean(r["err"][k] ** 2))))
    return float(np.mean(out))

def main():
    base = dataclasses.replace(load_config(), servo_x_enabled=False)
    plants = [dict(cam_latency=cl, slew=sl, servo_tau=tau) for cl in (0.13, 0.16, 0.20) for sl in (180., 240.) for tau in (0.03, 0.07)]
    nominal = dict(cam_latency=0.16, slew=220., servo_tau=0.05)
    grid = list(itertools.product([2.5, 3.0, 3.5], [(15., 45.), (8., 30.)], [12., 16.], [3000., 6000.]))
    rows = []
    for kp, (lo, hi), mp, acc in grid:
        c = dataclasses.replace(base, kp_y=kp, kp_x=kp, fast_speed_lo_deg_s=lo, fast_speed_hi_deg_s=hi, max_prediction_deg=mp, max_servo_acceleration=acc)
        worst_h = worst_os = worst_fl = 0.0
        for p in plants:
            T.PLANT.update(p); s = T.score(c); ps = T.pursuit_score(c)
            worst_h = max(worst_h, s["hunt_ptp_deg"]); worst_os = max(worst_os, s["overshoot"]); worst_fl = max(worst_fl, ps["flick_overshoot"])
        T.PLANT.update(nominal)
        rr = replay_rms(c); ps = T.pursuit_score(c); s = T.score(c)
        ok = worst_h < 0.5 and worst_os < 0.15
        rows.append((ok, rr, kp, lo, hi, mp, acc, worst_h, worst_os, worst_fl, ps["fly_out_of_frame"], s["settle_s"]))
        print(f"{'OK ' if ok else 'BAD'} replay {rr:5.2f} deg | KP {kp} FF ramp {lo:.0f}-{hi:.0f} maxpred {mp:.0f} acc {acc:.0f} | worst hunt {worst_h:.2f} step_os {worst_os:.2f} flick_os {worst_fl:.1f} | fly_out {ps['fly_out_of_frame']:.2f} settle {s['settle_s']:.2f}", flush=True)
    good = sorted([r for r in rows if r[0]], key=lambda r: r[1])
    print("\nBEST ROBUST:")
    for r in good[:5]:
        print(f"replay {r[1]:.2f} deg  KP {r[2]} FF ramp {r[3]:.0f}-{r[4]:.0f} maxpred {r[5]:.0f} acc {r[6]:.0f}  worst flick_os {r[9]:.1f} fly_out {r[10]:.2f} settle {r[11]:.2f}")

if __name__ == "__main__":
    main()
