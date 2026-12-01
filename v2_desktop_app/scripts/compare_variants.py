"""Prototype (CV predictor) vs Path Prediction (IMM STILL+CV, damped forecast) on the rig model: real recorded paths, fly-through,
flick, stationary, across 12 plant variants. Usage: python scripts/compare_variants.py [KP ...]"""
import dataclasses, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tune_tilt as T
from robust_search import replay_rms
from config import load_config
plants = [dict(cam_latency=cl, slew=sl, servo_tau=tau) for cl in (0.13, 0.16, 0.20) for sl in (180., 240.) for tau in (0.03, 0.07)]
nominal = dict(cam_latency=0.16, slew=220., servo_tau=0.05)
base = dataclasses.replace(load_config(), servo_x_enabled=False)
kps = [float(a) for a in sys.argv[1:]] or [3.0]
variants = []
for kp in kps:
    variants.append((f"PROTOTYPE   cv          KP {kp}", dataclasses.replace(base, kp_y=kp, kp_x=kp, predictor="cv", predict_damp_tau_s=0.0)))
    variants.append((f"PATH PRED   imm damped  KP {kp}", dataclasses.replace(base, kp_y=kp, kp_x=kp)))
for name, c in variants:
    wh = wo = wf = 0.0
    for p in plants:
        T.PLANT.update(p); s = T.score(c); ps = T.pursuit_score(c)
        wh, wo, wf = max(wh, s["hunt_ptp_deg"]), max(wo, s["overshoot"]), max(wf, ps["flick_overshoot"])
    T.PLANT.update(nominal); rr = replay_rms(c); ps = T.pursuit_score(c); s = T.score(c)
    ok = "OK " if wh < 0.5 and wo < 0.15 else "BAD"
    print(f"{ok} {name}: real-path err {rr:5.2f} deg | settle {s['settle_s']:.2f}s still-jitter {s['still_jitter_dps']:.3f} | fly out {ps['fly_out_of_frame']:.2f} | worst: hunt {wh:.2f} step_os {wo:.2f} flick_os {wf:.1f}", flush=True)
