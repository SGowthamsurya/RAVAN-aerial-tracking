import dataclasses, itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tune_tilt as T
from robust_search import replay_rms
from config import load_config
plants = [dict(cam_latency=cl, slew=sl, servo_tau=tau) for cl in (0.13, 0.16, 0.20) for sl in (180., 240.) for tau in (0.03, 0.07)]
nominal = dict(cam_latency=0.16, slew=220., servo_tau=0.05)
base = dataclasses.replace(load_config(), servo_x_enabled=False)
for pred, tau, kp, ffhi in itertools.product(["imm", "cv"], [0.0, 0.3, 0.6], [3.0, 3.5], [45.0, 30.0]):
    c = dataclasses.replace(base, predictor=pred, predict_damp_tau_s=tau, kp_x=kp, kp_y=kp, fast_speed_hi_deg_s=ffhi, fast_speed_lo_deg_s=min(15.0, ffhi / 3))
    wh = wo = wf = 0.0
    for p in plants:
        T.PLANT.update(p); s = T.score(c); ps = T.pursuit_score(c)
        wh, wo, wf = max(wh, s["hunt_ptp_deg"]), max(wo, s["overshoot"]), max(wf, ps["flick_overshoot"])
    T.PLANT.update(nominal); rr = replay_rms(c); s = T.score(c)
    ok = "OK " if wh < 0.5 and wo < 0.15 else "BAD"
    print(f"{ok} {pred:3s} tau {tau:.1f} KP {kp} ff_hi {ffhi:.0f}: real-path {rr:5.2f} settle {s['settle_s']:.2f} | worst hunt {wh:.2f} step_os {wo:.2f} flick_os {wf:.1f}", flush=True)
