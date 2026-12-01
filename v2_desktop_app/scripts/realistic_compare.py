"""Realistic rig simulation (detection drops, motion-blur misses, 2-frame re-acquisition): run from EACH variant's folder so each uses
its own controller code. Prints real-path tracking error, losses, time out of frame, fly-through recovery, stationary behaviour."""
import dataclasses, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tune_tilt as T
from robust_search import PATHS
from config import load_config
REAL = dict(cam_latency=0.16, slew=220., servo_tau=0.05, drop_prob=0.05, blur_dps=60.0, blur_p=0.5, reacq_frames=2)
cfg = dataclasses.replace(load_config(), servo_x_enabled=False)
half = 19.7
rows = []
for seed in (1, 2, 3):
    T.PLANT.update(REAL)
    for f, dur in PATHS:
        r = T.simulate(cfg, f, dur, seed=seed)
        k = r["t"] > 1.0
        rows.append((float(np.sqrt(np.mean(r["err"][k] ** 2))), r["n_lost"] / dur * 60, float(np.mean(np.abs(r["err"][k]) > 0.98 * half))))
rr = np.array(rows)
fly = T.simulate(cfg, T.flythrough, 3.0, seed=8); m = fly["t"] > 1.0
still = T.simulate(cfg, lambda t: 3.0, 6.0, seed=9)
print(f"{os.path.basename(ROOT):24s} real paths: err {rr[:,0].mean():5.2f} deg | losses {rr[:,1].mean():5.1f}/min | out of frame {rr[:,2].mean()*100:4.1f}% || "
      f"fly-through out of frame {np.mean(np.abs(fly['err'][m]) > 0.98*half)*100:4.0f}% || still target: final err {abs(still['err'][-1]):.2f} deg, motion last 3s {np.ptp(still['theta'][still['t']>3]):.2f} deg")
