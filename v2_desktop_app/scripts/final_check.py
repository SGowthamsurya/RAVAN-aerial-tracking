import dataclasses, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ablation import ev, base
import tune_tilt as T
def check(tag, c):
    T.PLANT.update(dict(cam_latency=0.16, slew=220., servo_tau=0.05, drop_prob=0.05, blur_dps=60.0, blur_p=0.5, reacq_frames=2))
    e, l, _ = ev(c)
    fo = []
    for cl in (0.13, 0.16, 0.20):
        T.PLANT.update(dict(cam_latency=cl))
        for seed in (8, 11, 12, 13):
            f = T.simulate(c, T.flythrough, 3.0, seed=seed); m = (f["t"] > 1.0) & (f["t"] < 2.3)    # before the target passes the tilt's reach
            fo.append(float((abs(f["err"][m]) > 19.3).mean()))
    T.PLANT.update(dict(cam_latency=0.16)); s = T.score(c); p = T.pursuit_score(c)
    print(f"{tag:34s} hand paths err {e:5.2f} deg losses {l:4.1f}/min | fly-through (reachable part) out mean {np.mean(fo):.2f} worst {max(fo):.2f} | flick os {p['flick_overshoot']:.1f} | still jitter {s['still_jitter_dps']:.3f} hunt {s['hunt_ptp_deg']:.2f}", flush=True)
if __name__ == "__main__":
    check("sustained-flight pursuit (new)", base)
    check("  + pursuit tau 0.35", dataclasses.replace(base, pursuit_tau_s=0.35, pursuit_max_deg=20.0))
    check("  sustained ratio 0.75", dataclasses.replace(base, sustained_ratio=0.75))
