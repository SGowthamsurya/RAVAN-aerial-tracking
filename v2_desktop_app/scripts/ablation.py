import dataclasses, itertools, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tune_tilt as T
from robust_search import PATHS
from config import load_config
T.PLANT.update(dict(cam_latency=0.16, slew=220., servo_tau=0.05, drop_prob=0.05, blur_dps=60.0, blur_p=0.5, reacq_frames=2))
base = dataclasses.replace(load_config(), servo_x_enabled=False)
def ev(c):
    rows = []
    for seed in (1, 2, 3):
        for f, dur in PATHS:
            r = T.simulate(c, f, dur, seed=seed); k = r["t"] > 1.0
            rows.append((float(np.sqrt(np.mean(r["err"][k] ** 2))), r["n_lost"] / dur * 60))
    fly = T.simulate(c, T.flythrough, 3.0, seed=8); m = fly["t"] > 1.0
    a = np.array(rows); return a[:, 0].mean(), a[:, 1].mean(), np.mean(np.abs(fly["err"][m]) > 19.3) * 100
extra = sys.argv[1:]
if __name__ == "__main__":
  for pred, mid, search, pursuit in itertools.product(["imm", "cv"], [True, False], [True, False], [True, False]):
      if not pursuit and (mid or search):
          continue
      c = dataclasses.replace(base, predictor=pred, pursuit_mid_frame=mid, search_enabled=search, pursuit_enabled=pursuit)
      e, l, f = ev(c)
      print(f"predictor {pred:3s} pursuit {str(pursuit):5s} mid-frame {str(mid):5s} search {str(search):5s}: real-path err {e:5.2f} deg, losses {l:4.1f}/min, fly-through out {f:3.0f}%", flush=True)
