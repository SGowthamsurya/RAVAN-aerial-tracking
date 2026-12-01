import dataclasses, itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ablation import ev, base
import tune_tilt as T
for mid, rh, cc in itertools.product([True, False], [2, 1], [0.1, 0.2]):
    T.PLANT["reacq_frames"] = rh
    e, l, f = ev(dataclasses.replace(base, pursuit_mid_frame=mid, reacquire_hits=rh, control_coast_s=cc))
    print(f"mid-frame {str(mid):5s} reacquire_hits {rh} control_coast {cc}: real-path err {e:5.2f} deg, losses {l:4.1f}/min, fly-through out {f:3.0f}%", flush=True)
