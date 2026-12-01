import dataclasses, itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ablation import ev, base
for acc, keep, mid in itertools.product([3000.0, 6000.0], [True, False], [True, False]):
    e, l, f = ev(dataclasses.replace(base, predictor="cv", max_servo_acceleration=acc, keep_filter_when_lost=keep, pursuit_mid_frame=mid))
    print(f"cv acc {acc:4.0f} keep-filter {str(keep):5s} mid-frame {str(mid):5s}: real-path err {e:5.2f} deg, losses {l:4.1f}/min, fly-through out {f:3.0f}%", flush=True)
