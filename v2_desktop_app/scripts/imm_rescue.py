import dataclasses, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ablation import ev, base
for tag, kw in (("imm pstay .85 qcv 400", dict(imm_p_stay=0.85, imm_q_cv=400.0)),
                ("imm pstay .7 qcv 400", dict(imm_p_stay=0.7, imm_q_cv=400.0)),
                ("imm pstay .85 qcv 150", dict(imm_p_stay=0.85, imm_q_cv=150.0))):
    e, l, f = ev(dataclasses.replace(base, predictor="imm", **kw))
    print(f"{tag:24s}: real-path err {e:5.2f} deg, losses {l:4.1f}/min, fly-through out {f:3.0f}%", flush=True)
