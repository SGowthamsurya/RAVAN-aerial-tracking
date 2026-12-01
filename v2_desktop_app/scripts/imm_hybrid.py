import dataclasses, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ablation import ev, base
for tag, kw in (("CV", dict(predictor="cv")), ("IMM .85/150 + moving-velocity pursuit", dict(predictor="imm", imm_p_stay=0.85, imm_q_cv=150.0)),
                ("IMM .85/250 + moving-velocity pursuit", dict(predictor="imm", imm_p_stay=0.85, imm_q_cv=250.0))):
    e, l, f = ev(dataclasses.replace(base, **kw))
    print(f"{tag:40s}: real-path err {e:5.2f} deg, losses {l:4.1f}/min, fly-through out {f:3.0f}%", flush=True)
