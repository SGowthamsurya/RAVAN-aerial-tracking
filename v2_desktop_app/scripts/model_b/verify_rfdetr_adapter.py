"""Check detr_inference.RFDETREngine against the library's own predict() on real held-out frames (same weights, same frames)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import ravan_bench as RB
from detr_inference import RFDETREngine

ckpt = sys.argv[1]
imgs = RB.load_eval_images("few_foam", "test", root=RB.DS.replace("ravan_model_b", "ravan_model_b_v2"))[:: 6][:12]
eng = RFDETREngine(ckpt); eng.warmup((720, 1280), iterations=10)
from rfdetr import RFDETR
lib = RFDETR.from_checkpoint(ckpt)
agree = tot = 0; dconf = []; ious = []
for im in imgs:
    d, _ = eng.infer(im.frame)
    mine = [(d.xyxy[i], d.conf[i], d.cls[i]) for i in range(len(d)) if d.conf[i] >= 0.3]
    rgb = im.frame[..., ::-1].copy()
    r = lib.predict(rgb, threshold=0.3)
    ref = [(r.xyxy[i], r.confidence[i], r.class_id[i]) for i in range(len(r))]
    tot += max(len(ref), len(mine))
    for b, c, k in ref:
        best = max(((RB.iou_matrix(np.array([b], np.float32), np.array([m[0]], np.float32))[0, 0], m) for m in mine), default=(0, None), key=lambda t: t[0])
        if best[1] is not None and best[0] > 0.9 and best[1][2] == k:
            agree += 1; ious.append(best[0]); dconf.append(abs(best[1][1] - c))
print(f"frames {len(imgs)} | detections >=0.3: library+mine union-size {tot}, matched (IoU>0.9, same class) {agree}")
print(f"mean IoU of matched {np.mean(ious):.4f} | mean |conf diff| {np.mean(dconf):.4f} | max |conf diff| {np.max(dconf):.4f}")
