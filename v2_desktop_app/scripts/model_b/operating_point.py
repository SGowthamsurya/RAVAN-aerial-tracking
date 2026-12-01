"""Recall / false-positive trade-off by confidence threshold, so Model B's threshold is CHOSEN from measurements (DETR scores are not calibrated like YOLO scores).

    .venv_train\Scripts\python scripts/model_b/operating_point.py --engine A --engine rfdetr:<ckpt> --protocol few_foam --part test
Positives: held-out photos (recall, precision, centre error, Foe<->Friendly confusions at each threshold).  Negatives: the same photos with every rocket inpainted away (false positives).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ravan_bench as RB                                      # noqa: E402

THRS = [0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", action="append", required=True)
    ap.add_argument("--protocol", default="few_foam")
    ap.add_argument("--part", default="test")
    ap.add_argument("--root", default=os.path.join(RB.ROOT, "datasets", "ravan_model_b_v2"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    imgs = RB.load_eval_images(a.protocol, a.part, root=a.root)
    out = {}
    for spec in a.engine:
        name, _, arg = spec.partition(":")
        eng = RB.ENGINE_FACTORIES[name](arg)
        pos, neg = [], []
        for im in imgs:
            if hasattr(eng, "reset_state"):
                eng.reset_state()
            d, _ = eng.infer(im.frame)
            pos.append((im.gt_xyxy, im.gt_cls, RB._to_det(d)))
            if hasattr(eng, "reset_state"):
                eng.reset_state()
            dn, _ = eng.infer(RB._remove_boxes(im.frame, im.gt_xyxy))
            neg.append(np.asarray(dn.conf, np.float32))
        rows = []
        for t in THRS:
            s = RB.score_detections(pos, op_conf=t)
            rows.append(dict(thr=t, recall=s["recall@op"], precision=s["precision@op"], FP_pos_img=s["FP_per_image@op"], centre_err=s["centre_err_px"],
                             confusions=s["class_confusions@op"], FP_neg_img=float(np.mean([int((c >= t).sum()) for c in neg])), neg_imgs_with_FP=float(np.mean([bool((c >= t).any()) for c in neg]))))
        out[spec] = rows
        print(f"\n{spec[-60:]}   ({len(imgs)} photos)")
        print("  thr   recall  precision  FP/img(pos)  FP/img(rocket-free)  imgs-with-FP(rocket-free)  confusions")
        for r in rows:
            print(f"  {r['thr']:.2f}   {r['recall']:.2f}    {r['precision']:.2f}       {r['FP_pos_img']:.3f}        {r['FP_neg_img']:.3f}               {100 * r['neg_imgs_with_FP']:5.1f} %                 {r['confusions']}")
        if hasattr(eng, "close"):
            eng.close()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
