"""Label-error candidates by model disagreement ("confident learning" style). Read-only: models are only loaded for inference.

Both existing RAVAN checkpoints (Model A = my_model4 lineage, and the Feb-25 run my_model2.pt) were TRAINED on (most of) these labels, so when a
model is confident about a rocket that has no ground-truth box, or cannot reproduce a ground-truth box it trained on, the label is a suspect.
Outputs docs/model_b/data/label_review.json and contact sheets docs/model_b/img/review_*.jpg for a human look. Edits no label.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
import ravan_bench as RB                                    # noqa: E402  (iou_matrix)

DS = os.path.join(ROOT, "datasets", "ravan_model_b")
MODELS = {"A": os.path.join(ROOT, "models", "ravan_custom", "ravan_model.pt"), "B_my_model2": os.path.join(os.path.dirname(ROOT), "yolo", "my_model2.pt")}


def main() -> int:
    from ultralytics import YOLO
    meta = json.load(open(os.path.join(DS, "meta.json"), encoding="utf-8"))
    names = sorted(meta, key=lambda n: (meta[n]["scene"], meta[n]["order"]))
    imgs = {n: cv2.imread(os.path.join(DS, "images", n)) for n in names}
    out: Dict = {"models": {}}
    for mk, mp in MODELS.items():
        yolo = YOLO(mp, task="detect")
        rows = []
        for n in names:
            im, m = imgs[n], meta[n]
            H, W = im.shape[:2]
            gt = np.array([[(b["xc"] - b["w"] / 2) * W, (b["yc"] - b["h"] / 2) * H, (b["xc"] + b["w"] / 2) * W, (b["yc"] + b["h"] / 2) * H] for b in m["boxes"]], np.float32).reshape(-1, 4)
            gc = np.array([b["cls"] for b in m["boxes"]], int)
            r = yolo.predict(im, imgsz=640, conf=0.25, device=0, half=True, verbose=False)[0]
            db = r.boxes.xyxy.cpu().numpy().astype(np.float32); dc = r.boxes.conf.cpu().numpy(); dk = r.boxes.cls.cpu().numpy().astype(int)
            ious = RB.iou_matrix(db, gt)
            rows.append(dict(name=n, scene=m["scene"], gt=gt.tolist(), gc=gc.tolist(), det=db.tolist(), conf=dc.tolist(), cls=dk.tolist()))
        out["models"][mk] = rows
        del yolo
    # ---- candidates
    cand_missing, cand_class, cand_unfit = [], [], []
    for i, n in enumerate(names):
        for mk in MODELS:
            row = out["models"][mk][i]
            gt = np.array(row["gt"]).reshape(-1, 4); det = np.array(row["det"]).reshape(-1, 4); conf = np.array(row["conf"]); cls = np.array(row["cls"])
            ious = RB.iou_matrix(det, gt)
            for d in range(len(det)):
                best = ious[d].max() if len(gt) else 0.0
                if conf[d] >= 0.5 and best < 0.3:
                    cand_missing.append(dict(name=n, model=mk, conf=float(conf[d]), cls=int(cls[d]), box=det[d].tolist()))
                elif conf[d] >= 0.5 and best >= 0.5 and cls[d] != row["gc"][int(ious[d].argmax())]:
                    cand_class.append(dict(name=n, model=mk, conf=float(conf[d]), pred=int(cls[d]), gt=row["gc"][int(ious[d].argmax())], box=det[d].tolist()))
            for g in range(len(gt)):
                best = ious[:, g].max() if len(det) else 0.0
                if best < 0.3:
                    cand_unfit.append(dict(name=n, model=mk, gt_cls=row["gc"][g], box=gt[g].tolist(), best_iou_any_det=float(best)))
    # a "missing label" suspect needs agreement of BOTH models (or one very confident)
    key = lambda c: (c["name"], round(c["box"][0] / 50), round(c["box"][1] / 50))
    both = {}
    for c in cand_missing:
        both.setdefault(key(c), []).append(c)
    missing = [v[0] | {"models": sorted({x["model"] for x in v})} for v in both.values() if len({x["model"] for x in v}) == 2 or max(x["conf"] for x in v) >= 0.75]
    unfit_both = {}
    for c in cand_unfit:
        unfit_both.setdefault((c["name"], tuple(round(x / 50) for x in c["box"])), []).append(c)
    unfit = [v[0] | {"models": sorted({x["model"] for x in v})} for v in unfit_both.values() if len({x["model"] for x in v}) == 2]
    out["summary"] = {"images": len(names), "missing_label_suspects": len(missing), "unfit_gt_suspects_both_models": len(unfit),
                      "class_disagreements": len({(c["name"]) for c in cand_class}),
                      "by_scene_missing": {s: sum(1 for c in missing if c["name"].startswith(s)) for s in ("S1", "S2", "S3")},
                      "by_scene_unfit": {s: sum(1 for c in unfit if c["name"].startswith(s)) for s in ("S1", "S2", "S3")}}
    out["missing"] = sorted(missing, key=lambda c: -c["conf"])
    out["unfit"] = unfit
    out["class_disagree"] = cand_class
    os.makedirs(os.path.join(ROOT, "docs", "model_b", "data"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "docs", "model_b", "data", "label_review.json"), "w"), indent=1, default=float)

    def sheet(items, path, kind):
        tiles = []
        for c in items[:30]:
            im = imgs[c["name"]].copy(); m = meta[c["name"]]; H, W = im.shape[:2]
            th = max(3, W // 220)
            for b in m["boxes"]:
                x1, y1, x2, y2 = (b["xc"] - b["w"] / 2) * W, (b["yc"] - b["h"] / 2) * H, (b["xc"] + b["w"] / 2) * W, (b["yc"] + b["h"] / 2) * H
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255) if b["cls"] == 0 else (0, 200, 0), th)          # ground truth: red=Foe, green=Friendly
            x1, y1, x2, y2 = c["box"]
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), th + 2)                                       # the suspect box: yellow
            cv2.putText(im, f"{kind} {c['name'][:6]} " + (f"conf {c['conf']:.2f} {['Foe','Friendly'][c['cls']]}" if "conf" in c else f"GT {['Foe','Friendly'][c['gt_cls']]}"), (10, 50), 0, max(1.2, W / 800), (255, 255, 255), max(2, th), cv2.LINE_AA)
            tiles.append(cv2.resize(im, (480, 360) if W >= H else (270, 360)))
        rows = []
        for i in range(0, len(tiles), 6):
            row = tiles[i:i + 6]
            row = [cv2.copyMakeBorder(t, 0, 360 - t.shape[0], 0, 480 - t.shape[1], cv2.BORDER_CONSTANT, value=0) for t in row]
            row += [np.zeros((360, 480, 3), np.uint8)] * (6 - len(row))
            rows.append(np.hstack(row))
        if rows:
            cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])

    img_dir = os.path.join(ROOT, "docs", "model_b", "img")
    sheet(out["missing"], os.path.join(img_dir, "review_missing_label_suspects.jpg"), "MISSING?")
    sheet(unfit, os.path.join(img_dir, "review_unfit_gt_suspects.jpg"), "UNFIT?")
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
