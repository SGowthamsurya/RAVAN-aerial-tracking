"""Training export = the v2 photo dataset + REVIEWED frames from recorded takes (datasets/ravan_video). Originals and v2 are never modified.

Only takes with an entry in datasets/ravan_video/labels/<session>/review.json are used (unreviewed labels can never leak into training). Review entry:
    "<take>.avi": {"reject": [t, ...], "reject_ranges": [[a, b], ...], "fix": {"t": [x1, y1, x2, y2, cls]}, "drop_take": false, "notes": "..."}
Split by WHOLE TAKES: take 1 of every scenario -> training (its last --val-frac, behind a --buffer gap, -> validation), take 2 -> held-out test (never exported;
eval_video.py reads it straight from the video). Frame strides avoid flooding training with near-identical frames: still 6, slow 3, fast 2 (every
blurred / dim frame that needed gap-filling is kept), empty scenes 10 (plus every frame where the old model raised a false alarm = real hard negatives).

    python scripts/model_b/build_video_dataset.py --session session_01 --name video01_plus_v2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Dict, Optional

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "datasets", "ravan_video")
V2EXP = os.path.join(ROOT, "datasets", "ravan_model_b_v2", "export")
CATS = [{"id": 0, "name": "Foe", "supercategory": "none"}, {"id": 1, "name": "Friendly", "supercategory": "none"}]
STRIDE = {"still": 6, "slow": 3, "fast": 2, "empty": 10, "friendly": 3}


def load_reviewed_labels(session: str, take_file: str) -> Optional[Dict[int, dict]]:
    """Labels of one take; None if the take has no reviewed labels.
    Rocket takes: the hand labels in manual.json (label_sheets.py / label_tool.py): a box, "none" (no rocket visible = negative) or "skip" (unsure, excluded).
    Empty-scene takes: every frame negative, once the take has an entry in review.json (checked by eye)."""
    mp = os.path.join(VID, "labels", session, "manual.json")
    if os.path.isfile(mp):
        man = json.load(open(mp, encoding="utf-8")).get(take_file)
        if man:
            out = {int(t): dict(boxes=[list(map(float, v[:4])) + [int(v[4])]] if isinstance(v, list) else [], source="manual")
                   for t, v in man.items() if v != "skip"}
            # the webcam repeats every image (byte-identical copies, see video_frames.py): a label holds for every copy of the same image
            from video_frames import run_ids
            ids = run_ids(session, take_file)
            by_run = {}
            for t, L in out.items():
                if t < len(ids) and (ids[t] not in by_run or (L["boxes"] and not by_run[ids[t]]["boxes"])):
                    by_run[ids[t]] = L
            for t, r in enumerate(ids):
                if t not in out and r in by_run:
                    out[t] = dict(by_run[r], propagated=True)
            return out
    lp = os.path.join(VID, "labels", session, take_file.replace(".avi", ".json"))
    rp = os.path.join(VID, "labels", session, "review.json")
    if not (os.path.isfile(lp) and os.path.isfile(rp)):
        return None
    rev = json.load(open(rp, encoding="utf-8")).get(take_file)
    if rev is None or rev.get("drop_take"):
        return None
    raw = json.load(open(lp, encoding="utf-8"))["labels"]
    labels = {int(t): v for t, v in raw.items()}
    rej = set(int(t) for t in rev.get("reject", []))
    for a, b in rev.get("reject_ranges", []):
        rej.update(range(int(a), int(b) + 1))
    for t in rej:
        labels.pop(t, None)
    for t, box in rev.get("fix", {}).items():
        t = int(t)
        src = labels.get(t, {}).get("source", "manual")
        labels[t] = dict(boxes=[] if box is None else [list(map(float, box[:4])) + [int(box[4])]], source=src if src != "manual" else "manual", fixed=True)
    return labels


def kind(scenario: str) -> str:
    return scenario.split("_")[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="deploy_all__plain", help="v2 export whose coco/train + coco/valid are included")
    ap.add_argument("--train-take", type=int, default=1)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--buffer", type=int, default=15)
    a = ap.parse_args()
    out = os.path.join(VID, "export", a.name, "coco")
    if os.path.isdir(out):
        shutil.rmtree(out)
    data = {}
    for part, src_part in (("train", "train"), ("valid", "valid")):
        d = os.path.join(out, part)
        os.makedirs(d, exist_ok=True)
        src = os.path.join(V2EXP, a.base, "coco", src_part)
        coco = json.load(open(os.path.join(src, "_annotations.coco.json"), encoding="utf-8"))
        for im in coco["images"]:
            shutil.copyfile(os.path.join(src, im["file_name"]), os.path.join(d, im["file_name"]))
        data[part] = dict(images=list(coco["images"]), annotations=list(coco["annotations"]))
    base_counts = {p: len(v["images"]) for p, v in data.items()}
    stats = {}

    def add(part, fn, W, H, boxes):
        D = data[part]
        iid = max([im["id"] for im in D["images"]], default=0) + 1
        D["images"].append(dict(id=iid, file_name=fn, width=int(W), height=int(H)))
        nid = max([an["id"] for an in D["annotations"]], default=0)
        for b in boxes:
            nid += 1
            x1, y1, x2, y2 = [float(v) for v in b[:4]]
            D["annotations"].append(dict(id=nid, image_id=iid, category_id=int(b[4]), bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))

    for s in a.session:
        man = json.load(open(os.path.join(VID, "raw", s, "session.json"), encoding="utf-8"))
        for seg in man["segments"]:
            if seg["take"] != a.train_take:
                continue
            labels = load_reviewed_labels(s, seg["file"])
            if labels is None:
                print("not reviewed / dropped:", seg["file"])
                continue
            k = kind(seg["scenario"])
            ts = sorted(labels)
            if not ts:
                continue
            cut = ts[0] + int((1 - a.val_frac) * (ts[-1] - ts[0]))
            sel = {}
            for t in ts:
                L = labels[t]
                part = "valid" if t >= cut else ("train" if t < cut - a.buffer else None)
                if part is None:
                    continue
                keep = (t % STRIDE[k] == 0) or L["source"] in ("B-low", "motion-colour", "fg-colour", "manual") or L.get("fixed") or (k == "empty" and L.get("model_dets") and t % 5 == 0)
                if keep:
                    sel[t] = part
            cap = cv2.VideoCapture(os.path.join(VID, "raw", s, seg["file"]))
            t = -1
            st = stats.setdefault(seg["scenario"], dict(train=0, valid=0, positives=0, negatives=0, blurred_filled=0))
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                t += 1
                if t not in sel:
                    continue
                part = sel[t]
                fn = f"{s}_{os.path.splitext(seg['file'])[0]}_{t:04d}.jpg"
                cv2.imwrite(os.path.join(out, part, fn), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
                L = labels[t]
                add(part, fn, f.shape[1], f.shape[0], L["boxes"])
                st[part] += 1
                st["positives" if L["boxes"] else "negatives"] += 1
                st["blurred_filled"] += int(L["source"] in ("B-low", "motion-colour", "fg-colour"))
            cap.release()
    for part, D in data.items():
        json.dump(dict(images=D["images"], annotations=D["annotations"], categories=CATS), open(os.path.join(out, part, "_annotations.coco.json"), "w"), indent=0)
    man_out = dict(name=a.name, sessions=a.session, base=a.base, base_counts=base_counts, final_counts={p: len(v["images"]) for p, v in data.items()},
                   per_scenario=stats, strides=STRIDE, train_take=a.train_take, val_frac=a.val_frac, buffer=a.buffer)
    json.dump(man_out, open(os.path.join(VID, "export", a.name, "manifest.json"), "w"), indent=1)
    print(json.dumps(man_out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
