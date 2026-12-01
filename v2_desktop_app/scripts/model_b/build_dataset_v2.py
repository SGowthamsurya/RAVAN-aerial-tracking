"""Derived training dataset v2 (originals and datasets/ravan_model_b are never modified).

Every change is explicit, logged in datasets/ravan_model_b_v2/corrections.json and was checked by eye on a contact sheet:
  relabel   S2_024 box0, S2_025 box0, S2_047 box1 : a RED rocket was labelled Friendly -> Foe
  refit     S2_008, S2_009, S2_010, S2_022        : boxes shifted off / cut through the rocket -> re-fitted to the colour-segmented rocket
  remove    S1_033 box1                            : stray 8x8 px box (a mis-click)
  drop      S3_089, S3_091                         : byte-identical duplicates of S3_088 / S3_090
  add S4    75 photos of Model-A-era paper rockets in `Model/Yolo/Imag` that have no label file anywhere on disk. The Feb-25 run (my_model2.pt) was
            trained on exactly these (its recorded class counts equal d1 + 75 Foe boxes), so its predictions reconstruct its training labels;
            each reconstructed box was reviewed on a contact sheet.  Marked source="reconstructed".
  add S5    17 newest photos (`yolo/reference_images`, foam flame rocket = the data.zip object): box fitted by colour, reviewed.  source="colour-fit".

Scenes: S1,S2 paper rockets (d1.zip) | S3 foam rocket (data.zip) | S4 paper rockets (reconstructed) | S5 foam rocket (colour-fit)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WS = os.path.abspath(os.path.join(ROOT, ".."))
V1 = os.path.join(ROOT, "datasets", "ravan_model_b")
V2 = os.path.join(ROOT, "datasets", "ravan_model_b_v2")
IMG_OUT = os.path.join(ROOT, "docs", "model_b", "img")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")


# ------------------------------------------------------------------ colour fitting
def masks(bgr: np.ndarray) -> Dict[str, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return {"red": ((h <= 8) | (h >= 165)) & (s >= 120) & (v >= 90),
            "green": (h >= 40) & (h <= 95) & (s >= 60) & (v >= 40),
            "yellow": (h >= 18) & (h <= 35) & (s >= 150) & (v >= 150),
            "dark": (v <= 70)}


def fit_by_colour(im: np.ndarray, seed: Tuple[float, float, float, float], colour: str, expand: float = 1.7, pad: float = 0.03,
                  extra: Tuple[str, ...] = ()) -> Tuple[int, int, int, int] | None:
    H, W = im.shape[:2]
    x1, y1, x2, y2 = seed
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    wx1, wy1, wx2, wy2 = int(max(0, cx - w * expand / 2)), int(max(0, cy - h * expand / 2)), int(min(W, cx + w * expand / 2)), int(min(H, cy + h * expand / 2))
    m = masks(im)
    sel = m[colour].copy()
    for e in extra:
        sel |= m[e]
    sel = sel[wy1:wy2, wx1:wx2].astype(np.uint8)
    k = max(9, int(0.04 * max(wx2 - wx1, wy2 - wy1)) | 1)
    sel = cv2.morphologyEx(sel, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sel, connectivity=8)
    if n <= 1:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= 0.10 * areas.max()]
    xs = min(st[i, cv2.CC_STAT_LEFT] for i in keep); ys = min(st[i, cv2.CC_STAT_TOP] for i in keep)
    xe = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in keep); ye = max(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in keep)
    px, py = int(pad * (xe - xs)), int(pad * (ye - ys))
    return (max(0, xs + wx1 - px), max(0, ys + wy1 - py), min(W, xe + wx1 + px), min(H, ye + wy1 + py))


def sheet(tiles: List[np.ndarray], path: str, cols: int, cell: Tuple[int, int]) -> None:
    rows = []
    for i in range(0, len(tiles), cols):
        row = [cv2.resize(t, cell) for t in tiles[i:i + cols]]
        row += [np.zeros((cell[1], cell[0], 3), np.uint8)] * (cols - len(row))
        rows.append(np.hstack(row))
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def draw_boxes(im: np.ndarray, boxes: List[Tuple[int, Tuple[float, float, float, float]]], note: str = "", old=None) -> np.ndarray:
    out = im.copy()
    th = max(4, out.shape[1] // 200)
    if old:
        for c, b in old:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), max(2, th // 2))      # yellow: the ORIGINAL box
    for c, b in boxes:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255) if c == 0 else (0, 255, 0), th)
    if note:
        cv2.putText(out, note, (10, 50), 0, max(1.2, out.shape[1] / 800), (255, 255, 255), max(2, th), cv2.LINE_AA)
    return out


def main() -> int:
    from ultralytics import YOLO
    meta1 = json.load(open(os.path.join(V1, "meta.json"), encoding="utf-8"))
    recs: Dict[str, dict] = {}
    for n, m in meta1.items():
        W, H = m["w"], m["h"]
        recs[n] = dict(src=os.path.join(V1, "images", n), scene=m["scene"], set=m["set"], photo_id=m["photo_id"], w=W, h=H, source="original",
                       boxes=[[b["cls"], (b["xc"] - b["w"] / 2) * W, (b["yc"] - b["h"] / 2) * H, (b["xc"] + b["w"] / 2) * W, (b["yc"] + b["h"] / 2) * H] for b in m["boxes"]])
    log: List[dict] = []
    review = {"refit": [], "relabel": []}

    def key(prefix: str) -> str:
        return next(n for n in recs if n.startswith(prefix))

    # ---- relabel -------------------------------------------------------------------------------------------------------
    for pre, idx in (("S2_024", 0), ("S2_025", 0), ("S2_047", 1)):
        n = key(pre)
        recs[n]["boxes"][idx][0] = 0
        log.append(dict(op="relabel", image=n, box_index=idx, old="Friendly", new="Foe", reason="the boxed rocket is red (verified by eye)"))
        review["relabel"].append((n, [(b[0], b[1:]) for b in recs[n]["boxes"]]))
    # ---- refit (placed by eye on gridded 1280x720 renderings, see docs/model_b/img/grid_S2_0xx.jpg; the colour segmenter was fooled by a red/brown shelf) ----
    MANUAL = {"S2_008": {0: [522, 298, 798, 608], 1: [455, 135, 758, 372]},          # box index -> [x1, y1, x2, y2]
              "S2_009": {0: [372, 258, 828, 648], 1: [588, 0, 995, 338]},
              "S2_010": {0: [578, 298, 720, 462], 1: [540, 205, 700, 335]},
              "S2_022": {0: [305, 105, 968, 518]}}
    for pre, fixes in MANUAL.items():
        n = key(pre)
        im = cv2.imread(recs[n]["src"])
        old = [(b[0], b[1:]) for b in recs[n]["boxes"]]
        for i, nb in fixes.items():
            b = recs[n]["boxes"][i]
            log.append(dict(op="refit_manual", image=n, box_index=int(i), cls=("Foe" if b[0] == 0 else "Friendly"), old=[round(float(v)) for v in b[1:]], new=nb,
                            reason="box did not enclose the rocket (shifted / cut by the image edge)"))
            recs[n]["boxes"][i] = [b[0], *map(float, nb)]
        review["refit"].append((n, [(b[0], b[1:]) for b in recs[n]["boxes"]], old))
    # ---- remove stray / drop duplicates -----------------------------------------------------------------------------------
    n = key("S1_033")
    stray = recs[n]["boxes"].pop(1)
    log.append(dict(op="remove_box", image=n, box=[round(v) for v in stray[1:]], reason="8x8 px stray box (mis-click)"))
    for pre in ("S3_089", "S3_091"):
        n = key(pre)
        del recs[n]
        log.append(dict(op="drop_image", image=n, reason="byte-identical duplicate of the preceding image"))

    # ---- S4: reconstruct labels of the 75 unlabelled paper-rocket photos ------------------------------------------------------
    # accepted only when the evidence is strong: my_model2 (trained on these labels) is >= 0.8 confident, OR >= 0.5 confident AND Model A (read-only
    # inference) independently finds a Foe box with IoU >= 0.6 to it.  Everything else stays an UNLABELLED image (never an empty label = a false negative).
    sys.path.insert(0, HERE)
    import ravan_bench as RB
    lab_ids = {m["photo_id"] for m in meta1.values()}
    imag = os.path.join(WS, "Model", "Yolo", "Imag")
    extra = [os.path.join(imag, f) for f in sorted(os.listdir(imag)) if re.search(r"photo_(\d+)_y", f) and int(re.search(r"photo_(\d+)_y", f).group(1)) not in lab_ids]
    yolo_b = YOLO(os.path.join(WS, "yolo", "my_model2.pt"), task="detect")
    yolo_a = YOLO(os.path.join(ROOT, "models", "ravan_custom", "ravan_model.pt"), task="detect")          # read-only inference

    def foes(model, im):
        r = model.predict(im, imgsz=640, conf=0.20, device=0, half=True, verbose=False)[0]
        bx, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        return [(bx[i], float(cf[i])) for i in range(len(cf)) if cl[i] == 0]

    s4_tiles, rejected, order = [], [], 0
    for p in extra:
        im = cv2.imread(p)
        H, W = im.shape[:2]
        pid = int(re.search(r"photo_(\d+)_y", p).group(1))
        fb = foes(yolo_b, im)
        fa = foes(yolo_a, im)
        verdict, box, conf = "no detection", None, 0.0
        if fb:
            box, conf = max(fb, key=lambda t: t[1])
            ia = max([float(RB.iou_matrix(bx[None], np.asarray(box, np.float32)[None])[0, 0]) for bx, _ in fa] or [0.0])
            if conf >= 0.8 or (conf >= 0.5 and ia >= 0.6):
                verdict = "accepted"
            else:
                verdict = f"rejected (conf {conf:.2f}, ModelA IoU {ia:.2f})"
        if verdict == "accepted":
            name = f"S4_{order:03d}_{pid}{os.path.splitext(p)[1].lower()}"
            order += 1
            recs[name] = dict(src=p, scene="S4", set="Imag", photo_id=pid, w=W, h=H, source="reconstructed", conf=conf, boxes=[[0, *map(float, box)]])
            s4_tiles.append(draw_boxes(im, [(0, box)], f"{name[3:6]} {conf:.2f}"))
        else:
            rejected.append(dict(path=p, verdict=verdict))
    log.append(dict(op="add_scene", scene="S4", accepted=order, left_unlabelled=len(rejected), source="reconstructed with my_model2.pt, accepted only on two-model agreement",
                    unlabelled=rejected))
    miss = [r["path"] for r in rejected]
    # ---- S5: newest foam-rocket photos, colour fit -----------------------------------------------------------------------------
    ref = os.path.join(WS, "yolo", "reference_images")
    s5_tiles = []
    for j, f in enumerate(sorted(os.listdir(ref))):
        p = os.path.join(ref, f)
        im = cv2.imread(p)
        H, W = im.shape[:2]
        pid = int(re.search(r"photo_(\d+)_y", f).group(1))
        box = fit_by_colour(im, (0, 0, W, H), "red", expand=1.0, pad=0.02, extra=("yellow",))
        if j == 14:                                          # the colour fit also took the table and hand; placed by eye on a grid (docs/model_b/img/grid_S5_014.jpg)
            box = (262, 238, 508, 1042)
            log.append(dict(op="refit_manual", image=f"S5_014", new=list(box), reason="colour fit included table and hand"))
        name = f"S5_{j:03d}_{pid}{os.path.splitext(f)[1].lower()}"
        recs[name] = dict(src=p, scene="S5", set="reference", photo_id=pid, w=W, h=H, source="colour-fit", boxes=[[0, *map(float, box)]] if box else [])
        s5_tiles.append(draw_boxes(im, [(0, box)] if box else [], f"S5_{j:02d}"))
    log.append(dict(op="add_scene", scene="S5", images=len(s5_tiles), source="colour-fit of the foam rocket, reviewed"))

    # ---- review sheets ------------------------------------------------------------------------------------------------------
    os.makedirs(IMG_OUT, exist_ok=True)
    sheet([draw_boxes(cv2.imread(recs[n]["src"]), bx, n[:6], old) for n, bx, old in review["refit"]], os.path.join(IMG_OUT, "v2_review_refit.jpg"), 4, (480, 360))
    sheet([draw_boxes(cv2.imread(recs[n]["src"]), bx, n[:6] + " relabelled") for n, bx in review["relabel"]], os.path.join(IMG_OUT, "v2_review_relabel.jpg"), 3, (480, 360))
    sheet(s4_tiles, os.path.join(IMG_OUT, "v2_review_S4.jpg"), 10, (240, 180))
    sheet(s5_tiles, os.path.join(IMG_OUT, "v2_review_S5.jpg"), 6, (320, 240))

    # ---- write dataset ---------------------------------------------------------------------------------------------------------
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(V2, sub), exist_ok=True)
    meta2 = {}
    scenes = {}
    for n, r in sorted(recs.items(), key=lambda kv: (kv[1]["scene"], kv[1]["photo_id"], kv[0])):
        dst = os.path.join(V2, "images", n)
        if not os.path.isfile(dst):
            shutil.copyfile(r["src"], dst)
        bxs = []
        with open(os.path.join(V2, "labels", os.path.splitext(n)[0] + ".txt"), "w", encoding="utf-8") as fh:
            for c, x1, y1, x2, y2 in r["boxes"]:
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(r["w"]), x2), min(float(r["h"]), y2)
                xc, yc, bw, bh = (x1 + x2) / 2 / r["w"], (y1 + y2) / 2 / r["h"], (x2 - x1) / r["w"], (y2 - y1) / r["h"]
                fh.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                bxs.append(dict(cls=c, xc=xc, yc=yc, w=bw, h=bh))
        scenes.setdefault(r["scene"], []).append(n)
        meta2[n] = dict(set=r["set"], scene=r["scene"], photo_id=r["photo_id"], w=r["w"], h=r["h"], source=r["source"], boxes=bxs)
    for sc, ims in scenes.items():
        for k, n in enumerate(sorted(ims, key=lambda x: meta2[x]["photo_id"])):
            meta2[n]["order"] = k
    json.dump(meta2, open(os.path.join(V2, "meta.json"), "w", encoding="utf-8"), indent=1)
    json.dump(log, open(os.path.join(V2, "corrections.json"), "w", encoding="utf-8"), indent=1, default=float)
    summ = {sc: dict(images=len(v), foe=sum(1 for n in v for b in meta2[n]["boxes"] if b["cls"] == 0), friendly=sum(1 for n in v for b in meta2[n]["boxes"] if b["cls"] == 1),
                     empty=sum(1 for n in v if not meta2[n]["boxes"])) for sc, v in sorted(scenes.items())}
    print(json.dumps(summ, indent=1))
    print("S4 images without a detection:", miss)
    print("corrections logged:", len(log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
