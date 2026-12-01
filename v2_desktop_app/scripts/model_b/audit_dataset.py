"""Read-only quality audit of the RAVAN images + labels (never writes into the original data).

Inputs  : datasets/ravan_model_b (renamed copies of d1.zip / data.zip, canonical classes)        -> labelled images
          E:\\RAVAN\\Model\\Yolo\\Imag   (234 photos: d1 + 75 UNLABELLED ones)                       -> extra, unlabelled
          E:\\RAVAN\\yolo\\reference_images (17 photos)                                              -> extra, unlabelled
Outputs : docs/model_b/data/dataset_audit.json   and contact sheets in docs/model_b/img/audit_*.jpg

Checks: exact + near duplicates (within a set, across the train/test protocol splits, and the leakage a RANDOM split would create),
label sanity (range, size, overlap, duplicates), class-vs-colour consistency (Foe = red/pink rocket, Friendly = green rocket in this data),
box tightness against a colour-segmented extent, blur, illumination, target size/aspect/orientation, photo-id sequences and their motion.
Heuristics here only FLAG candidates for a human look; none of them edits a label.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WS = os.path.abspath(os.path.join(ROOT, ".."))
DS = os.path.join(ROOT, "datasets", "ravan_model_b")
IMG_OUT = os.path.join(ROOT, "docs", "model_b", "img")
DATA_OUT = os.path.join(ROOT, "docs", "model_b", "data")
NAMES = {0: "Foe", 1: "Friendly"}


# ------------------------------------------------------------------ hashing / similarity
def dhash(gray: np.ndarray) -> int:
    s = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def portrait(gray: np.ndarray) -> bool:
    return gray.shape[0] > gray.shape[1]


def ham(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def tiny(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    t = cv2.resize(gray, (32, 18) if w >= h else (18, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    t -= t.mean()
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


# ------------------------------------------------------------------ colour helpers
def colour_masks(bgr: np.ndarray) -> Dict[str, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = (((h <= 10) | (h >= 160)) & (s > 110) & (v > 70))
    green = ((h >= 35) & (h <= 90) & (s > 70) & (v > 50))
    return {"red": red, "green": green}


def largest_extent(mask: np.ndarray) -> Tuple[int, int, int, int] | None:
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.05 * stats[1:, cv2.CC_STAT_AREA].max()]
    xs = [stats[i, cv2.CC_STAT_LEFT] for i in keep]; ys = [stats[i, cv2.CC_STAT_TOP] for i in keep]
    xe = [stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep]; ye = [stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep]
    return min(xs), min(ys), max(xe), max(ye)


def box_iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def contact_sheet(tiles: List[np.ndarray], path: str, cols: int = 6, cell: Tuple[int, int] = (320, 240)) -> None:
    if not tiles:
        return
    rows = []
    for i in range(0, len(tiles), cols):
        row = [cv2.resize(t, cell) for t in tiles[i:i + cols]]
        row += [np.zeros((cell[1], cell[0], 3), np.uint8)] * (cols - len(row))
        rows.append(np.hstack(row))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def draw(im: np.ndarray, boxes, labels, note: str = "") -> np.ndarray:
    out = im.copy()
    th = max(3, out.shape[1] // 250)
    for (x1, y1, x2, y2), lab in zip(boxes, labels):
        col = (0, 0, 255) if lab == 0 else (0, 200, 0)
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, th)
    if note:
        cv2.putText(out, note, (10, 40 + 10), 0, max(1.0, out.shape[1] / 900), (255, 255, 255), max(2, th), cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ main audit
def main() -> int:
    meta = json.load(open(os.path.join(DS, "meta.json"), encoding="utf-8"))
    protocols = json.load(open(os.path.join(DS, "protocols.json"), encoding="utf-8"))
    names = sorted(meta, key=lambda n: (meta[n]["scene"], meta[n]["order"]))
    rep: Dict = {"n_images": len(names), "scenes": {}, "classes": {}, "dups": {}, "labels": {}, "colour": {}, "tight": {}, "blur": {}, "light": {},
                 "targets": {}, "sequences": {}, "extra_unlabelled": {}}
    feats = {}
    for n in names:
        im = cv2.imread(os.path.join(DS, "images", n))
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        feats[n] = dict(im=im, gray=g, dh=dhash(g), tn=tiny(g), shape=g.shape, sha=None)
    import hashlib
    for n in names:
        feats[n]["sha"] = hashlib.sha256(open(os.path.join(DS, "images", n), "rb").read()).hexdigest()

    # ---- classes / scenes ------------------------------------------------------------------------------------
    for sc in sorted({m["scene"] for m in meta.values()}):
        ims = [n for n in names if meta[n]["scene"] == sc]
        cnt = collections.Counter(b["cls"] for n in ims for b in meta[n]["boxes"])
        res = collections.Counter((meta[n]["w"], meta[n]["h"]) for n in ims)
        rep["scenes"][sc] = dict(images=len(ims), foe=cnt[0], friendly=cnt[1], resolutions={f"{w}x{h}": c for (w, h), c in res.most_common()},
                                 portrait=sum(1 for n in ims if meta[n]["h"] > meta[n]["w"]))
    rep["classes"] = {"Foe": sum(1 for m in meta.values() for b in m["boxes"] if b["cls"] == 0), "Friendly": sum(1 for m in meta.values() for b in m["boxes"] if b["cls"] == 1),
                      "images_with_both": sum(1 for m in meta.values() if {b["cls"] for b in m["boxes"]} == {0, 1}),
                      "empty_images": sum(1 for m in meta.values() if not m["boxes"])}

    # ---- duplicates -------------------------------------------------------------------------------------------
    by_sha = collections.defaultdict(list)
    for n in names:
        by_sha[feats[n]["sha"]].append(n)
    exact = [v for v in by_sha.values() if len(v) > 1]
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if portrait(feats[a]["gray"]) != portrait(feats[b]["gray"]):
                continue
            d = ham(feats[a]["dh"], feats[b]["dh"])
            if d <= 10 and feats[a]["tn"].shape == feats[b]["tn"].shape:
                pairs.append((a, b, d, float(feats[a]["tn"] @ feats[b]["tn"])))
    near = [p for p in pairs if p[2] <= 6 or p[3] >= 0.97]
    adj_ids = sum(1 for p in near if meta[p[0]]["scene"] == meta[p[1]]["scene"] and abs(meta[p[0]]["order"] - meta[p[1]]["order"]) <= 2)
    rep["dups"] = {"exact_groups": [[n for n in g] for g in exact], "near_pairs_hamming<=6_or_corr>=0.97": len(near), "near_pairs_adjacent_in_sequence": adj_ids,
                   "near_pairs_across_scenes": sum(1 for p in near if meta[p[0]]["scene"] != meta[p[1]]["scene"]),
                   "images_with_a_near_duplicate": len({x for p in near for x in p[:2]})}
    # leakage: for each protocol test/val image, distance to nearest TRAIN image
    leak = {}
    for pn, sp in protocols["protocols"].items():
        lines = {k: [os.path.basename(l.strip()) for l in open(os.path.join(DS, "splits", pn, f"{k}.txt"), encoding="utf-8") if l.strip()] for k in ("train", "val", "test")}
        out = {}
        for part in ("val", "test"):
            if not lines[part]:
                continue
            dmin = []
            for t in lines[part]:
                c = [ham(feats[t]["dh"], feats[s_]["dh"]) for s_ in lines["train"] if portrait(feats[s_]["gray"]) == portrait(feats[t]["gray"])]
                dmin.append(min(c) if c else 64)
            out[part] = dict(n=len(dmin), median_nearest_train_hamming=float(np.median(dmin)), frac_hamming_le_10=float(np.mean(np.array(dmin) <= 10)))
        leak[pn] = out
    # what Model A's own validation did: a RANDOM ~10 % slice of d1 against the rest
    rng = np.random.default_rng(0)
    d1 = [n for n in names if meta[n]["set"] == "d1"]
    fr = []
    for rep_i in range(200):
        val = set(rng.choice(len(d1), size=max(16, round(0.10 * len(d1))), replace=False))
        trn = [d1[i] for i in range(len(d1)) if i not in val]
        for i in val:
            t = d1[i]
            fr.append(min(ham(feats[t]["dh"], feats[s_]["dh"]) for s_ in trn if portrait(feats[s_]["gray"]) == portrait(feats[t]["gray"])) <= 10)
    rep["dups"]["leakage_by_protocol"] = leak
    rep["dups"]["random_10pct_split_of_d1__val_images_with_a_near_duplicate_in_train"] = float(np.mean(fr))

    # ---- label sanity ---------------------------------------------------------------------------------------------
    issues = collections.defaultdict(list)
    sizes = []
    for n in names:
        m = meta[n]
        W, H = m["w"], m["h"]
        bxs = []
        for k, b in enumerate(m["boxes"]):
            x1, y1, x2, y2 = (b["xc"] - b["w"] / 2) * W, (b["yc"] - b["h"] / 2) * H, (b["xc"] + b["w"] / 2) * W, (b["yc"] + b["h"] / 2) * H
            bxs.append((x1, y1, x2, y2))
            if b["w"] <= 0 or b["h"] <= 0:
                issues["zero_or_negative_size"].append(n)
            if x1 < -0.01 * W or y1 < -0.01 * H or x2 > 1.01 * W or y2 > 1.01 * H:
                issues["extends_beyond_image"].append(n)
            if b["w"] * b["h"] > 0.7:
                issues["covers_>70%_of_image"].append(n)
            r = 640 / max(W, H)
            side = math.sqrt((x2 - x1) * (y2 - y1)) * r
            sizes.append(dict(name=n, scene=m["scene"], cls=b["cls"], w=(x2 - x1), h=(y2 - y1), W=W, H=H, side640=side, area_frac=b["w"] * b["h"], aspect=(x2 - x1) / max(y2 - y1, 1e-6),
                              touches_border=bool(x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1)))
            if side < 16:
                issues["tiny_<16px_at_640"].append(n)
        for i in range(len(bxs)):
            for j in range(i + 1, len(bxs)):
                v = box_iou(bxs[i], bxs[j])
                if v > 0.3:
                    issues["overlapping_boxes_iou>0.3"].append(n)
    rep["labels"] = {k: sorted(set(v)) for k, v in issues.items()}
    S = np.array([[s["side640"], s["area_frac"], s["aspect"]] for s in sizes])
    rep["targets"] = {
        "boxes": len(sizes),
        "side_at_640_px": {q: float(np.percentile(S[:, 0], p)) for q, p in (("min", 0), ("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("max", 100))},
        "area_fraction_of_image_%": {q: float(np.percentile(S[:, 1], p) * 100) for q, p in (("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100))},
        "aspect_w_over_h": {q: float(np.percentile(S[:, 2], p)) for q, p in (("p10", 10), ("median", 50), ("p90", 90))},
        "orientation": {"vertical(w/h<0.8)": int((S[:, 2] < 0.8).sum()), "square-ish(0.8-1.25)": int(((S[:, 2] >= 0.8) & (S[:, 2] <= 1.25)).sum()), "horizontal(>1.25)": int((S[:, 2] > 1.25).sum())},
        "size_classes_at_640": {"<16px": int((S[:, 0] < 16).sum()), "16-32px": int(((S[:, 0] >= 16) & (S[:, 0] < 32)).sum()), "32-96px": int(((S[:, 0] >= 32) & (S[:, 0] < 96)).sum()),
                                ">=96px": int((S[:, 0] >= 96).sum())},
        "touching_image_border": int(sum(s["touches_border"] for s in sizes)),
        "per_scene_median_side640": {sc: float(np.median([s["side640"] for s in sizes if s["scene"] == sc])) for sc in sorted({s["scene"] for s in sizes})},
        "boxes_per_image": dict(collections.Counter(len(m["boxes"]) for m in meta.values())),
    }

    # ---- colour consistency, tightness, blur, illumination (per box) ----------------------------------------------
    col_bad, tight_rows, blur_rows, light_rows = [], [], [], []
    for n in names:
        im, m = feats[n]["im"], meta[n]
        H, W = im.shape[:2]
        masks = colour_masks(im)
        v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2]
        for b in m["boxes"]:
            x1, y1, x2, y2 = (int(max(0, (b["xc"] - b["w"] / 2) * W)), int(max(0, (b["yc"] - b["h"] / 2) * H)),
                              int(min(W, (b["xc"] + b["w"] / 2) * W)), int(min(H, (b["yc"] + b["h"] / 2) * H)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            area = (x2 - x1) * (y2 - y1)
            rf = float(masks["red"][y1:y2, x1:x2].sum() / area); gf = float(masks["green"][y1:y2, x1:x2].sum() / area)
            expected = "red" if b["cls"] == 0 else "green"
            ok = (rf >= gf) if expected == "red" else (gf > rf)
            if not ok and max(rf, gf) > 0.03:
                col_bad.append(dict(name=n, cls=NAMES[b["cls"]], red=round(rf, 3), green=round(gf, 3), box=[x1, y1, x2, y2]))
            # tightness: colour-segmented extent inside a 1.4x expanded window vs the label
            ex = int(0.2 * (x2 - x1)); ey = int(0.2 * (y2 - y1))
            wx1, wy1, wx2, wy2 = max(0, x1 - ex), max(0, y1 - ey), min(W, x2 + ex), min(H, y2 + ey)
            ext = largest_extent(masks[expected][wy1:wy2, wx1:wx2])
            if ext is not None and (masks[expected][wy1:wy2, wx1:wx2].sum() > 0.04 * area):
                e = (ext[0] + wx1, ext[1] + wy1, ext[2] + wx1, ext[3] + wy1)
                iou = box_iou((x1, y1, x2, y2), e)
                ea, la = (e[2] - e[0]) * (e[3] - e[1]), area
                tight_rows.append(dict(name=n, cls=NAMES[b["cls"]], iou=round(iou, 3), label_over_colour_area=round(la / max(ea, 1), 2), box=[x1, y1, x2, y2], ext=list(map(int, e))))
            # blur: variance of Laplacian on the box resized to 160 px long side (scale-normalised)
            crop = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            sc = 160 / max(crop.shape)
            crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            blur_rows.append(dict(name=n, scene=m["scene"], lapvar=float(cv2.Laplacian(crop, cv2.CV_64F).var())))
            light_rows.append(dict(name=n, scene=m["scene"], box_v=float(v[y1:y2, x1:x2].mean()), img_v=float(v.mean())))
    lv = np.array([r["lapvar"] for r in blur_rows])
    rep["colour"] = {"class_vs_colour_mismatches": col_bad, "n_mismatch": len(col_bad), "rule": "Foe = red/pink dominant, Friendly = green dominant (holds for every rocket in this data)"}
    ti = np.array([r["iou"] for r in tight_rows])
    rep["tight"] = {"n_assessed": len(tight_rows), "iou_vs_colour_extent": {q: float(np.percentile(ti, p)) for q, p in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75))},
                    "below_0.5": sum(1 for r in tight_rows if r["iou"] < 0.5), "label_much_larger_than_colour_(>2.2x)": sum(1 for r in tight_rows if r["label_over_colour_area"] > 2.2),
                    "note": "colour extent ignores black bands/white nose cones, so a label is expected to be somewhat larger; only extremes are flagged"}
    rep["blur"] = {"lapvar_per_box": {q: float(np.percentile(lv, p)) for q, p in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90))},
                   "lowest_10_percent_threshold": float(np.percentile(lv, 10)), "per_scene_median": {sc: float(np.median([r["lapvar"] for r in blur_rows if r["scene"] == sc])) for sc in sorted({r["scene"] for r in blur_rows})}}
    bv = np.array([r["img_v"] for r in light_rows]); bx = np.array([r["box_v"] for r in light_rows])
    rep["light"] = {"image_brightness_V": {q: float(np.percentile(bv, p)) for q, p in (("p10", 10), ("median", 50), ("p90", 90))},
                    "box_brightness_V": {q: float(np.percentile(bx, p)) for q, p in (("p10", 10), ("median", 50), ("p90", 90))}, "dark_images_V<70": int((bv < 70).sum()),
                    "per_scene_median_V": {sc: float(np.median([r["img_v"] for r in light_rows if r["scene"] == sc])) for sc in sorted({r["scene"] for r in light_rows})}}

    # ---- sequences / pseudo-motion ---------------------------------------------------------------------------------
    seqs, motion = [], []
    for sc in sorted({m["scene"] for m in meta.values()}):
        ims = [n for n in names if meta[n]["scene"] == sc]
        cur = [ims[0]]
        for a, b in zip(ims, ims[1:]):
            if meta[b]["photo_id"] - meta[a]["photo_id"] <= 3:
                cur.append(b)
            else:
                seqs.append((sc, len(cur))); cur = [b]
            if len(meta[a]["boxes"]) == 1 and len(meta[b]["boxes"]) == 1 and meta[b]["photo_id"] - meta[a]["photo_id"] <= 3:
                ba, bb = meta[a]["boxes"][0], meta[b]["boxes"][0]
                motion.append(math.hypot(ba["xc"] - bb["xc"], ba["yc"] - bb["yc"]))
        seqs.append((sc, len(cur)))
    mo = np.array(motion)
    rep["sequences"] = {"sequences_(photo-id gap<=3)": len(seqs), "lengths": sorted([l for _, l in seqs], reverse=True)[:15],
                        "videos_in_project": 0, "adjacent_pair_box_centre_shift_(fraction_of_image)": {q: float(np.percentile(mo, p)) for q, p in (("p10", 10), ("median", 50), ("p90", 90))} if len(mo) else {},
                        "adjacent_pairs_with_shift<1%": float(np.mean(mo < 0.01)) if len(mo) else None}

    # ---- unlabelled extras --------------------------------------------------------------------------------------------
    extra = {"Imag_unlabelled": [], "reference_images": []}
    lab_ids = {meta[n]["photo_id"] for n in names}
    imag_dir = os.path.join(WS, "Model", "Yolo", "Imag")
    for f in sorted(os.listdir(imag_dir)):
        m = re.search(r"photo_(\d+)_y", f)
        if m and int(m.group(1)) not in lab_ids:
            extra["Imag_unlabelled"].append(os.path.join(imag_dir, f))
    ref_dir = os.path.join(WS, "yolo", "reference_images")
    extra["reference_images"] = [os.path.join(ref_dir, f) for f in sorted(os.listdir(ref_dir)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    for k, paths in extra.items():
        tiles, shapes, dd = [], collections.Counter(), []
        hs = []
        for p in paths:
            im = cv2.imread(p)
            shapes[(im.shape[1], im.shape[0])] += 1
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            hs.append((dhash(g), os.path.basename(p)))
            tiles.append(im)
        nearest = [min(ham(h, feats[n]["dh"]) for n in names) for h, _ in hs]
        rep["extra_unlabelled"][k] = {"n": len(paths), "resolutions": {f"{w}x{h}": c for (w, h), c in shapes.most_common()}, "near_duplicate_of_a_labelled_image_(hamming<=6)": int(sum(1 for d in nearest if d <= 6)),
                                      "photo_id_prefixes": dict(collections.Counter(re.search(r"photo_(\d{10})", os.path.basename(p)).group(1) if re.search(r"photo_(\d{10})", os.path.basename(p)) else "n/a" for p in paths))}
        contact_sheet(tiles, os.path.join(IMG_OUT, f"audit_extra_{k}.jpg"), cols=10 if len(tiles) > 40 else 6, cell=(240, 180) if len(tiles) > 40 else (320, 240))

    # ---- contact sheets of what was flagged ----------------------------------------------------------------------------
    def tile(n, boxes, note):
        return draw(feats[n]["im"], [b for b in boxes], [meta[n]["boxes"][i]["cls"] for i in range(len(boxes))], note)
    flagged = sorted(tight_rows, key=lambda r: r["iou"])[:24]
    contact_sheet([draw(feats[r["name"]]["im"], [r["box"]], [0 if r["cls"] == "Foe" else 1], f"{r['cls']} IoU {r['iou']}") for r in flagged], os.path.join(IMG_OUT, "audit_loosest_or_tightest_boxes.jpg"))
    contact_sheet([draw(feats[r["name"]]["im"], [r["box"]], [0 if r["cls"] == "Foe" else 1], f"{r['cls']} red{r['red']} grn{r['green']}") for r in col_bad[:24]], os.path.join(IMG_OUT, "audit_class_colour_mismatch.jpg"))
    worst_blur = sorted(blur_rows, key=lambda r: r["lapvar"])[:18]
    tb = []
    for r in worst_blur:
        m = meta[r["name"]]
        bxs = [((b["xc"] - b["w"] / 2) * m["w"], (b["yc"] - b["h"] / 2) * m["h"], (b["xc"] + b["w"] / 2) * m["w"], (b["yc"] + b["h"] / 2) * m["h"]) for b in m["boxes"]]
        tb.append(draw(feats[r["name"]]["im"], bxs, [b["cls"] for b in m["boxes"]], f"lapvar {r['lapvar']:.0f}"))
    contact_sheet(tb, os.path.join(IMG_OUT, "audit_blurriest.jpg"))
    smallest = sorted(sizes, key=lambda s: s["side640"])[:18]
    tl = []
    for s in smallest:
        m = meta[s["name"]]
        bxs = [((b["xc"] - b["w"] / 2) * m["w"], (b["yc"] - b["h"] / 2) * m["h"], (b["xc"] + b["w"] / 2) * m["w"], (b["yc"] + b["h"] / 2) * m["h"]) for b in m["boxes"]]
        tl.append(draw(feats[s["name"]]["im"], bxs, [b["cls"] for b in m["boxes"]], f"smallest {s['side640']:.0f}px@640"))
    contact_sheet(tl, os.path.join(IMG_OUT, "audit_smallest_targets.jpg"))
    # one representative sheet per scene
    for sc in sorted({m["scene"] for m in meta.values()}):
        ims = [n for n in names if meta[n]["scene"] == sc]
        pick = ims[:: max(1, len(ims) // 12)][:12]
        t = []
        for n in pick:
            m = meta[n]
            bxs = [((b["xc"] - b["w"] / 2) * m["w"], (b["yc"] - b["h"] / 2) * m["h"], (b["xc"] + b["w"] / 2) * m["w"], (b["yc"] + b["h"] / 2) * m["h"]) for b in m["boxes"]]
            t.append(draw(feats[n]["im"], bxs, [b["cls"] for b in m["boxes"]]))
        contact_sheet(t, os.path.join(IMG_OUT, f"audit_scene_{sc}.jpg"), cols=6)
    rep["flagged_examples"] = {"class_colour_mismatch": col_bad[:12], "loosest_tightest": flagged[:12], "blurriest": worst_blur[:8]}
    os.makedirs(DATA_OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(DATA_OUT, "dataset_audit.json"), "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ("n_images", "classes", "scenes", "dups", "labels", "targets", "colour", "tight", "blur", "light", "sequences", "extra_unlabelled")},
                     indent=1, default=float)[:9000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
