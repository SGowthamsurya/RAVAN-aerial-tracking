"""Materialise a protocol of datasets/ravan_model_b_v2 as training data for several frameworks, with optional TRAIN-ONLY augmentation twins.

    python scripts/model_b/export_variants.py --protocol few_foam --variants plain,blur,blur_small

Output (all under datasets/ravan_model_b_v2/export/<protocol>__<variant>/):
    coco/{train,valid,test}/ + _annotations.coco.json      RF-DETR / D-FINE (categories: 0 Foe, 1 Friendly; no synthetic root category)
    yolo.yaml + lists                                      Ultralytics (original images by path, twins as files)
Twins are generated ONLY from train-split images (targets AND backgrounds), so nothing from validation/test can leak in:
    blur        one motion-blurred copy per train image: directional line kernel (6-40 px at 1280-px width, random direction), mild noise; boxes are widened
                by half the blur length along its direction ("label the smear", Sayed & Brostow CVPR 2021)
    small       a target patch cut from a train image and pasted SMALL (45-220 px wide on a 1280 canvas) onto the natural background of a train image of a
                DIFFERENT scene (rockets inpainted away); count = 0.5 x train images; slight blur/noise matched to the paste
    blur_small  both
Plain = original images only.  Validation and test parts are never augmented.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ravan_bench as RB                                         # noqa: E402  letterbox / natural_frame / _remove_boxes / _line_kernel

V2 = os.path.join(ROOT, "datasets", "ravan_model_b_v2")
CATS = [{"id": 0, "name": "Foe", "supercategory": "none"}, {"id": 1, "name": "Friendly", "supercategory": "none"}]


def read_split(protocol: str, part: str) -> List[str]:
    p = os.path.join(V2, "splits", protocol, f"{part}.txt")
    return [os.path.basename(l.strip()) for l in open(p, encoding="utf-8") if l.strip()] if os.path.isfile(p) else []


def xyxy_boxes(m: dict) -> Tuple[np.ndarray, np.ndarray]:
    W, H = m["w"], m["h"]
    b = np.array([[(x["xc"] - x["w"] / 2) * W, (x["yc"] - x["h"] / 2) * H, (x["xc"] + x["w"] / 2) * W, (x["yc"] + x["h"] / 2) * H] for x in m["boxes"]], np.float32).reshape(-1, 4)
    return b, np.array([x["cls"] for x in m["boxes"]], int)


def blur_twin(im: np.ndarray, boxes: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    H, W = im.shape[:2]
    length = rng.uniform(6, 40) * max(W, H) / 1280.0
    ang = rng.uniform(0, math.pi)
    k = RB._line_kernel(length, ang)
    out = cv2.filter2D(im, -1, k, borderType=cv2.BORDER_REPLICATE) if k is not None else im.copy()
    out = np.clip(out.astype(np.float32) + rng.normal(0, 2.0, out.shape), 0, 255).astype(np.uint8)
    dx, dy = 0.5 * length * abs(math.cos(ang)), 0.5 * length * abs(math.sin(ang))
    nb = boxes.copy()
    nb[:, 0] -= dx; nb[:, 2] += dx; nb[:, 1] -= dy; nb[:, 3] += dy
    nb[:, [0, 2]] = np.clip(nb[:, [0, 2]], 0, W); nb[:, [1, 3]] = np.clip(nb[:, [1, 3]], 0, H)
    return out, nb


def small_twin(src: Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]], bg_src: Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]],
               rng: np.random.Generator):
    """src/bg_src = (frame 1280x720, boxes in frame px, classes, native_wh)."""
    frame, boxes, cls, _ = src
    bgf, bgb, _, bg_wh = bg_src
    bg, _ = RB.natural_frame(RB._remove_boxes(bgf, bgb), bg_wh)
    j = int(rng.integers(0, len(boxes)))
    x1, y1, x2, y2 = boxes[j]
    bw, bh = x2 - x1, y2 - y1
    pad = 0.12
    px1, py1, px2, py2 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh)), int(min(RB.FRAME_W, x2 + pad * bw)), int(min(RB.FRAME_H, y2 + pad * bh))
    # keep only patches that contain no OTHER labelled box (otherwise an unlabelled rocket would be pasted)
    for i, o in enumerate(boxes):
        if i != j and RB.iou_matrix(np.array([[px1, py1, px2, py2]], np.float32), o[None])[0, 0] > 0:
            return None
    target_w = rng.uniform(45, 220)
    s = target_w / max(bw, 1.0)
    patch = frame[py1:py2, px1:px2]
    patch = cv2.resize(patch, (max(2, int(patch.shape[1] * s)), max(2, int(patch.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    ph, pw = patch.shape[:2]
    if pw >= RB.FRAME_W - 10 or ph >= RB.FRAME_H - 10:
        return None
    m = np.zeros(patch.shape[:2], np.float32)
    f = max(1, int(0.06 * min(m.shape)))
    m[f:-f, f:-f] = 1.0 if min(m.shape) > 2 * f else 0.0
    if m.max() == 0:
        m[:] = 1.0
    alpha = cv2.GaussianBlur(m, (0, 0), max(f / 2.0, 0.5))[..., None]
    x0 = int(rng.integers(0, RB.FRAME_W - pw)); y0 = int(rng.integers(0, RB.FRAME_H - ph))
    out = bg.copy()
    out[y0:y0 + ph, x0:x0 + pw] = (alpha * patch.astype(np.float32) + (1 - alpha) * out[y0:y0 + ph, x0:x0 + pw].astype(np.float32)).astype(np.uint8)
    if rng.random() < 0.5:                                          # a little optics/motion softness on the whole frame, as the real camera has
        k = RB._line_kernel(rng.uniform(2, 8), rng.uniform(0, math.pi))
        if k is not None:
            out = cv2.filter2D(out, -1, k, borderType=cv2.BORDER_REPLICATE)
    out = np.clip(out.astype(np.float32) + rng.normal(0, 2.5, out.shape), 0, 255).astype(np.uint8)
    nb = np.array([[x0 + (x1 - px1) * s, y0 + (y1 - py1) * s, x0 + (x1 - px1) * s + bw * s, y0 + (y1 - py1) * s + bh * s]], np.float32)
    return out, nb, np.array([cls[j]], int)


def load_frame(name: str, meta: dict):
    im = cv2.imread(os.path.join(V2, "images", name))
    frame, r, left, top = RB.letterbox(im)
    b, c = xyxy_boxes(meta[name])
    b = b * r + np.array([left, top, left, top], np.float32)
    return frame, b, c, (meta[name]["w"], meta[name]["h"])


def build(protocol: str, variant: str, seed: int = 0) -> str:
    meta = json.load(open(os.path.join(V2, "meta.json"), encoding="utf-8"))
    parts = {p: read_split(protocol, p) for p in ("train", "val", "test")}
    out = os.path.join(V2, "export", f"{protocol}__{variant}")
    if os.path.isdir(out):
        shutil.rmtree(out)                                          # derived data only; never the originals
    rng = np.random.default_rng(seed)
    twins: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []       # (name, image bgr, boxes xyxy px, classes)
    train = parts["train"]
    if "blur" in variant:
        for n in train:
            im = cv2.imread(os.path.join(V2, "images", n))
            b, c = xyxy_boxes(meta[n])
            ib, nb = blur_twin(im, b, rng)
            twins.append((f"blur_{os.path.splitext(n)[0]}.jpg", ib, nb, c))
    if "overF" in variant:                                          # class imbalance (Foe 209 : Friendly 23 in some protocols): repeat every train photo that has a Friendly box 4x
        for n in train:
            if any(bx["cls"] == 1 for bx in meta[n]["boxes"]):
                im = cv2.imread(os.path.join(V2, "images", n))
                b, c = xyxy_boxes(meta[n])
                for k in range(3):
                    twins.append((f"dup{k}_{os.path.splitext(n)[0]}.jpg", im, b, c))
    if "small" in variant:
        want, tries = max(8, len(train) // 2), 0
        scenes = {n: meta[n]["scene"] for n in train}
        while sum(1 for t in twins if t[0].startswith("small_")) < want and tries < want * 6:
            tries += 1
            sn = train[int(rng.integers(0, len(train)))]
            others = [n for n in train if scenes[n] != scenes[sn]]
            if not others or not meta[sn]["boxes"]:
                continue
            bn = others[int(rng.integers(0, len(others)))]
            r = small_twin(load_frame(sn, meta), load_frame(bn, meta), rng)
            if r is None:
                continue
            im, b, c = r
            twins.append((f"small_{tries:04d}_{os.path.splitext(sn)[0]}.jpg", im, b, c))
    # ---- COCO (RF-DETR / D-FINE) --------------------------------------------------------------------------------------------------
    for part, names in (("train", train), ("valid", parts["val"]), ("test", parts["test"])):
        if not names:
            continue
        d = os.path.join(out, "coco", part)
        os.makedirs(d, exist_ok=True)
        images, anns = [], []
        def add(fn: str, W: int, H: int, boxes: np.ndarray, cls: np.ndarray):
            iid = len(images) + 1
            images.append(dict(id=iid, file_name=fn, width=int(W), height=int(H)))
            for b, c in zip(boxes, cls):
                x1, y1, x2, y2 = [float(v) for v in b]
                anns.append(dict(id=len(anns) + 1, image_id=iid, category_id=int(c), bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
        for n in names:
            shutil.copyfile(os.path.join(V2, "images", n), os.path.join(d, n))
            b, c = xyxy_boxes(meta[n])
            add(n, meta[n]["w"], meta[n]["h"], b, c)
        if part == "train":
            for fn, im, b, c in twins:
                cv2.imwrite(os.path.join(d, fn), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                add(fn, im.shape[1], im.shape[0], b, c)
        json.dump(dict(images=images, annotations=anns, categories=CATS), open(os.path.join(d, "_annotations.coco.json"), "w"), indent=0)
    # ---- YOLO (Ultralytics): originals referenced in place, twins as image + label files -------------------------------------------------
    ydir = os.path.join(out, "yolo")
    os.makedirs(os.path.join(ydir, "twins", "images"), exist_ok=True)
    os.makedirs(os.path.join(ydir, "twins", "labels"), exist_ok=True)
    tl = []
    for fn, im, b, c in twins:
        cv2.imwrite(os.path.join(ydir, "twins", "images", fn), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        H, W = im.shape[:2]
        with open(os.path.join(ydir, "twins", "labels", os.path.splitext(fn)[0] + ".txt"), "w") as fh:
            for bb, cc in zip(b, c):
                fh.write(f"{int(cc)} {(bb[0] + bb[2]) / 2 / W:.6f} {(bb[1] + bb[3]) / 2 / H:.6f} {(bb[2] - bb[0]) / W:.6f} {(bb[3] - bb[1]) / H:.6f}\n")
        tl.append(os.path.join(ydir, "twins", "images", fn).replace("\\", "/"))
    for part, names in (("train", train), ("val", parts["val"]), ("test", parts["test"])):
        with open(os.path.join(ydir, f"{part}.txt"), "w") as fh:
            for n in names:
                fh.write(os.path.join(V2, "images", n).replace("\\", "/") + "\n")
            if part == "train":
                for t in tl:
                    fh.write(t + "\n")
    with open(os.path.join(ydir, "yolo.yaml"), "w") as fh:
        fh.write(f"path: {ydir.replace(chr(92), '/')}\ntrain: train.txt\nval: val.txt\n")
        if parts["test"]:
            fh.write("test: test.txt\n")
        fh.write("names:\n  0: Foe\n  1: Friendly\n")
    print(f"{protocol}__{variant}: train {len(train)} + {len(twins)} twins | val {len(parts['val'])} | test {len(parts['test'])} -> {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--variants", default="plain")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for v in a.variants.split(","):
        build(a.protocol, v.strip(), a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
