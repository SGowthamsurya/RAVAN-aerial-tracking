"""Choose the inference resolution with data: detection quality AND speed for several network input sizes.

    python scripts/eval_resolution.py                  # default size list, writes docs/data/resolution_eval.json

Data: the labelled images of the project (Model/Yolo/d1.zip and data.zip, YOLO txt labels). Each image is letterboxed into a
1280x720 "camera frame" (what the real pipeline sees) and run through the REAL GPUInference at each network size.
Caveats printed with the results: d1.zip is probably the TRAINING set of this model (optimistic numbers); data.zip is newer
(April) and its photos are not in the Feb training set, but it only contains Foe boxes.

Metrics per size
    AP50(Foe)        average precision at IoU 0.5 (all-point interpolation)
    recall/prec@0.5  at the operating confidence threshold (CONFIDENCE_THRESHOLD = 0.5)
    centre err px    mean distance between detected and labelled box centre (this is what drives the servos)
    FP / image       false Foe detections >= 0.5
    latency          infer() wall time (mean, p95, p99) and FPS capacity
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2

import config as C
from camera import letterbox_to
from inference import GPUInference

WS = os.path.dirname(ROOT)
SIZES = [(320, 192), (384, 224), (448, 256), (512, 288), (576, 320), (640, 384), (640, 640), (768, 448), (896, 512), (1024, 576), (1280, 736)]


def load_dataset(zip_path: str, landscape_only: bool = True) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """[(frame_1280x720, gt_xyxy (n,4) in frame px, gt_cls (n,))]"""
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        labels = {os.path.splitext(os.path.basename(n))[0].split("-", 1)[-1]: n for n in names if n.startswith("labels/") and n.endswith(".txt")}
        for n in names:
            if not (n.startswith("images/") and n.lower().endswith((".jpg", ".jpeg", ".png"))):
                continue
            img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            if landscape_only and w < h:
                continue
            key = os.path.splitext(os.path.basename(n))[0].split("-", 1)[-1]
            boxes, cls = [], []
            if key in labels:
                for line in zf.read(labels[key]).decode().splitlines():
                    p = line.split()
                    if len(p) >= 5:
                        c, cx, cy, bw, bh = int(p[0]), *(float(v) for v in p[1:5])
                        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                        cls.append(c)
            # letterbox image AND boxes into the 1280x720 camera frame
            r = min(1280 / w, 720 / h)
            nw, nh = round(w * r), round(h * r)
            left, top = (1280 - nw) // 2, (720 - nh) // 2
            frame = letterbox_to(img, 1280, 720)
            gt = np.array(boxes, np.float32).reshape(-1, 4) * r + np.array([left, top, left, top], np.float32)
            out.append((frame, gt, np.array(cls, np.int32)))
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def evaluate(engine: Any, data, cls_id: int, op_conf: float = 0.5) -> Dict[str, float]:      # engine: anything with .infer(frame) -> (Detections, _)
    recs = []                     # (conf, tp)
    n_gt = tp_op = fp_op = 0
    errs: List[float] = []
    for frame, gt, gcls in data:
        dets, _ = engine.infer(frame)
        gm = gcls == cls_id
        g = gt[gm]
        n_gt += len(g)
        m = dets.cls == cls_id
        db, dc = dets.xyxy[m], dets.conf[m]
        order = np.argsort(-dc)
        db, dc = db[order], dc[order]
        used = np.zeros(len(g), bool)
        ious = iou_matrix(db, g)
        for i in range(len(db)):
            best, bj = 0.0, -1
            for j in range(len(g)):
                if not used[j] and ious[i, j] > best:
                    best, bj = ious[i, j], j
            hit = best >= 0.5
            if hit:
                used[bj] = True
            recs.append((float(dc[i]), hit))
            if dc[i] >= op_conf:
                if hit:
                    tp_op += 1
                    cd = ((db[i, 0] + db[i, 2]) / 2 - (g[bj, 0] + g[bj, 2]) / 2, (db[i, 1] + db[i, 3]) / 2 - (g[bj, 1] + g[bj, 3]) / 2)
                    errs.append(math.hypot(*cd))
                else:
                    fp_op += 1
    recs.sort(key=lambda r: -r[0])
    tp_c = np.cumsum([r[1] for r in recs]) if recs else np.array([])
    prec = tp_c / (np.arange(len(recs)) + 1) if recs else np.array([])
    rec = tp_c / max(n_gt, 1) if recs else np.array([])
    ap = 0.0
    if len(recs):
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"AP50": ap, "recall@op": tp_op / max(n_gt, 1), "precision@op": tp_op / max(tp_op + fp_op, 1),
            "centre_err_px": float(np.mean(errs)) if errs else float("nan"), "FP_per_image": fp_op / max(len(data), 1), "n_gt": n_gt}


def speed(engine: GPUInference, frame: np.ndarray, n: int = 300) -> Dict[str, float]:
    for _ in range(30):
        engine.infer(frame)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        engine.infer(frame)
        ts.append((time.perf_counter() - t) * 1000)
    a = np.array(ts)
    return {"mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "fps": float(1000 / a.mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=None, help="comma list like 640x384,512x288")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data", "resolution_eval.json"))
    args = ap.parse_args()
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")] if args.sizes else SIZES
    sets = {"d1.zip (probable TRAINING set - optimistic)": os.path.join(WS, "Model", "Yolo", "d1.zip"),
            "data.zip (newer photos, Foe only - held-out for this model)": os.path.join(WS, "Model", "Yolo", "data.zip")}
    data = {k: load_dataset(v) for k, v in sets.items() if os.path.exists(v)}
    for k, v in data.items():
        print(f"{k}: {len(v)} landscape images, {sum(int((g[2] == 0).sum()) for g in v)} Foe boxes")
    results = []
    for w, h in sizes:
        cfg = dataclasses.replace(C.Config(), inference_width=w, inference_height=h, warmup_iterations=10)
        eng = GPUInference(cfg)
        eng.warmup((720, 1280))
        row: dict = {"size": f"{w}x{h}", "graph": eng.using_graph}
        any_frame = next(iter(data.values()))[0][0]
        row["speed"] = speed(eng, any_frame)
        for k, d in data.items():
            row[k] = evaluate(eng, d, 0)
        results.append(row)
        eng.close()
        print(f"{w:4d}x{h:<4d} {row['speed']['mean_ms']:6.2f} ms ({row['speed']['fps']:6.0f} FPS, p99 {row['speed']['p99_ms']:5.2f})  "
              + "  ".join(f"[{k.split()[0]}] AP50 {row[k]['AP50']:.3f} rec {row[k]['recall@op']:.2f} prec {row[k]['precision@op']:.2f} "
                          f"err {row[k]['centre_err_px']:.1f}px FP/img {row[k]['FP_per_image']:.2f}" for k in data))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
