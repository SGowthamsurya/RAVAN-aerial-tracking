"""Does spending the spare GPU capacity on test-time augmentation (TTA) improve detection quality?

The detector needs ~2 ms of a 33 ms camera frame, so there is room to run it several times per frame. This script measures, on the labelled
project images (same data and metrics as ``eval_resolution.py``), whether

    flip      : the frame + its horizontal mirror, boxes fused
    ms        : 640x384 + 896x512 (two scales), boxes fused
    flip+ms   : all four passes

actually raise AP50 / recall / centre accuracy versus the single 640x384 pass, and what they cost in latency. Fusion = weighted boxes
fusion (matching boxes are averaged by confidence; a box seen in only some views has its confidence scaled down).
A paired bootstrap over images gives a 95% interval for the AP50 difference, because the sets are small (a handful of Foe boxes).

    python scripts/eval_tta.py
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import config as C
from detections import Detections
from eval_resolution import WS, evaluate, iou_matrix, load_dataset
from inference import GPUInference


def fuse(views: Sequence[Detections], n_views: int, iou_thr: float = 0.55) -> Detections:
    """Weighted boxes fusion of the detections of ``n_views`` passes over the same frame (all in the same pixel coordinates)."""
    boxes = np.concatenate([d.xyxy for d in views]) if views else np.zeros((0, 4), np.float32)
    conf = np.concatenate([d.conf for d in views]) if views else np.zeros(0, np.float32)
    cls = np.concatenate([d.cls for d in views]) if views else np.zeros(0, np.int32)
    out_b, out_c, out_k = [], [], []
    for k in np.unique(cls):
        idx = np.where(cls == k)[0]
        idx = idx[np.argsort(-conf[idx])]
        clusters: List[List[int]] = []
        fused: List[np.ndarray] = []
        for i in idx:
            if fused:
                ious = iou_matrix(boxes[i][None], np.stack(fused))[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    clusters[j].append(i)
                    w = conf[clusters[j]]
                    fused[j] = (boxes[clusters[j]] * w[:, None]).sum(0) / w.sum()
                    continue
            clusters.append([i])
            fused.append(boxes[i].astype(np.float64))
        for members, box in zip(clusters, fused):
            out_b.append(box)
            out_c.append(min(1.0, float(conf[members].sum()) / n_views))      # unmatched in some views -> scaled down
            out_k.append(int(k))
    if not out_b:
        return Detections.empty()
    return Detections(np.array(out_b, np.float32), np.array(out_c, np.float32), np.array(out_k, np.int32))


def flipped(d: Detections, width: int) -> Detections:
    b = d.xyxy.copy()
    b[:, [0, 2]] = width - d.xyxy[:, [2, 0]]
    return Detections(b, d.conf, d.cls)


class Replay:
    """Stands in for an engine: returns pre-computed detections in call order (so bootstrap resamples do not re-run the GPU)."""

    def __init__(self, dets: List[Detections]) -> None:
        self.dets, self.i = dets, 0

    def infer(self, frame: np.ndarray) -> Tuple[Detections, None]:
        d = self.dets[self.i]
        self.i += 1
        return d, None


def run_variants(engines: Dict[str, GPUInference], frames: List[np.ndarray]) -> Dict[str, Tuple[List[Detections], float]]:
    """Per variant: fused detections for every frame, and the mean wall time per frame in ms."""
    W = frames[0].shape[1]
    out: Dict[str, Tuple[List[Detections], float]] = {}
    spec = {"base 640x384": (("s", False),), "flip": (("s", False), ("s", True)), "ms 640+896": (("s", False), ("l", False)),
            "flip+ms": (("s", False), ("s", True), ("l", False), ("l", True))}
    for name, passes in spec.items():
        res: List[Detections] = []
        ts = []
        for f in frames:
            t0 = time.perf_counter()
            views = []
            for eng_key, flip in passes:
                d, _ = engines[eng_key].infer(np.ascontiguousarray(f[:, ::-1]) if flip else f)
                views.append(flipped(d, W) if flip else d)
            res.append(views[0] if len(views) == 1 else fuse(views, len(views)))
            ts.append((time.perf_counter() - t0) * 1000)
        out[name] = (res, float(np.mean(ts[5:])))             # skip the first frames (allocator warm-up)
    return out


def bootstrap_delta(data, base: List[Detections], var: List[Detections], n: int = 300, seed: int = 1) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        ix = rng.integers(0, len(data), len(data))
        sub = [data[i] for i in ix]
        if not sum(int((g[2] == 0).sum()) for g in sub):
            continue
        a = evaluate(Replay([base[i] for i in ix]), sub, 0)["AP50"]
        b = evaluate(Replay([var[i] for i in ix]), sub, 0)["AP50"]
        deltas.append(b - a)
    d = np.array(deltas)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data", "tta_eval.json"))
    args = ap.parse_args()
    base_cfg = dataclasses.replace(C.Config(), warmup_iterations=10)
    engines = {"s": GPUInference(dataclasses.replace(base_cfg, inference_width=640, inference_height=384)),
               "l": GPUInference(dataclasses.replace(base_cfg, inference_width=896, inference_height=512))}
    for e in engines.values():
        e.warmup((720, 1280))
    sets = {"d1.zip (probable TRAINING set)": os.path.join(WS, "Model", "Yolo", "d1.zip"),
            "data.zip (held-out, Foe only)": os.path.join(WS, "Model", "Yolo", "data.zip")}
    results: Dict[str, dict] = {}
    for sname, path in sets.items():
        if not os.path.exists(path):
            continue
        data = load_dataset(path)
        n_foe = sum(int((g[2] == 0).sum()) for g in data)
        print(f"\n=== {sname}: {len(data)} images, {n_foe} Foe boxes ===")
        runs = run_variants(engines, [d[0] for d in data])
        base = runs["base 640x384"][0]
        results[sname] = {}
        print(f"{'variant':14s} {'ms/frame':>8s} {'AP50':>6s} {'recall@.5':>9s} {'prec@.5':>8s} {'err px':>7s} {'FP/img':>7s}   dAP50 vs base [95% CI over images]")
        for name, (dets, ms) in runs.items():
            m = evaluate(Replay(dets), data, 0)
            delta = bootstrap_delta(data, base, dets) if name != "base 640x384" else (0.0, 0.0, 0.0)
            results[sname][name] = {**m, "ms_per_frame": ms, "dAP50_mean_ci": delta}
            print(f"{name:14s} {ms:8.2f} {m['AP50']:6.3f} {m['recall@op']:9.2f} {m['precision@op']:8.2f} {m['centre_err_px']:7.1f} {m['FP_per_image']:7.2f}"
                  f"   {delta[0]:+.3f} [{delta[1]:+.3f}, {delta[2]:+.3f}]")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("\nsaved", args.out)
    for e in engines.values():
        e.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
