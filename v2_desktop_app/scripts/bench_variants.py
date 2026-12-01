"""Benchmark the inference execution variants so every optimisation is justified by a measurement.

    python scripts/bench_variants.py [--size 640x384] [--frames 400]

Variants: FP32 vs FP16, eager vs CUDA graph, NCHW vs channels_last. Each is the full GPUInference.infer() path
(upload + preprocess + forward + candidate selection + D2H + NMS) on a real 1280x720 frame, plus the GPU-only forward time.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2

import config as C
from camera import letterbox_to
from inference import GPUInference


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="640x384")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data", "variants.json"))
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.split("x"))
    imgs = sorted(glob.glob(os.path.join(os.path.dirname(ROOT), "Model", "Yolo", "Imag", "*.jp*g")))
    frame = letterbox_to(cv2.imread(imgs[0]), 1280, 720)
    variants = [
        ("FP32 eager NCHW", dict(half=False, cuda_graph=False, channels_last=False)),
        ("FP32 eager channels_last", dict(half=False, cuda_graph=False, channels_last=True)),
        ("FP16 eager NCHW", dict(half=True, cuda_graph=False, channels_last=False)),
        ("FP16 eager channels_last", dict(half=True, cuda_graph=False, channels_last=True)),
        ("FP16 CUDA-graph NCHW", dict(half=True, cuda_graph=True, channels_last=False)),
        ("FP16 CUDA-graph channels_last", dict(half=True, cuda_graph=True, channels_last=True)),
    ]
    rows = []
    print(f"input {w}x{h}, camera frame 1280x720, {args.frames} frames each\n")
    print(f"{'variant':32s} {'total ms':>9s} {'p95':>7s} {'p99':>7s} {'FPS':>7s} | {'pre':>6s} {'fwd':>6s} {'post':>6s} {'sync':>6s} {'nms':>6s}")
    for name, kw in variants:
        cfg = dataclasses.replace(C.Config(), inference_width=w, inference_height=h, warmup_iterations=20, **kw)
        eng = GPUInference(cfg)
        eng.warmup((720, 1280))
        for _ in range(30):
            eng.infer(frame)
        tot, pre, fwd, post, sync, nms = ([] for _ in range(6))
        for _ in range(args.frames):
            _, tm = eng.infer(frame)
            tot.append(tm.total_ms); pre.append(tm.preprocess_ms); fwd.append(tm.gpu_infer_ms)
            post.append(tm.gpu_post_ms); sync.append(tm.sync_ms); nms.append(tm.nms_ms)
        a = np.array(tot)
        row = {"variant": name, "graph_active": eng.using_graph, "total_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)),
               "p99_ms": float(np.percentile(a, 99)), "fps": float(1000 / a.mean()), "pre_ms": float(np.mean(pre)),
               "forward_gpu_ms": float(np.mean(fwd)), "post_gpu_ms": float(np.mean(post)), "sync_ms": float(np.mean(sync)), "nms_ms": float(np.mean(nms))}
        rows.append(row)
        print(f"{name:32s} {row['total_ms']:9.2f} {row['p95_ms']:7.2f} {row['p99_ms']:7.2f} {row['fps']:7.0f} | "
              f"{row['pre_ms']:6.2f} {row['forward_gpu_ms']:6.2f} {row['post_gpu_ms']:6.2f} {row['sync_ms']:6.2f} {row['nms_ms']:6.2f}"
              + ("" if eng.using_graph or "graph" not in name else "   (graph capture FAILED -> eager)"))
        eng.close()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
