"""Run Model B over recorded run videos ONCE and cache every detection (confidence >= 0.2) with the frame's capture time.

GPU only: opens no camera and no serial port. The cache lets scripts/replay_tracker.py try tracker / threshold settings on real footage
in seconds.   Usage: .venv_train python scripts/cache_detections.py VIDEO.mp4 [VIDEO.mp4 ...]   ->  output/detcache/<video>.npz
"""
from __future__ import annotations

import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config import load_config  # noqa: E402
from detr_inference import make_detr_engine  # noqa: E402


def main() -> int:
    cfg = load_config()
    eng = make_detr_engine(cfg.resolved_model_b_path(), conf_floor=0.2, color_resolve=True)
    out_dir = os.path.join(ROOT, "output", "detcache")
    os.makedirs(out_dir, exist_ok=True)
    warmed = None
    for video in sys.argv[1:]:
        name = os.path.splitext(os.path.basename(video))[0]
        dst = os.path.join(out_dir, name + ".npz")
        if os.path.exists(dst):
            print("cached already:", dst)
            continue
        idx_csv = os.path.splitext(video)[0] + "_frames.csv"
        with open(idx_csv, newline="", encoding="utf-8") as fh:
            index = list(csv.DictReader(fh))
        cap = cv2.VideoCapture(video)
        rows, times, seqs = [], [], []
        t0 = time.perf_counter()
        i = 0
        while i < len(index):
            ok, frame = cap.read()
            if not ok:
                break
            if warmed != frame.shape[:2]:
                eng.warmup(frame.shape[:2])
                warmed = frame.shape[:2]
            det, _ = eng.infer(frame)
            for k in range(len(det)):
                rows.append([i, *det.xyxy[k].tolist(), float(det.conf[k]), int(det.cls[k])])
            times.append(float(index[i]["t_capture"]))
            seqs.append(int(index[i]["seq"]))
            i += 1
        np.savez_compressed(dst, dets=np.array(rows, dtype=np.float64).reshape(-1, 7), t=np.array(times), seq=np.array(seqs),
                            size=np.array([frame.shape[1], frame.shape[0]]))
        print(f"{name}: {i} frames, {len(rows)} detections, {time.perf_counter() - t0:.0f} s -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
