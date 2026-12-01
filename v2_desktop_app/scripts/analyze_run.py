"""Smoothness / tracking analysis of a recorded run (main.py --record or --trace).

    .venv\\Scripts\\python scripts\\analyze_run.py output\\trace_<stamp>.csv [--video output\\video_<stamp>.mp4]

From the trace (frames with motion ON and a locked target):
  * tracking error in the image (target centre - frame centre, vertical): RMS, median, p95
  * commanded tilt: speed, acceleration, direction reversals per second (hunting), dominant oscillation frequency
  * target losses
From the video (optional): the camera's REAL vertical motion, frame to frame, by phase correlation of the whole image (the
background dominates): shake/jitter that the commanded angles alone cannot show (servo buzz, mount wobble).
Writes <trace>_analysis.json and <trace>_analysis.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np


def load(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cols: Dict[str, np.ndarray] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) if v not in ("", "nan") else np.nan for v in vals])
        except ValueError:
            cols[k] = np.array(vals)
    return cols


def reversals(x: np.ndarray, min_step: float = 0.05) -> int:
    d = np.diff(x)
    d = d[np.abs(d) > min_step]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if len(d) > 1 else 0


def dominant_freq(x: np.ndarray, fs: float) -> float:
    if len(x) < 32:
        return float("nan")
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 2), np.arange(len(x)))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    band = (f > 0.5) & (f < fs / 2)
    return float(f[band][np.argmax(spec[band])]) if band.any() else float("nan")


def video_motion(video: str, index_csv: str) -> Dict[str, np.ndarray]:
    import cv2
    with open(index_csv, newline="", encoding="utf-8") as fh:
        idx = list(csv.DictReader(fh))
    cap = cv2.VideoCapture(video)
    prev, win = None, None
    seqs, dys, resp = [], [], []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= len(idx):
            break
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            if win is None:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            (dx, dy), r = cv2.phaseCorrelate(prev, g, win)
            seqs.append(int(idx[i]["seq"]))
            dys.append(dy * 2.0)
            resp.append(r)
        prev = g
        i += 1
    return {"seq": np.array(seqs), "dy": np.array(dys), "resp": np.array(resp)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--video")
    ap.add_argument("--px-per-deg", type=float, default=0.0, help="measured image px per commanded degree (tilt_step_test.py); 0 = from CAMERA_HFOV_DEG")
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import load_config
    cfg = load_config()

    c = load(args.trace)
    t = c["t_capture"] - c["t_capture"][0]
    fs = (len(t) - 1) / t[-1]
    motion = c["motion"] == 1 if "motion" in c else np.ones(len(t), bool)
    tracking = c["state"] == "TRACKING"
    on = motion & tracking
    ey = c["cy"] - cfg.camera_height / 2.0
    y1 = c["ang_y1"]
    dt = np.diff(t, prepend=t[0] - 1 / fs)
    vel = np.gradient(y1, t)
    acc = np.gradient(vel, t)

    # contiguous motion-on stretches, for per-segment oscillation measures
    segs: List[np.ndarray] = []
    run: List[int] = []
    for i in range(len(t)):
        if motion[i]:
            run.append(i)
        elif run:
            segs.append(np.array(run)); run = []
    if run:
        segs.append(np.array(run))
    mo = np.concatenate(segs) if segs else np.array([], int)
    dur_on = float(sum(t[s[-1]] - t[s[0]] for s in segs)) if segs else 0.0

    res: Dict[str, object] = {
        "trace": args.trace, "frames": len(t), "duration_s": float(t[-1]), "fps": fs,
        "motion_on_s": dur_on, "tracking_with_motion_frames": int(on.sum()),
        "losses": int(np.sum((c["state"][1:] == "TARGET_LOST") & (c["state"][:-1] == "TRACKING"))),
    }
    if on.any():
        e = ey[on]
        res.update({"err_px_y_rms": float(np.sqrt(np.nanmean(e ** 2))), "err_px_y_abs_median": float(np.nanmedian(np.abs(e))),
                    "err_px_y_abs_p95": float(np.nanpercentile(np.abs(e), 95)),
                    "err_px_y_mean": float(np.nanmean(e))})
    if len(mo):
        rev = sum(reversals(y1[s]) for s in segs)
        res.update({
            "tilt_range_deg": [float(np.nanmin(y1[mo])), float(np.nanmax(y1[mo]))],
            "tilt_speed_abs_median_dps": float(np.nanmedian(np.abs(vel[mo]))), "tilt_speed_abs_p95_dps": float(np.nanpercentile(np.abs(vel[mo]), 95)),
            "tilt_accel_abs_p95_dps2": float(np.nanpercentile(np.abs(acc[mo]), 95)),
            "direction_reversals_per_s": rev / max(dur_on, 1e-6),
            "tilt_dominant_freq_hz": dominant_freq(y1[max(segs, key=len)], fs),
            "err_dominant_freq_hz": dominant_freq(np.nan_to_num(ey[max(segs, key=len)]), fs),
        })
    vm = None
    if args.video:
        vm = video_motion(args.video, args.video.rsplit(".", 1)[0] + "_frames.csv")
        seq_on = set(c["seq"][mo].astype(int)) if len(mo) else set()
        sel = np.array([s in seq_on for s in vm["seq"]]) if len(vm["seq"]) else np.array([], bool)
        ppd = args.px_per_deg or (cfg.camera_width / 2.0) / math.tan(math.radians(cfg.camera_hfov_deg) / 2.0) * math.pi / 180.0
        if sel.any():
            d = vm["dy"][sel] / abs(ppd)                                          # deg per frame (real camera motion)
            hp = d - np.convolve(d, np.ones(5) / 5, mode="same")                    # jitter: what is left after a 5-frame average
            res.update({"video_camera_motion_deg_per_frame_abs_p95": float(np.percentile(np.abs(d), 95)),
                        "video_jitter_deg_rms": float(np.sqrt(np.mean(hp ** 2))),
                        "video_motion_reversals_per_s": reversals(np.cumsum(d), 0.02) / max(dur_on, 1e-6),
                        "video_phasecorr_response_median": float(np.median(vm["resp"][sel]))})

    base = args.trace.rsplit(".", 1)[0] + "_analysis"
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = 3 if vm is not None else 2
        fig, axs = plt.subplots(n, 1, figsize=(13, 3 * n), sharex=True)
        axs[0].plot(t, y1, lw=1, label="commanded Y1 (deg)")
        axs[0].fill_between(t, np.nanmin(y1), np.nanmax(y1), where=motion, color="tab:green", alpha=0.08, label="motion on")
        axs[0].legend(loc="upper right"); axs[0].grid(alpha=0.3)
        axs[1].plot(t, np.where(tracking, ey, np.nan), lw=1, color="tab:red", label="target error y (px, + = below centre)")
        axs[1].axhline(0, color="k", lw=0.5); axs[1].legend(loc="upper right"); axs[1].grid(alpha=0.3)
        if vm is not None and len(vm["seq"]):
            s2t = dict(zip(c["seq"].astype(int), t))
            tv = np.array([s2t.get(int(s), np.nan) for s in vm["seq"]])
            axs[2].plot(tv, vm["dy"], lw=0.8, color="tab:purple", label="real camera motion from video (px/frame)")
            axs[2].legend(loc="upper right"); axs[2].grid(alpha=0.3)
        axs[-1].set_xlabel("time (s)")
        fig.tight_layout(); fig.savefig(base + ".png", dpi=100)
    except Exception as exc:
        print("plot skipped:", exc)
    print(json.dumps(res, indent=2))
    print("saved", base + ".json / .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
