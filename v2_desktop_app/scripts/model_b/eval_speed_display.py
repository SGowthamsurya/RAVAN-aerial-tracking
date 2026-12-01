"""How accurate is the live km/h read-out? Replays HELD-OUT recorded takes (take 2) through the detector and path_prediction.PathPredictor exactly as the live
view does (predictor updated on NEW images only, at their real capture times) and compares the displayed speed with the speed measured from the hand labels
(eval_video.speeds: labelled box centres of consecutive distinct images, scale from the rocket's real length). Optionally renders a demo video with the
same overlay as the live view (path + speed panel). No camera, no serial / servo code.

    .venv_train\\Scripts\\python scripts/model_b/eval_speed_display.py --session session_01 --rocket-cm 25 --model models/model_b/ravan_model_b.pth \\
        --out docs/model_b/data/speed_display_eval.json --demo output/model_b/speed_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import ravan_bench as RB                                    # noqa: E402
from build_video_dataset import load_reviewed_labels          # noqa: E402
from eval_video import speeds                                 # noqa: E402
from video_frames import run_ids                              # noqa: E402
from detectors import Detection                               # noqa: E402
from path_prediction import PathPredictor, draw_path, draw_speed_panel      # noqa: E402

VID = os.path.join(ROOT, "datasets", "ravan_video")
BINS = [(0, 5), (5, 10), (10, 15), (15, 1e9)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="session_01")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "model_b", "ravan_model_b.pth"))
    ap.add_argument("--rocket-cm", type=float, default=25.0)
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--take", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--demo", default="", help="write a demo video (MP4) of the fast held-out takes with the live overlay")
    a = ap.parse_args()
    print("GPU idle check:", RB.gpu_idle_check())
    from detr_inference import make_detr_engine
    eng = make_detr_engine(a.model, conf_floor=a.thr, color_resolve=True)
    eng.warmup((720, 1280), iterations=20)
    names = eng.names
    man = json.load(open(os.path.join(VID, "raw", a.session, "session.json"), encoding="utf-8"))
    pairs = []                       # (labelled km/h, displayed km/h or None, scenario)
    demo = None
    for seg in man["segments"]:
        kind = seg["scenario"].split("_")[0]
        if seg["take"] != a.take or kind not in ("slow", "fast"):
            continue
        labels = load_reviewed_labels(a.session, seg["file"])
        ids = run_ids(a.session, seg["file"])
        truth = speeds(labels, 30.0, a.rocket_cm, None, ids) if labels else {}
        pp = PathPredictor(acquire_conf=0.7, retain_conf=a.thr, rocket_cm=a.rocket_cm)
        cap = cv2.VideoCapture(os.path.join(VID, "raw", a.session, seg["file"]))
        t, last, peak = -1, None, []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t += 1
            new = t == 0 or ids[t] != ids[t - 1]
            if new:
                d, _ = eng.infer(f)
                dets = [Detection.make(int(c), names.get(int(c), str(c)), float(s), *map(float, b)) for b, s, c in zip(d.xyxy, d.conf, d.cls) if s >= a.thr]
                last = pp.update(dets, t / 30.0)
                if t in truth:
                    pairs.append((truth[t], last.speed_kmh if last.status == "tracking" else None, seg["scenario"]))
                if last.speed_kmh is not None and last.status == "tracking":
                    peak.append((t / 30.0, last.speed_kmh))
                peak = [(ts, v) for ts, v in peak if t / 30.0 - ts <= 3.0]
            if a.demo and kind == "fast":
                if demo is None:
                    demo = cv2.VideoWriter(a.demo, cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (1280, 720))
                g = f.copy()
                if seg["lighting"] == "dim":
                    g = cv2.convertScaleAbs(g, alpha=3.0)
                if last is not None:
                    for dd in (dets if new else []):
                        cv2.rectangle(g, (int(dd.x1), int(dd.y1)), (int(dd.x2), int(dd.y2)), (0, 0, 255), 2)
                    draw_path(g, last)
                    draw_speed_panel(g, last, max(v for _, v in peak) if peak else None)
                cv2.putText(g, f"{seg['scenario']} take {seg['take']} (held out)  frame {t}" + ("  [display brightened x3]" if seg["lighting"] == "dim" else ""),
                            (12, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                demo.write(g)
        cap.release()
        print(f"{seg['file']}: {sum(1 for p in pairs if p[2] == seg['scenario'])} labelled speed samples", flush=True)
    eng.close()
    if demo is not None:
        demo.release()
    res = {"rocket_cm": a.rocket_cm, "model": a.model, "by_bin": {}, "all": {}}

    def summ(rows):
        shown = [(tr, sh) for tr, sh, _ in rows if sh is not None]
        if not rows:
            return {"n": 0}
        err = np.array([abs(sh - tr) for tr, sh in shown]) if shown else np.array([])
        rel = np.array([abs(sh - tr) / max(tr, 1.0) for tr, sh in shown]) if shown else np.array([])
        return {"n": len(rows), "displayed": len(shown), "coverage": len(shown) / len(rows),
                "median_abs_err_kmh": float(np.median(err)) if len(err) else None, "p90_abs_err_kmh": float(np.percentile(err, 90)) if len(err) else None,
                "within_3kmh_or_25pct": float(np.mean([(e <= 3.0) or (r <= 0.25) for e, r in zip(err, rel)])) if len(err) else None,
                "mean_signed_err_kmh": float(np.mean([sh - tr for tr, sh in shown])) if shown else None}

    res["all"] = summ(pairs)
    for lo, hi in BINS:
        k = f"{lo}-{hi if hi < 1e8 else 'inf'} km/h"
        res["by_bin"][k] = summ([p for p in pairs if lo <= p[0] < hi])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
