"""Run a detector over every rocket take of a session and store its best box per frame, as labelling SUGGESTIONS for label_sheets.py (--suggest-from).
Suggestions are only a starting point: every label is still decided by eye on the sheets.

    .venv_train\\Scripts\\python scripts/model_b/suggest_video.py --session session_01 --model models/ravan_custom/model_b/training/rfdetr_video_r1/checkpoint_best_total.pth --name r1
Output: datasets/ravan_video/labels/<session>/suggest_<name>.json   {"<take>.avi": {"<frame>": [x1, y1, x2, y2, conf, cls]}}
"""
import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
VID = os.path.join(ROOT, "datasets", "ravan_video")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--low", type=float, default=0.1)
    a = ap.parse_args()
    from ravan_bench import gpu_idle_check
    print("GPU idle check:", gpu_idle_check(min_free_mb=3000.0))
    from detr_inference import make_detr_engine
    eng = make_detr_engine(a.model, conf_floor=a.low, color_resolve=False)
    eng.warmup((720, 1280), iterations=20)
    man = json.load(open(os.path.join(VID, "raw", a.session, "session.json"), encoding="utf-8"))
    out = {}
    for seg in man["segments"]:
        if seg["scenario"].startswith(("empty", "friendly")):
            continue
        cap = cv2.VideoCapture(os.path.join(VID, "raw", a.session, seg["file"]))
        t, d_out = -1, {}
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t += 1
            d, _ = eng.infer(f)
            if len(d):
                i = int(d.conf.argmax())
                d_out[str(t)] = [round(float(v), 1) for v in d.xyxy[i]] + [round(float(d.conf[i]), 3), int(d.cls[i])]
        cap.release()
        out[seg["file"]] = d_out
        print(f"{seg['file']}: {sum(1 for v in d_out.values() if v[4] >= 0.5)} frames with a box >= 0.5", flush=True)
    eng.close()
    p = os.path.join(VID, "labels", a.session, f"suggest_{a.name}.json")
    json.dump(out, open(p, "w"), indent=0)
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
