"""PC-SIDE TOOL (not needed on the Raspberry Pi): does the Pi engine detect what the CURRENT PC application detects?

Runs detectors over the HELD-OUT recorded webcam takes (RAVAN_App/datasets/ravan_video, session_01, take 2 of every scenario: still / slow /
fast / empty, bright / dim; never used for training) and compares, at the app's operating point (confidence >= 0.80):
    * against the hand labels: recall (IoU >= 0.3 or centre containment, as scripts/model_b/eval_video.py), recall at IoU 0.5, false-alarm
      frame rate on the empty-scene takes, stray boxes on rocket frames
    * against the CURRENT PC app (CUDA FP16 RFDETREngine, colour-resolved classes): detections only the PC finds (would be missed on the Pi),
      only the Pi finds (extra), class flips, confidence difference and box IoU of matched detections

    PY=E:\\RAVAN\\RAVAN_PC\\.venv_train\\Scripts\\python.exe
    %PY% tools\\compare_with_pc.py dump-ref  out\\ref.json                              # current PC engine (needs the GPU)
    %PY% tools\\compare_with_pc.py dump-pi   out\\fp32.json --model models\\ravan_model_b.onnx [--fast-resize] [--threads 8]
    %PY% tools\\compare_with_pc.py score     out\\ref.json out\\fp32.json out\\int8.json ...
Each dump runs in its own process because the PC app and this folder both have modules called detr_inference / detections.
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PI_ROOT = os.path.dirname(HERE)
APP = os.path.join(os.path.dirname(PI_ROOT), "RAVAN_App")
SESSION = "session_01"
FLOOR = 0.3          # dump everything >= 0.3 (colour resolution keeps the most confident box, so filtering at 0.8 afterwards is exact)
THR = 0.8            # the app's operating point (user decision 2026-10-03: only detections >= 0.80 are tracked)


def held_out_takes():
    sys.path.insert(0, os.path.join(APP, "scripts", "model_b"))
    from build_video_dataset import load_reviewed_labels
    from video_frames import run_ids
    raw = os.path.join(APP, "datasets", "ravan_video", "raw", SESSION)
    takes = []
    for f in sorted(os.listdir(raw)):
        if f.endswith("_take2.avi"):
            labels = load_reviewed_labels(SESSION, f)
            if labels is None:
                continue
            scen = f.split("_", 1)[1].rsplit("_take", 1)[0]
            takes.append(dict(file=f, video=os.path.join(raw, f), scenario=scen, labels=labels, run_ids=run_ids(SESSION, f)))
    return takes


def dump(engine, out_path: str, label: str) -> None:
    takes = held_out_takes()
    res = {"label": label, "takes": {}}
    lat = []
    for tk in takes:
        cap = cv2.VideoCapture(tk["video"])
        frames, t, rid = {}, -1, tk["run_ids"]
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t += 1
            if rid is not None and 0 < t < len(rid) and rid[t] == rid[t - 1]:
                continue                                     # byte-identical copy of the previous webcam image: scored once
            t0 = time.perf_counter()
            d, _ = engine.infer(f)
            lat.append((time.perf_counter() - t0) * 1000.0)
            frames[t] = [[round(float(v), 2) for v in d.xyxy[i]] + [round(float(d.conf[i]), 4), int(d.cls[i])] for i in range(len(d))]
        cap.release()
        res["takes"][tk["file"]] = {"scenario": tk["scenario"], "frames": frames}
        print(f"  {tk['file']}: {len(frames)} distinct images", flush=True)
    res["latency_ms_mean"] = float(np.mean(lat[10:])) if len(lat) > 20 else float(np.mean(lat))
    with open(out_path, "w") as fh:
        json.dump(res, fh)
    print("wrote", out_path)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def hit(dets, gt):
    gc = ((gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2)
    loose = strict = False
    for b in dets:
        o = iou(b, gt)
        cin = (b[0] <= gc[0] <= b[2] and b[1] <= gc[1] <= b[3]) or (gt[0] <= (b[0] + b[2]) / 2 <= gt[2] and gt[1] <= (b[1] + b[3]) / 2 <= gt[3])
        loose |= o >= 0.3 or cin
        strict |= o >= 0.5
    return loose, strict


def score(paths) -> None:
    takes = {tk["file"]: tk for tk in held_out_takes()}
    runs = []
    for p in paths:
        with open(p) as fh:
            runs.append(json.load(fh))
    ref = runs[0]
    rows = []
    for run in runs:
        n_lab = n_hit = n_strict = stray = 0
        emp_frames = emp_fp = 0
        only_ref = only_run = flips = matched = 0
        dconf, mious = [], []
        for f, tk in takes.items():
            fr = run["takes"][f]["frames"]
            rf = ref["takes"][f]["frames"]
            for t, dets in fr.items():
                d = [x for x in dets if x[4] >= THR]
                r = [x for x in rf.get(t, []) if x[4] >= THR]
                # agreement with the current PC app
                used = set()
                for a in r:
                    best, bj = 0.0, -1
                    for j, b in enumerate(d):
                        if j not in used and iou(a, b) > best:
                            best, bj = iou(a, b), j
                    if bj >= 0 and best >= 0.5:
                        used.add(bj)
                        matched += 1
                        flips += int(a[5] != d[bj][5])
                        dconf.append(d[bj][4] - a[4])
                        mious.append(best)
                    else:
                        only_ref += 1
                only_run += len(d) - len(used)
                # against the labels
                if tk["scenario"].startswith("empty"):
                    emp_frames += 1
                    emp_fp += int(len(d) > 0)
                    continue
                L = tk["labels"].get(int(t))
                if not L or not L["boxes"]:
                    continue
                gt = L["boxes"][0]
                h, s = hit(d, gt)
                n_lab += 1
                n_hit += h
                n_strict += s
                stray += sum(1 for b in d if not hit([b], gt)[0])
        rows.append(dict(label=run["label"], recall=n_hit / max(n_lab, 1), recall50=n_strict / max(n_lab, 1), labelled=n_lab,
                         empty_fp_rate=emp_fp / max(emp_frames, 1), empty_frames=emp_frames, stray=stray, matched=matched, only_pc=only_ref,
                         only_this=only_run, flips=flips, dconf_mean=float(np.mean(dconf)) if dconf else 0.0,
                         dconf_absmax=float(np.max(np.abs(dconf))) if dconf else 0.0, box_iou_mean=float(np.mean(mious)) if mious else 0.0,
                         latency_ms=run.get("latency_ms_mean")))
    print(f"\nHeld-out takes, operating point conf >= {THR}. 'PC' = {ref['label']}")
    hdr = f"{'variant':34s} {'recall':>7s} {'rec@.5':>7s} {'emptyFP':>8s} {'stray':>6s} | {'match':>6s} {'onlyPC':>7s} {'onlyThis':>8s} {'flips':>6s} {'dConf':>7s} {'|dC|max':>8s} {'boxIoU':>7s} | {'ms':>7s}"
    print(hdr)
    for r in rows:
        print(f"{r['label'][:34]:34s} {r['recall']:7.3f} {r['recall50']:7.3f} {r['empty_fp_rate']:8.4f} {r['stray']:6d} | {r['matched']:6d} {r['only_pc']:7d} "
              f"{r['only_this']:8d} {r['flips']:6d} {r['dconf_mean']:+7.4f} {r['dconf_absmax']:8.4f} {r['box_iou_mean']:7.4f} | {r['latency_ms']:7.1f}")
    print(f"(labelled rocket images: {rows[0]['labelled']}, empty-scene images: {rows[0]['empty_frames']})")
    out = os.path.join(os.path.dirname(os.path.abspath(paths[0])), "comparison.json")
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print("wrote", out)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "dump-ref":
        sys.path.insert(0, APP)
        from detr_inference import make_detr_engine
        eng = make_detr_engine(os.path.join(APP, "models", "model_b", "ravan_model_b.pth"), conf_floor=FLOOR, color_resolve=True)
        eng.warmup((720, 1280), iterations=20)
        dump(eng, out, "PC app: CUDA FP16 RF-DETR (current)")
    elif cmd == "dump-pi":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", required=True)
        ap.add_argument("--fast-resize", action="store_true")
        ap.add_argument("--threads", type=int, default=0)
        ap.add_argument("--label", default="")
        a = ap.parse_args(sys.argv[3:])
        sys.path.insert(0, PI_ROOT)
        from detr_inference import RFDETROnnxEngine
        eng = RFDETROnnxEngine(a.model, conf_floor=FLOOR, color_resolve=True, threads=a.threads, exact_resize=not a.fast_resize)
        eng.warmup((720, 1280), iterations=3)
        dump(eng, out, a.label or f"Pi ONNX {os.path.basename(a.model)}{' fast-resize' if a.fast_resize else ''}")
    elif cmd == "score":
        score(sys.argv[2:])
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
