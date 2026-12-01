"""Real-video evaluation of detectors on HELD-OUT recorded takes (datasets/ravan_video), by scenario, lighting and measured target speed.

Ground truth = the reviewed labels of build_video_dataset.py (labels/<session>/<take>.json + review.json). A frame counts as DETECTED when a detection at or
above the model's threshold overlaps the labelled box with IoU >= 0.3 or contains its centre (a motion-blurred rocket has no single "true" box, so strict
IoU 0.5 is reported separately). Empty-scene takes measure false alarms. Speed = labelled-centre displacement between consecutive frames, converted to
km/h with the rocket's real length (--rocket-cm) against its long side in nearby sharp (anchor) frames: lateral motion only, so it is a lower bound when the
rocket also moves towards / away from the camera.

    .venv_train\\Scripts\\python scripts/model_b/eval_video.py --session session_01 --rocket-cm 30 --engine A --engine color:rfdetr:models/model_b/ravan_model_b.pth ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import ravan_bench as RB                                    # noqa: E402
from build_video_dataset import load_reviewed_labels          # noqa: E402

VID = os.path.join(ROOT, "datasets", "ravan_video")
BINS = [(0, 5), (5, 10), (10, 15), (15, 1e9)]


def speeds(labels, fps, rocket_cm, anchors=None, run_ids=None):
    """km/h per labelled frame, measured between DISTINCT images (the webcam repeats images, see video_frames.py): displacement of the labelled box centre
    from the previous distinct image to this one, divided by their real time gap (frames between their first copies / fps).
    Scale (cm per pixel) = rocket length / the SHORTEST long side among labelled boxes within +-10 frames (the least-blurred view at that distance; if every
    nearby box is blurred the speed is UNDER-estimated, i.e. conservative). Lateral motion only."""
    boxed = {t: L["boxes"][0] for t, L in labels.items() if L["boxes"]}
    if run_ids is None:
        run_ids = list(range(max(labels) + 1 if labels else 0))
    first, box_of_run = {}, {}
    for t, r in enumerate(run_ids):
        first.setdefault(r, t)
        if t in boxed and r not in box_of_run:
            box_of_run[r] = boxed[t]
    sp_run = {}
    for r, b1 in box_of_run.items():
        b0 = box_of_run.get(r - 1)
        if b0 is None:
            continue
        t1 = first[r]
        near = [max(b[2] - b[0], b[3] - b[1]) for k, b in boxed.items() if abs(k - t1) <= 10]
        lpx = float(min(near)) if near else 0.0
        if lpx < 10:
            continue
        dt = (first[r] - first[r - 1]) / fps
        d = np.hypot((b1[0] + b1[2] - b0[0] - b0[2]) / 2, (b1[1] + b1[3] - b0[1] - b0[3]) / 2)
        sp_run[r] = float(d * (rocket_cm / lpx) / dt / 100.0 * 3.6)
    return {t: sp_run[r] for t, r in enumerate(run_ids) if r in sp_run and t in boxed}


def hit(det_xyxy, gt):
    if len(det_xyxy) == 0:
        return False, False
    g = np.array([gt[:4]], np.float32)
    iou = RB.iou_matrix(det_xyxy, g)[:, 0]
    gc = ((gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2)
    cin = [(b[0] <= gc[0] <= b[2] and b[1] <= gc[1] <= b[3]) or (gt[0] <= (b[0] + b[2]) / 2 <= gt[2] and gt[1] <= (b[1] + b[3]) / 2 <= gt[3]) for b in det_xyxy]
    return bool((iou >= 0.3).any() or any(cin)), bool((iou >= 0.5).any())


def evaluate(engine, spec, takes, thr, rocket_cm):
    res = {"by_take": {}, "by_scenario": {}, "by_speed": {f"{a}-{b if b < 1e8 else 'inf'} km/h": [0, 0] for a, b in BINS}, "by_source": {}}
    lat = []
    for tk in takes:
        cap = cv2.VideoCapture(tk["video"])
        labels = tk["labels"]
        sp = speeds(labels, tk["fps"], rocket_cm, tk.get("anchors"), tk.get("run_ids")) if rocket_cm else {}
        n_lab = n_hit = n_strict = 0
        fp_frames = fp_total = frames = 0
        seq, drops, centres = [], 0, []
        t = -1
        if hasattr(engine, "reset_state"):
            engine.reset_state()
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t += 1
            if tk.get("run_ids") is not None and t > 0 and t < len(tk["run_ids"]) and tk["run_ids"][t] == tk["run_ids"][t - 1]:
                continue                                         # an exact copy of the previous image: scored once, not three times
            frames += 1
            t0 = time.perf_counter()
            d, _ = engine.infer(f)
            lat.append((time.perf_counter() - t0) * 1000)
            dd = RB._to_det(d)
            keep = dd.conf >= thr
            xy = dd.xyxy[keep]
            L = labels.get(t)
            if tk["scenario"].startswith("empty"):
                fp_frames += int(len(xy) > 0)
                fp_total += len(xy)
                continue
            if L is None or not L["boxes"]:
                seq.append(None)
                continue
            gt = L["boxes"][0]
            h, s = hit(xy, gt)
            n_lab += 1
            n_hit += h
            n_strict += s
            an = tk.get("anchors", {}).get(t)
            old_saw = an is not None and RB.iou_matrix(np.array([an], np.float32), np.array([gt[:4]], np.float32))[0, 0] >= 0.3
            src = f"{tk['lighting']}: old model found it" if old_saw else f"{tk['lighting']}: old model missed it (blur / dark / far / partial)"
            res["by_source"].setdefault(src, [0, 0])
            res["by_source"][src][0] += h
            res["by_source"][src][1] += 1
            if t in sp:
                for a, b in BINS:
                    if a <= sp[t] < b:
                        k = f"{a}-{b if b < 1e8 else 'inf'} km/h"
                        res["by_speed"][k][0] += h
                        res["by_speed"][k][1] += 1
            if seq and seq[-1] is True and not h:
                drops += 1
            seq.append(bool(h))
            if h:
                g = np.array([gt[:4]], np.float32)
                j = int(np.argmax(RB.iou_matrix(xy, g)[:, 0])) if len(xy) else None
                if j is not None:
                    centres.append((t, (xy[j, 0] + xy[j, 2]) / 2 - (gt[0] + gt[2]) / 2, (xy[j, 1] + xy[j, 3]) / 2 - (gt[1] + gt[3]) / 2))
            # false detections on a labelled rocket frame = detections that do not touch the rocket
            for b in xy:
                if hit(np.array([b], np.float32), gt)[0] is False:
                    fp_total += 1
        cap.release()
        err = [np.hypot(dx, dy) for _, dx, dy in centres]
        jit = [np.hypot(centres[i][1] - centres[i - 1][1], centres[i][2] - centres[i - 1][2]) for i in range(1, len(centres)) if centres[i][0] == centres[i - 1][0] + 1]
        r = dict(scenario=tk["scenario"], lighting=tk["lighting"], frames=frames, labelled=n_lab,
                 recall=(n_hit / n_lab) if n_lab else None, recall_iou50=(n_strict / n_lab) if n_lab else None,
                 missed_frame_rate=(1 - n_hit / n_lab) if n_lab else None, dropouts_per_100=(100 * drops / n_lab) if n_lab else None,
                 centre_err_px=float(np.mean(err)) if err else None, centre_jitter_px=float(np.mean(jit)) if jit else None,
                 fp_frame_rate=(fp_frames / frames) if tk["scenario"].startswith("empty") else None, fp_per_frame=fp_total / max(frames, 1),
                 max_speed_kmh=max(sp.values()) if sp else None)
        res["by_take"][os.path.basename(tk["video"])] = r
        sc = res["by_scenario"].setdefault(tk["scenario"], dict(labelled=0, hits=0, frames=0, fp_frames=0))
        sc["labelled"] += n_lab
        sc["hits"] += n_hit
        sc["frames"] += frames
        sc["fp_frames"] += fp_frames
    for sc in res["by_scenario"].values():
        sc["recall"] = sc["hits"] / sc["labelled"] if sc["labelled"] else None
        sc["fp_frame_rate"] = sc["fp_frames"] / sc["frames"] if sc["frames"] else None
    lat = np.array(lat[30:] if len(lat) > 60 else lat)
    res["latency_ms"] = dict(mean=float(lat.mean()), p99=float(np.percentile(lat, 99))) if len(lat) else None
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True)
    ap.add_argument("--engine", action="append", required=True, help="harness engine spec, optionally NAME=spec, e.g. 'B-old=color:rfdetr:models/model_b/ravan_model_b.pth'")
    ap.add_argument("--thr", action="append", default=[], help="per engine threshold in the same order (default 0.5)")
    ap.add_argument("--take", type=int, default=2, help="which take number is held out (default 2)")
    ap.add_argument("--rocket-cm", type=float, default=0.0, help="real rocket length in cm (for km/h); 0 = no speed analysis")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("GPU idle check:", RB.gpu_idle_check())
    takes = []
    for s in a.session:
        man = json.load(open(os.path.join(VID, "raw", s, "session.json"), encoding="utf-8"))
        for seg in man["segments"]:
            if seg["take"] != a.take:
                continue
            labels = load_reviewed_labels(s, seg["file"])
            if labels is None:
                print("no reviewed labels for", seg["file"], "- skipped")
                continue
            lj = os.path.join(VID, "labels", s, seg["file"].replace(".avi", ".json"))
            raw_d = json.load(open(lj, encoding="utf-8")).get("raw_detections", {}) if os.path.isfile(lj) else {}
            anchors = {int(t): d[0][:4] for t, d in raw_d.items() if d and d[0][4] >= 0.6}     # sharp frames (old model confident): rocket length reference
            from video_frames import run_ids as _run_ids
            takes.append(dict(video=os.path.join(VID, "raw", s, seg["file"]), scenario=seg["scenario"], lighting=seg["lighting"], fps=seg["real_fps"] or 30.0, labels=labels,
                              anchors=anchors, run_ids=_run_ids(s, seg["file"])))
    print(f"{len(takes)} held-out takes")
    out = dict(sessions=a.session, held_out_take=a.take, rocket_cm=a.rocket_cm, engines={})
    for i, spec in enumerate(a.engine):
        name, _, sp = spec.partition("=") if "=" in spec.split(":")[0] else (spec, "", spec)
        sp = sp or spec
        thr = float(a.thr[i]) if i < len(a.thr) else 0.5
        ename, _, arg = sp.partition(":")
        eng = RB.ENGINE_FACTORIES[ename](arg)
        r = evaluate(eng, sp, takes, thr, a.rocket_cm)
        r["spec"], r["thr"] = sp, thr
        out["engines"][name] = r
        if hasattr(eng, "close"):
            eng.close()
        print(f"\n== {name} (thr {thr}) latency {r['latency_ms']}")
        for k, v in r["by_scenario"].items():
            print(f"   {k:15s} recall {v['recall'] if v['recall'] is None else round(v['recall'], 3)}  fp-frame-rate {round(v['fp_frame_rate'], 3)}  labelled {v['labelled']}")
        print("   by source:", {k: f"{h}/{n}" for k, (h, n) in r["by_source"].items()})
        print("   by speed :", {k: f"{h}/{n}" for k, (h, n) in r["by_speed"].items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
