"""Tune path_prediction.PathPredictor on the TRAINING takes (take 1) and report on the HELD-OUT takes (take 2): speed read-out accuracy and path-prediction
error, both on DISTINCT images at their real times (the webcam repeats images, see video_frames.py), exactly as the live view runs it.

Detections are computed once per distinct image and cached (output/model_b/motion_dets_<session>_<model tag>.json).
Speed score (tuning objective): median |displayed - labelled| km/h over labelled speed samples >= 5 km/h, a sample with NO displayed speed counting as an
error equal to its labelled speed (so a filter cannot look good by staying silent at high speed).
Path error: predicted centre at +100/+200/+300 ms vs the labelled centre at that time, in cm (scale = rocket length / its shortest nearby labelled box),
against the no-prediction baseline (last seen position).

    .venv_train\\Scripts\\python scripts/model_b/tune_motion.py --session session_01 --rocket-cm 25 --out docs/model_b/data/motion_tuning.json
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
from path_prediction import PathPredictor                     # noqa: E402

VID = os.path.join(ROOT, "datasets", "ravan_video")
HORIZONS = (0.1, 0.2, 0.3)
FPS = 30.0


def detections(session, model, thr):
    tag = hashlib.sha1(os.path.abspath(model).encode()).hexdigest()[:8]
    cache = os.path.join(ROOT, "output", "model_b", f"motion_dets_{session}_{tag}_{thr}.json")
    if os.path.isfile(cache):
        return json.load(open(cache, encoding="utf-8"))
    try:                                     # accuracy only (no timing is measured here), so other GPU users cannot bias the result: warn, do not refuse
        print("GPU idle check:", RB.gpu_idle_check())
    except RB.BenchmarkEnvError as exc:
        print("note (accuracy-only run, continuing):", exc)
    from detr_inference import make_detr_engine
    eng = make_detr_engine(model, conf_floor=thr, color_resolve=True)
    eng.warmup((720, 1280), iterations=20)
    man = json.load(open(os.path.join(VID, "raw", session, "session.json"), encoding="utf-8"))
    out = {}
    for seg in man["segments"]:
        if seg["scenario"].split("_")[0] not in ("slow", "fast"):
            continue
        ids = run_ids(session, seg["file"])
        cap = cv2.VideoCapture(os.path.join(VID, "raw", session, seg["file"]))
        t, per = -1, {}
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t += 1
            if t > 0 and ids[t] == ids[t - 1]:
                continue
            d, _ = eng.infer(f)
            per[str(t)] = [[float(v) for v in b] + [float(s), int(c)] for b, s, c in zip(d.xyxy, d.conf, d.cls) if s >= thr]
        cap.release()
        out[seg["file"]] = per
        print("detected", seg["file"], flush=True)
    eng.close()
    json.dump(out, open(cache, "w"))
    return out


def load_takes(session, dets, rocket_cm):
    man = json.load(open(os.path.join(VID, "raw", session, "session.json"), encoding="utf-8"))
    takes = []
    for seg in man["segments"]:
        if seg["file"] not in dets:
            continue
        labels = load_reviewed_labels(session, seg["file"]) or {}
        ids = run_ids(session, seg["file"])
        truth_sp = speeds(labels, FPS, rocket_cm, None, ids) if labels else {}
        boxed = {t: L["boxes"][0] for t, L in labels.items() if L["boxes"]}
        centres = {t: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for t, b in boxed.items()}
        cm_px = {}
        for t in boxed:
            near = [max(b[2] - b[0], b[3] - b[1]) for k, b in boxed.items() if abs(k - t) <= 10]
            cm_px[t] = rocket_cm / max(min(near), 8.0)
        takes.append(dict(file=seg["file"], scenario=seg["scenario"], take=seg["take"], ids=ids, truth_sp=truth_sp, centres=centres, cm_px=cm_px,
                          dets={int(t): v for t, v in dets[seg["file"]].items()}))
    return takes


def run(takes, cfg, rocket_cm):
    sp_pairs, path_err, base_err = [], {h: [] for h in HORIZONS}, {h: [] for h in HORIZONS}
    for tk in takes:
        pp = PathPredictor(rocket_cm=rocket_cm, **cfg)
        last_seen = None
        n = len(tk["ids"])
        for t in sorted(tk["dets"]):
            dl = [Detection.make(int(r[5]), "Foe" if int(r[5]) == 0 else "Friendly", r[4], *r[:4]) for r in tk["dets"][t]]
            out = pp.update(dl, t / FPS)
            if t in tk["truth_sp"]:
                sp_pairs.append((tk["truth_sp"][t], out.speed_kmh if out.status == "tracking" else None, tk["scenario"]))
            if out.status == "tracking":
                last_seen = out.position
            if out.status == "idle" or last_seen is None:
                continue
            for (h, x, y, _s) in out.future:
                tf = t + int(round(h * FPS))
                if tf >= n or tf not in tk["centres"]:
                    continue
                g, sc = tk["centres"][tf], tk["cm_px"][tf]
                path_err[h].append(float(np.hypot(x - g[0], y - g[1])) * sc)
                base_err[h].append(float(np.hypot(last_seen[0] - g[0], last_seen[1] - g[1])) * sc)
    return sp_pairs, path_err, base_err


def speed_summary(pairs):
    out = {}
    for name, lo, hi in (("all", 0, 1e9), ("0-5", 0, 5), ("5-10", 5, 10), ("10-15", 10, 15), (">=15", 15, 1e9), (">=5", 5, 1e9), (">=10", 10, 1e9)):
        rows = [(tr, sh) for tr, sh, _ in pairs if lo <= tr < hi]
        shown = [(tr, sh) for tr, sh in rows if sh is not None]
        err = [abs(sh - tr) for tr, sh in shown]
        out[name] = dict(n=len(rows), coverage=(len(shown) / len(rows)) if rows else None,
                         median_abs_err=float(np.median(err)) if err else None,
                         within_3kmh_or_25pct=float(np.mean([abs(sh - tr) <= max(3.0, 0.25 * tr) for tr, sh in shown])) if shown else None,
                         mean_signed_err=float(np.mean([sh - tr for tr, sh in shown])) if shown else None,
                         score=float(np.median([abs((sh if sh is not None else 0.0) - tr) for tr, sh in rows])) if rows else None)
    return out


def path_summary(pe, be):
    return {f"+{int(h * 1000)}ms": dict(n=len(pe[h]), median_cm=float(np.median(pe[h])) if pe[h] else None, p90_cm=float(np.percentile(pe[h], 90)) if pe[h] else None,
                                        baseline_median_cm=float(np.median(be[h])) if be[h] else None, baseline_p90_cm=float(np.percentile(be[h], 90)) if be[h] else None)
            for h in HORIZONS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="session_01")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "model_b", "ravan_model_b.pth"))
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--rocket-cm", type=float, default=25.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dets = detections(a.session, a.model, a.thr)
    takes = load_takes(a.session, dets, a.rocket_cm)
    tr = [t for t in takes if t["take"] == 1]
    te = [t for t in takes if t["take"] == 2]
    print(f"tuning takes: {len(tr)} ({sum(len(t['truth_sp']) for t in tr)} labelled speed samples); held-out: {len(te)} ({sum(len(t['truth_sp']) for t in te)})")
    base_cfg = dict(model="cv", accel_noise=4000.0, gate_sigma=5.0, max_coast_s=0.35, min_speed_age=3, acquire_conf=0.7, retain_conf=a.thr, fast_reacquire=False)
    grid = []
    for model, acc, gate, coast, age, fr in itertools.product(["cv", "ca"], [4000.0, 15000.0, 40000.0], [5.0, 8.0, 12.0], [0.35, 0.6], [2, 3], [False, True]):
        c = dict(base_cfg, model=model, accel_noise=acc, gate_sigma=gate, max_coast_s=coast, min_speed_age=age, fast_reacquire=fr)
        if model == "ca":
            c["jerk_noise"] = acc * 15.0
        grid.append(c)
    scored = []
    for c in grid:
        sp, _, _ = run(tr, c, a.rocket_cm)
        s = speed_summary(sp)
        scored.append((s[">=5"]["score"], s["all"]["score"], c, s))
    scored.sort(key=lambda z: (z[0], z[1]))
    best = scored[0][2]
    res = {"rocket_cm": a.rocket_cm, "model": a.model, "tuned_on": "take 1", "reported_on": "take 2 (held out)", "default_config": base_cfg, "best_config": best}
    for name, cfg in (("default", base_cfg), ("tuned", best)):
        sp, pe, be = run(te, cfg, a.rocket_cm)
        res[name] = dict(speed=speed_summary(sp), path=path_summary(pe, be))
    res["tuning_top10"] = [dict(score_ge5=z[0], score_all=z[1], config=z[2]) for z in scored[:10]]
    json.dump(res, open(a.out, "w"), indent=1)
    print("best config (take 1):", best)
    for name in ("default", "tuned"):
        s, p = res[name]["speed"], res[name]["path"]
        print(f"\n== {name} filter, HELD-OUT take 2")
        for k in ("0-5", "5-10", "10-15", ">=15", "all"):
            v = s[k]
            print(f"   speed {k:>6s} km/h: n {v['n']:3d}  shown {100 * (v['coverage'] or 0):5.1f} %  median |err| "
                  f"{v['median_abs_err'] if v['median_abs_err'] is None else round(v['median_abs_err'], 2)} km/h  within 3 km/h or 25 %: "
                  f"{v['within_3kmh_or_25pct'] if v['within_3kmh_or_25pct'] is None else round(100 * v['within_3kmh_or_25pct'])} %  bias {v['mean_signed_err'] if v['mean_signed_err'] is None else round(v['mean_signed_err'], 1)}")
        for k, v in p.items():
            print(f"   path {k}: median {v['median_cm']:.1f} cm (no prediction {v['baseline_median_cm']:.1f}), p90 {v['p90_cm']:.1f} ({v['baseline_p90_cm']:.1f}), n {v['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
