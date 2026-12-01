"""How well does path_prediction.PathPredictor predict where the rocket will be 0.1 / 0.2 / 0.3 s ahead, on REAL recorded takes?

Detections come from a real detector run over the video (so dropouts and blur are real); ground truth is the reviewed label centre at the future frame.
Filter settings are TUNED on take 1 (training takes) and REPORTED on take 2 (held out), against the no-model baseline "the rocket stays where it was last
seen". Errors in px and, with --rocket-cm, in cm (scale = the rocket's long side in sharp frames of that take).

    .venv_train\\Scripts\\python scripts/model_b/eval_path_prediction.py --session session_01 --engine color:rfdetr:<ckpt> --thr 0.4 --rocket-cm 30 --out ...
"""
from __future__ import annotations

import argparse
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
from detectors import Detection                               # noqa: E402
from path_prediction import PathPredictor                     # noqa: E402

VID = os.path.join(ROOT, "datasets", "ravan_video")
STEPS = (3, 6, 9)                                             # frames ahead at 30 FPS = 0.1 / 0.2 / 0.3 s


def run_detector(eng, video, thr):
    names = getattr(eng, "names", {0: "Foe", 1: "Friendly"})
    cap = cv2.VideoCapture(video)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d, _ = eng.infer(f)
        dd = RB._to_det(d)
        out.append(sorted([Detection.make(int(c), names.get(int(c), str(c)), float(s), *map(float, b)) for b, s, c in zip(dd.xyxy, dd.conf, dd.cls) if s >= thr],
                          key=lambda d: -d.confidence))
    cap.release()
    return out


def scale_cm_per_px(labels, rocket_cm):
    a = [max(L["boxes"][0][2] - L["boxes"][0][0], L["boxes"][0][3] - L["boxes"][0][1]) for L in labels.values() if L["source"] == "B-anchor" and L["boxes"]]
    return (rocket_cm / float(np.median(a))) if (a and rocket_cm) else None


def score(takes, cfg, fps=30.0):
    err = {k: [] for k in STEPS}
    base = {k: [] for k in STEPS}
    for tk in takes:
        p = PathPredictor(model=cfg["model"], horizons_s=tuple(k / fps for k in STEPS), accel_noise=cfg["acc"], jerk_noise=cfg["jerk"], acquire_conf=cfg["acq"],
                          retain_conf=cfg["ret"])
        # ground truth for a future frame: the hand label if that frame was labelled, otherwise a CONFIDENT (>= 0.7) detection of the evaluated detector
        # (labels are sparse; a confident detection on the future frame is what the tracker will actually be compared with)
        gt = {t: ((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2) for t, ds in enumerate(tk["dets"]) for d in ds[:1] if d.confidence >= 0.7}
        for t, L in tk["labels"].items():
            if L["boxes"]:
                gt[t] = ((L["boxes"][0][0] + L["boxes"][0][2]) / 2, (L["boxes"][0][1] + L["boxes"][0][3]) / 2)
            else:
                gt.pop(t, None)
        last_seen = None
        for t, dets in enumerate(tk["dets"]):
            out = p.update(dets, t / fps)
            if out.status == "tracking":
                last_seen = out.position
            if out.status == "idle" or last_seen is None:
                continue
            for (h, x, y, s), k in zip(out.future, STEPS):
                g = gt.get(t + k)
                if g is None:
                    continue
                e = float(np.hypot(x - g[0], y - g[1])) * (tk["cm_px"] or 1.0)
                b = float(np.hypot(last_seen[0] - g[0], last_seen[1] - g[1])) * (tk["cm_px"] or 1.0)
                err[k].append(e)
                base[k].append(b)
    summ = {}
    for k in STEPS:
        e, b = np.array(err[k]), np.array(base[k])
        summ[f"+{int(1000 * k / fps)}ms"] = dict(n=int(len(e)), median=float(np.median(e)) if len(e) else None, p90=float(np.percentile(e, 90)) if len(e) else None,
                                                  baseline_median=float(np.median(b)) if len(b) else None, baseline_p90=float(np.percentile(b, 90)) if len(b) else None)
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--thr", type=float, default=0.4, help="lowest detection confidence passed to the predictor (its retain threshold)")
    ap.add_argument("--rocket-cm", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("GPU idle check:", RB.gpu_idle_check())
    ename, _, arg = a.engine.partition(":")
    eng = RB.ENGINE_FACTORIES[ename](arg)
    sets = {1: [], 2: []}
    for s in a.session:
        man = json.load(open(os.path.join(VID, "raw", s, "session.json"), encoding="utf-8"))
        for seg in man["segments"]:
            if seg["scenario"].startswith(("empty", "friendly")) or seg["take"] not in sets:
                continue
            labels = load_reviewed_labels(s, seg["file"])
            if not labels:
                continue
            dets = run_detector(eng, os.path.join(VID, "raw", s, seg["file"]), a.thr)
            sets[seg["take"]].append(dict(file=seg["file"], scenario=seg["scenario"], labels=labels, dets=dets, cm_px=scale_cm_per_px(labels, a.rocket_cm)))
            print("detected", seg["file"], flush=True)
    if hasattr(eng, "close"):
        eng.close()
    unit = "cm" if a.rocket_cm else "px"
    grid = [dict(model=m, acc=acc, jerk=j, acq=0.7, ret=a.thr) for m, acc, j in itertools.product(["cv", "ca"], [1000.0, 4000.0, 12000.0], [20000.0, 60000.0, 200000.0])]
    grid = [g for g in grid if not (g["model"] == "cv" and g["jerk"] != 60000.0)]          # jerk noise is unused by the constant-velocity model
    tuned = []
    for g in grid:
        r = score(sets[1], g)
        tuned.append((r["+200ms"]["median"] if r["+200ms"]["median"] is not None else 1e9, g, r))
    tuned.sort(key=lambda z: z[0])
    best = tuned[0][1]
    test = score(sets[2], best)
    test_by_scen = {}
    for scen in sorted(set(tk["scenario"] for tk in sets[2])):
        test_by_scen[scen] = score([tk for tk in sets[2] if tk["scenario"] == scen], best)
    out = dict(engine=a.engine, unit=unit, rocket_cm=a.rocket_cm, tuned_on="take 1", reported_on="take 2", best_config=best,
               tuning=[dict(config=g, plus200_median=m) for m, g, _ in tuned], test_all=test, test_by_scenario=test_by_scen)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"best config (tuned on take 1): {best}")
    for k, v in test.items():
        print(f"  held-out {k}: median {v['median']:.1f} {unit}  p90 {v['p90']:.1f}  (no-prediction baseline median {v['baseline_median']:.1f}, p90 {v['baseline_p90']:.1f})  n={v['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
