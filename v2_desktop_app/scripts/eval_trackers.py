"""Compare tracker backends for the single-target gimbal use case on SYNTHETIC detection streams.

    python scripts/eval_trackers.py [--seeds 25]

This evaluates the whole target-selection system (TargetTracker state machine + backend), because that is what drives the servos.
Common to all scenarios (30 FPS, 20 s, 1280x720, seeded): a manoeuvring Foe with sudden accelerations, detector jitter on the box,
10% missed detections, 3%/frame random false-positive Foe boxes and a Friendly passing through (must never be followed).

Scenarios
    base            + two occlusions (15 and 24 frames) and a 12-frame motion-blur episode (40% detection rate, low confidence)
    cross_visible   + a second, MORE confident Foe crosses the target's path twice while the target stays visible
    cross_occluded  + the same two crossings, but the target is HIDDEN (24 frames) exactly while the other Foe passes. Without an
                    appearance cue this is genuinely ambiguous; the question is how often the system follows the intruder afterwards.

Metrics (target = the true Foe)
    retention   share of frames with the target visible in which the system is locked on it (coasting counts: the controller keeps
                following the prediction)
    wrong%      share of locked frames in which the locked box is NOT the target although the target is visible
    jumps       times the followed box jumped > 120 px between consecutive locked frames (a servo-jerk event)
    reacq       frames from the end of an occlusion until locked on the target again (capped at 90)
    upd us      CPU time of backend.update() per frame

HONEST LIMITS: synthetic data, no camera motion (BoT-SORT's global-motion compensation cannot show a benefit), no appearance (no ReID).
It measures behaviour on the failure modes that matter here; it is not a substitute for tests on real video.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import config as C
from detections import Detections
from tracker import NoTracker, TargetState, TargetTracker, UltralyticsBackend

FPS = 30.0
W, H = 1280, 720
CROSS = [int(7.5 * FPS), int(14.8 * FPS)]                          # frame at which the intruder passes through the target position


def _box(cx, cy, s, aspect=1.25):
    w, h = s * aspect, s
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def make_scenario(seed: int, mode: str, n: int = 600):
    rng = np.random.default_rng(seed)
    dt = 1 / FPS
    p = np.array([rng.uniform(300, 900), rng.uniform(200, 500)])
    v = rng.uniform(-150, 150, 2)
    path = []
    for _ in range(n):
        a = rng.normal(0, 500, 2)
        if rng.random() < 0.01:
            a += rng.normal(0, 1800, 2)                              # sudden manoeuvre
        v = np.clip(v + a * dt, -450, 450)
        p = p + v * dt
        for k, (lo, hi) in enumerate(((120, W - 120), (100, H - 100))):
            if p[k] < lo or p[k] > hi:
                v[k] *= -1
                p[k] = min(max(p[k], lo), hi)
        path.append(p.copy())
    path = np.array(path)
    occl = {"base": [(int(4.0 * FPS), 15), (int(12.0 * FPS), 24)],
            "cross_visible": [],
            "cross_occluded": [(c - 12, 24) for c in CROSS]}[mode]
    blur = (int(10 * FPS), 12) if mode == "base" else (0, 0)
    crossing = mode != "base"
    frames, gt = [], []
    for i in range(n):
        t = i * dt
        size = 90 + 30 * math.sin(2 * math.pi * t / 9.0)
        c = path[i]
        rows = []
        occluded = any(s <= i < s + L for s, L in occl)
        in_blur = blur[0] <= i < blur[0] + blur[1]
        pdet = 0.0 if occluded else (0.4 if in_blur else 0.9)
        if rng.random() < pdet:
            conf = rng.uniform(0.28, 0.5) if in_blur else float(np.clip(rng.normal(0.75, 0.08), 0.4, 0.95))
            jit = rng.normal(0, 3.0, 2)
            rows.append(_box(c[0] + jit[0], c[1] + jit[1], size * (1 + rng.normal(0, 0.04))) + [conf, 0])
        gt.append(((float(c[0]), float(c[1])) if not occluded else None, size, (float(c[0]), float(c[1]))))
        if crossing:
            for cf, d in zip(CROSS, (1, -1)):
                if abs(i - cf) <= int(1.5 * FPS):
                    frac = (i - cf) / (1.5 * FPS)
                    pos = path[cf] + np.array([d * 500 * frac, -d * 140 * frac])
                    if rng.random() < 0.95:
                        rows.append(_box(pos[0] + rng.normal(0, 3), pos[1] + rng.normal(0, 3), 95)
                                    + [float(np.clip(rng.normal(0.88, 0.05), 0.5, 0.99)), 0])
        if rng.random() < 0.03:
            rows.append(_box(rng.uniform(100, W - 100), rng.uniform(100, H - 100), 60) + [rng.uniform(0.25, 0.7), 0])
        if 9 * FPS < i < 11 * FPS:
            rows.append(_box(400 + (i - 9 * FPS) * 6, 360, 80) + [0.9, 1])
        frames.append(Detections.from_rows(np.array(rows, np.float32)) if rows else Detections.empty())
    return frames, gt, occl


def _backend(cfg: C.Config, kind: str):
    """Backend without camera-motion compensation (synthetic streams have no images)."""
    return NoTracker() if kind == "none" else UltralyticsBackend(dataclasses.replace(cfg, tracker_type=kind), kind, allow_frame=False)


class Timed:
    def __init__(self, b):
        self.b, self.t = b, []
        self.name, self.needs_frame = b.name, False

    def update(self, det, frame):
        t0 = time.perf_counter()
        out = self.b.update(det, None)
        self.t.append((time.perf_counter() - t0) * 1e6)
        return out

    def reset(self):
        self.b.reset()


def run_one(cfg: C.Config, kind: str, mode: str, seed: int) -> Dict[str, float]:
    frames, gt, occl = make_scenario(seed, mode)
    be = Timed(_backend(cfg, kind))
    tt = TargetTracker(cfg, be, (W, H), 0, [1])
    n_vis = on_t = wrong = locked_vis = jumps = idchg = 0
    errs: List[float] = []
    last_c: Optional[Tuple[float, float]] = None
    last_id = None
    on_flags: List[bool] = []
    for i, (dets, (gc, size, _)) in enumerate(zip(frames, gt)):
        obs = tt.update(dets, i / FPS)
        locked = obs.state is TargetState.TRACKING and obs.center is not None          # coasting counts as locked
        good = False
        if locked:
            if last_c is not None and math.hypot(obs.center[0] - last_c[0], obs.center[1] - last_c[1]) > 120:
                jumps += 1
            last_c = obs.center
            if last_id is not None and obs.track_id != last_id and obs.track_id >= 0:
                idchg += 1
            last_id = obs.track_id
        else:
            last_c = None
        if gc is not None:
            n_vis += 1
            d = math.hypot(obs.center[0] - gc[0], obs.center[1] - gc[1]) if locked else 1e9
            good = d < max(40.0, 0.7 * size)
            on_t += good
            if locked:
                locked_vis += 1
                wrong += d > max(60.0, size)
            if good and obs.measured:
                errs.append(d)
        on_flags.append(good)
    reacq = []
    for s, L in occl:
        e = s + L
        k = next((j for j in range(e, min(e + 90, len(on_flags))) if on_flags[j]), None)
        reacq.append(float(k - e) if k is not None else 90.0)
    ut = np.array(be.t) if be.t else np.array([0.0])
    return {"retention": on_t / max(n_vis, 1), "wrong_frac": wrong / max(locked_vis, 1), "jumps": float(jumps), "id_changes": float(idchg),
            "rmse_px": float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan"),
            "reacq": float(np.mean(reacq)) if reacq else float("nan"),
            "update_us_mean": float(ut.mean()), "update_us_p99": float(np.percentile(ut, 99))}


def paired(cfg: C.Config, n: int, out: str) -> int:
    """Paired per-seed comparison (same scenario for every tracker) with standard errors: is a difference real or noise?"""
    pairs = (("ocsort", "bytetrack"), ("fasttrack", "bytetrack"), ("bytetrack", "none"), ("ocsort", "none"))
    kinds = sorted({k for p in pairs for k in p})
    result: Dict[str, Dict] = {}
    print(f"paired comparison over {n} seeds: mean difference A-B (+- standard error, z). "
          "Positive is better for retention; negative is better for wrong%, jumps, id changes.")
    for mode in ("base", "cross_visible"):
        runs = {k: [run_one(cfg, k, mode, s) for s in range(n)] for k in kinds}
        result[mode] = {"means": {k: {m: float(np.nanmean([r[m] for r in v])) for m in ("retention", "wrong_frac", "jumps", "id_changes", "rmse_px")}
                                  for k, v in runs.items()}, "paired": {}}
        print(f"\n[{mode}]")
        for k in runs:
            mm = result[mode]["means"][k]
            print(f"  {k:10s} retention {mm['retention'] * 100:5.1f}%  wrong {mm['wrong_frac'] * 100:5.2f}%  jumps {mm['jumps']:.2f}  id-changes {mm['id_changes']:.2f}")
        for a, b in pairs:
            row = {}
            text = []
            for m, scale in (("retention", 100), ("wrong_frac", 100), ("jumps", 1), ("id_changes", 1)):
                d = np.array([x[m] - y[m] for x, y in zip(runs[a], runs[b])]) * scale
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                row[m] = {"diff": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else 0.0}
                text.append(f"{m} {d.mean():+.2f} (+-{se:.2f}, z={row[m]['z']:+.1f})")
            result[mode]["paired"][f"{a}_vs_{b}"] = row
            print(f"  {a} vs {b}: " + "; ".join(text))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print("saved", out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data", "tracker_eval.json"))
    ap.add_argument("--trackers", default="none,bytetrack,botsort,ocsort,fasttrack,tracktrack,deepocsort")
    ap.add_argument("--paired", type=int, default=0, metavar="N", help="instead run the paired comparison over N seeds (e.g. 120)")
    args = ap.parse_args()
    cfg = C.Config()
    if args.paired:
        return paired(cfg, args.paired, os.path.join(ROOT, "docs", "data", "tracker_paired.json"))
    modes = ("base", "cross_visible", "cross_occluded")
    table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for kind in args.trackers.split(","):
        try:
            _backend(cfg, kind)
        except Exception as exc:
            print(f"{kind:11s} unavailable: {exc}")
            continue
        table[kind] = {}
        for mode in modes:
            res = [run_one(cfg, kind, mode, s) for s in range(args.seeds)]
            table[kind][mode] = {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}
    print(f"synthetic, {args.seeds} seeds x 600 frames each scenario\n")
    for mode in modes:
        print(f"--- scenario: {mode} ---")
        print(f"{'tracker':11s} {'retention':>9s} {'wrong%':>7s} {'jumps':>6s} {'idchg':>6s} {'rmse px':>8s} {'reacq fr':>9s} {'upd us':>8s} {'p99 us':>8s}")
        for k, m in table.items():
            a = m[mode]
            print(f"{k:11s} {a['retention'] * 100:8.1f}% {a['wrong_frac'] * 100:6.2f}% {a['jumps']:6.2f} {a['id_changes']:6.2f} {a['rmse_px']:8.2f} "
                  f"{a['reacq']:9.1f} {a['update_us_mean']:8.1f} {a['update_us_p99']:8.1f}")
        print()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=2)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
