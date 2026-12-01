"""Replay the TRACKER over cached real detections (scripts/cache_detections.py) with different settings. CPU only, no hardware.

Per setting, over all cached runs:
  locked      fraction of frames in TRACKING after the first lock
  losses/min  TRACKING -> TARGET_LOST transitions
  missed      frames where Model B clearly sees a Foe (conf >= 0.7) but the tracker is NOT locked  (lower = better recall)
  weak locks  tracked segments that never had a detection >= 0.7 (proxy for locking onto a false box)
  jumps       locked-centre jumps > 25 % of the frame width between consecutive measured frames (proxy for switching objects)
The camera motion is baked into the footage (open loop), which is fine for comparing tracker / threshold settings.
"""
from __future__ import annotations

import dataclasses
import glob
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from config import load_config  # noqa: E402
from detections import Detections  # noqa: E402
from tracker import TargetState, TargetTracker, make_backend  # noqa: E402


def load_caches():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "output", "detcache", "*.npz"))):
        d = np.load(f)
        dets, t, size = d["dets"], d["t"], tuple(int(v) for v in d["size"])
        per = [dets[dets[:, 0] == i] for i in range(len(t))] if len(dets) else [np.zeros((0, 7))] * len(t)
        out.append((os.path.basename(f), t, per, size))
    return out


def replay(cfg, caches, floor):
    tot = dict(frames=0, locked=0, after_first=0, losses=0, missed=0, strong=0, weak=0, segs=0, jumps=0, minutes=0.0)
    for name, t, per, size in caches:
        trk = TargetTracker(cfg, make_backend(cfg), size, 0, [1])
        first = None
        seg_max = 0.0
        in_seg = False
        last_c = None
        prev_state = None
        for i, rows in enumerate(per):
            r = rows[rows[:, 5] >= floor] if len(rows) else rows
            det = Detections(r[:, 1:5].astype(np.float32), r[:, 5].astype(np.float32), r[:, 6].astype(np.int32)) if len(r) else Detections.empty()
            obs = trk.update(det, float(t[i]), None)
            strong = bool(len(rows)) and bool(np.any((rows[:, 5] >= 0.7) & (rows[:, 6] == 0)))
            locked = obs.state is TargetState.TRACKING
            tot["strong"] += strong
            if locked and first is None:
                first = i
            if first is not None:
                tot["after_first"] += 1
                tot["locked"] += locked
            if strong and not locked:
                tot["missed"] += 1
            if prev_state is TargetState.TRACKING and obs.state is TargetState.TARGET_LOST:
                tot["losses"] += 1
            if locked:
                if not in_seg:
                    in_seg, seg_max, last_c = True, 0.0, None
                if obs.measured and obs.center is not None:
                    seg_max = max(seg_max, obs.conf)
                    if last_c is not None and abs(obs.center[0] - last_c[0]) > 0.25 * size[0]:
                        tot["jumps"] += 1
                    last_c = obs.center
            elif in_seg:
                in_seg = False
                tot["segs"] += 1
                tot["weak"] += seg_max < 0.7
            prev_state = obs.state
        tot["frames"] += len(per)
        tot["minutes"] += (t[-1] - t[0]) / 60.0
    return {"locked": tot["locked"] / max(tot["after_first"], 1), "losses_per_min": tot["losses"] / max(tot["minutes"], 1e-6),
            "missed": tot["missed"] / max(tot["strong"], 1), "weak_locks": tot["weak"], "segments": tot["segs"], "jumps": tot["jumps"]}


def main() -> int:
    caches = load_caches()
    print(f"{len(caches)} runs, {sum(len(c[1]) for c in caches)} frames")
    base = load_config()
    base = dataclasses.replace(base, confidence_threshold=base.model_b_confidence_threshold,
                               retain_confidence_threshold=base.model_b_retain_confidence_threshold)
    cur = replay(base, caches, base.model_b_conf_floor)
    print("CURRENT (acquire 0.7 / retain 0.5 / floor 0.5, coast", base.coast_time_s, "):", {k: round(v, 3) for k, v in cur.items()})
    rows = []
    for acq, ret, coast, rh, gate in itertools.product([0.6, 0.7], [0.3, 0.4, 0.5], [0.1, 0.2, 0.3], [1, 2], [1.0, 1.5]):
        if ret > acq:
            continue
        c = dataclasses.replace(base, confidence_threshold=acq, retain_confidence_threshold=ret, nms_confidence_floor=min(ret, base.nms_confidence_floor),
                                coast_time_s=coast, reacquire_hits=rh, track_gate_factor=gate)
        r = replay(c, caches, ret)
        rows.append((r, acq, ret, coast, rh, gate))
        print(f"acq {acq} retain {ret} coast {coast} reacq_hits {rh} gate {gate}: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
