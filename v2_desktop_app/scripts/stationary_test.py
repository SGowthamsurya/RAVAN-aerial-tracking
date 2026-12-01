"""Hands-off stationary-target tracking test: runs main.py with motion enabled and --record, then scores the run.

The tilt starts at the firmware neutral (90), moves at park speed to SEARCH_TILT (RETURN_TO_CENTER_WHEN_LOST + SERVO_Y1_CENTER),
the stationary target comes into view off-centre, and the loop must acquire, centre it and then HOLD STILL. Scores: settle time,
overshoot, hunting (peak-to-peak tilt after settling), error RMS and direction reversals. MOVES THE REAL TILT SERVOS.

    .venv_train\\Scripts\\python.exe scripts\\stationary_test.py --search-tilt 108 --set KP_Y=2.5 --set SERVO_DELAY_S=0.2 ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_run import load, reversals  # noqa: E402


def score(trace: str, height: int = 720) -> dict:
    c = load(trace)
    t = c["t_capture"] - c["t_capture"][0]
    st = c["state"]
    trk = np.nonzero(st == "TRACKING")[0]
    if not len(trk):
        return {"trace": trace, "acquired": False}
    i0 = trk[0]
    ey = np.where(st == "TRACKING", c["cy"] - height / 2, np.nan)
    y1 = c["ang_y1"]
    after = np.arange(i0, len(t))
    big = [i for i in after if not np.isnan(ey[i]) and abs(ey[i]) > 25]
    t_settle = float(t[big[-1]] - t[i0]) if big else 0.0
    e0 = ey[i0]
    sign = np.sign(e0) if e0 else 1.0
    overshoot_px = float(max(0.0, np.nanmax(-sign * ey[after])))
    tail = after[t[after] > t[-1] - 12.0]                                   # last 12 s: must be calm
    return {"trace": trace, "acquired": True, "first_err_px": float(e0), "settle_s": t_settle, "overshoot_px": overshoot_px,
            "tail_err_rms_px": float(np.sqrt(np.nanmean(ey[tail] ** 2))), "tail_err_mean_px": float(np.nanmean(ey[tail])),
            "tail_tilt_ptp_deg": float(np.ptp(y1[tail])), "tail_tilt_std_deg": float(np.std(y1[tail])),
            "tail_reversals_per_s": reversals(y1[tail], 0.05) / 12.0, "final_tilt": float(y1[-1]),
            "losses": int(np.sum((st[1:] == "TARGET_LOST") & (st[:-1] == "TRACKING"))),
            "tracking_fraction_tail": float(np.mean(st[tail] == "TRACKING"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-tilt", type=float, required=True)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    before = set(glob.glob(os.path.join(ROOT, "output", "trace_*.csv")))
    y2 = 180.0 - args.search_tilt
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--model", "b", "--tilt-only", "--record", "--enable-motion", "--no-display",
           "--duration", str(args.duration), "--set", "RETURN_TO_CENTER_WHEN_LOST=true", "--set", "PARK_ON_EXIT=false",
           "--set", f"SERVO_Y1_CENTER={args.search_tilt}", "--set", f"SERVO_Y2_CENTER={y2}"]
    for s in args.set:
        cmd += ["--set", s]
    log = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    new = sorted(set(glob.glob(os.path.join(ROOT, "output", "trace_*.csv"))) - before)
    if log.returncode != 0 or not new:
        print(log.stdout[-3000:], log.stderr[-3000:])
        return 1
    r = score(new[-1])
    r["label"] = args.label
    r["settings"] = args.set
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    with open(os.path.join(ROOT, "output", "stationary_results.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
