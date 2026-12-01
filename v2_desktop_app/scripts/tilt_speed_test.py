"""Tilt servo top-speed test. MOVES THE REAL TILT SERVOS in large single jumps (up to 60 deg).

Run it against a firmware whose slew limit is above what the servo can do (otherwise you measure the firmware, not the servo).
The camera rides on the tilt: the frame-to-frame image shift (phase correlation of consecutive frames, so large total moves are fine)
divided by the measured px/deg and the frame interval gives the real angular speed of the camera, frame by frame.

    .venv\\Scripts\\python scripts\\tilt_speed_test.py --yes [--px-per-deg 16.5]

Writes output/speedtest_<stamp>.json/.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from camera import CameraCapture, make_source  # noqa: E402
from config import load_config, parse_override, resolve_path  # noqa: E402
from controller import ServoAngles, VerticalMechanism  # noqa: E402
from servo_controller import ServoController  # noqa: E402

# (offset from centre in commanded Y1 deg, hold s): 20, 40 and 60 deg jumps in both directions
SEQUENCE: List[Tuple[float, float]] = [(0, 1.5), (-10, 1.2), (10, 1.2), (-10, 1.2), (-20, 1.2), (20, 1.2), (-20, 1.2),
                                       (-30, 1.2), (30, 1.2), (-30, 1.2), (0, 1.2)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--px-per-deg", type=float, default=16.5, help="measured image px per commanded degree (tilt_step_test.py)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(overrides=dict(parse_override(s) for s in args.set))
    mech = VerticalMechanism(cfg)
    if not args.yes and input("Large tilt JUMPS (up to 60 deg). Mechanism clear? Type YES: ").strip() != "YES":
        return 1
    src = make_source(cfg)
    src.open()
    cam = CameraCapture(src, reconnect=False)
    cam.start()
    sc = ServoController(cfg)
    sc.start()
    if not sc.wait_ready(cfg.serial_handshake_timeout_s + 4):
        print("ERROR: handshake timed out")
        return 5
    sc.set_motion_enabled(True)

    def command(off: float) -> float:
        y1, y2 = mech.angles_for_tilt(cfg.servo_y1_center + off)
        t = time.perf_counter()
        sc.publish(ServoAngles(cfg.servo_x_center, y1, y2), t)
        return t

    frames, times, cmds = [], [], []
    seq, prev = 0, 0.0
    try:
        for off, hold in SEQUENCE:
            cmds.append((command(off), prev, off))
            prev = off
            end = time.perf_counter() + hold
            while time.perf_counter() < end:
                item = cam.slot.get(seq, timeout=0.1)
                if item is None:
                    continue
                seq, pkt = item
                g = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32))
                times.append(pkt.t_capture)
    finally:
        command(0.0)
        time.sleep(0.8)
        sc.set_motion_enabled(False)
        sc.stop()
        cam.stop()

    t = np.array(times)
    win = cv2.createHanningWindow(frames[0].shape[::-1], cv2.CV_32F)
    dy = [0.0]
    resp = [1.0]
    for a, b in zip(frames[:-1], frames[1:]):
        (_, d), r = cv2.phaseCorrelate(a, b, win)
        dy.append(d * 2.0)
        resp.append(r)
    dy = np.array(dy)
    resp = np.array(resp)
    dt = np.diff(t, prepend=t[0] - 1 / 30)
    speed = -dy / args.px_per_deg / dt                    # deg/s of commanded-Y1-equivalent tilt (sign: + = Y1 increasing)
    res = []
    for k in range(1, len(cmds)):
        t0, a, b = cmds[k]
        t1 = cmds[k + 1][0] if k + 1 < len(cmds) else t[-1]
        m = (t > t0) & (t <= t1)
        if m.sum() < 5:
            continue
        step = b - a
        travel = np.cumsum(-dy[m]) / args.px_per_deg          # deg travelled since the command
        ts = t[m] - t0
        frac = travel / step
        def first(th):
            i = np.argmax(frac >= th)
            return float(ts[i]) if frac[i] >= th else float("nan")
        t10, t90 = first(0.1), first(0.9)
        res.append({"step_deg": step, "measured_travel_deg": float(travel[-1]),
                    "peak_speed_dps": float(np.max(np.abs(speed[m]))),
                    "avg_speed_10_90_dps": abs(0.8 * step) / (t90 - t10) if t90 > t10 else float("nan"),
                    "t10_s": t10, "t90_s": t90, "min_corr_response": float(resp[m].min())})
    summary = {"camera_fps": (len(t) - 1) / (t[-1] - t[0]), "px_per_deg": args.px_per_deg, "steps": res}
    for key in ("peak_speed_dps", "avg_speed_10_90_dps"):
        vals = [r[key] for r in res if abs(r["step_deg"]) >= 40 and np.isfinite(r[key])]
        summary[key + "_median_big_steps"] = float(np.median(vals)) if vals else float("nan")
    out = resolve_path("output")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, "speedtest_" + time.strftime("%Y%m%d_%H%M%S"))
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(t - t[0], np.cumsum(-dy) / args.px_per_deg, ".-", ms=3, label="camera tilt from video (deg)")
        ct, cv_ = [], []
        for k, (tc, _, off) in enumerate(cmds):
            tn = cmds[k + 1][0] if k + 1 < len(cmds) else t[-1]
            ct += [tc - t[0], tn - t[0]]
            cv_ += [off, off]
        ax[0].plot(ct, cv_, lw=1, alpha=0.7, label="commanded (deg from centre)")
        ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(t - t[0], speed, ".-", ms=3, color="tab:red", label="camera speed (deg/s)")
        ax[1].legend(); ax[1].grid(alpha=0.3); ax[1].set_xlabel("time (s)")
        fig.tight_layout(); fig.savefig(base + ".png", dpi=110)
    except Exception as exc:
        print("plot skipped:", exc)
    print(json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2))
    for r in res:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print("saved", base + ".json/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
