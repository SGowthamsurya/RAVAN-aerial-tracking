"""Command -> visible-motion latency, averaged over many small steps. MOVES THE REAL TILT SERVOS (+-STEP deg around the centre).

Robust to a busy scene: motion onset is detected from CONSECUTIVE-frame phase correlation (not against a fixed reference), and the result
is the median over N alternating steps, so it resolves the latency much better than one frame (33 ms).

    python scripts/latency_test.py --yes [--set CAMERA_WIDTH=640 --set CAMERA_HEIGHT=360]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from camera import CameraCapture, make_source  # noqa: E402
from config import load_config, parse_override, resolve_path  # noqa: E402
from controller import ServoAngles, VerticalMechanism  # noqa: E402
from servo_controller import ServoController  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--step-deg", type=float, default=4.0)
    ap.add_argument("--hold", type=float, default=0.55)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(overrides=dict(parse_override(s) for s in args.set))
    if not args.yes and input(f"Tilt steps of {args.step_deg} deg. Type YES: ").strip() != "YES":
        return 1
    mech = VerticalMechanism(cfg)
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

    scale = 320.0 / src.width
    frames, times, cmds = [], [], []
    seq = 0
    command(0.0)
    time.sleep(0.8)
    try:
        for k in range(args.steps + 1):
            off = 0.0 if k == args.steps else (args.step_deg / 2 if k % 2 == 0 else -args.step_deg / 2)
            cmds.append(command(off))
            end = time.perf_counter() + args.hold
            while time.perf_counter() < end:
                item = cam.slot.get(seq, timeout=0.1)
                if item is None:
                    continue
                seq, pkt = item
                g = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32))
                times.append(pkt.t_capture)
    finally:
        command(0.0)
        time.sleep(0.4)
        sc.set_motion_enabled(False)
        sc.stop()
        cam.stop()
    t = np.array(times)
    win = cv2.createHanningWindow(frames[0].shape[::-1], cv2.CV_32F)
    dy = np.array([0.0] + [cv2.phaseCorrelate(a, b, win)[0][1] / scale for a, b in zip(frames[:-1], frames[1:])])
    noise = np.median(np.abs(dy)) + 1e-6
    onsets, halves = [], []
    for k in range(1, len(cmds) - 1):
        t0, t1 = cmds[k], cmds[k + 1]
        m = np.nonzero((t > t0) & (t <= t1))[0]
        if len(m) < 6:
            continue
        mov = np.abs(dy[m])
        thr = max(4.0 * noise, 0.15 * mov.max())
        i = np.argmax(mov > thr)
        if mov[i] <= thr:
            continue
        # sub-frame onset: the frame that first shows motion was exposed somewhere in the previous frame interval
        onsets.append(t[m[i]] - t0)
        cum = np.cumsum(dy[m])
        j = np.argmax(np.abs(cum) >= 0.5 * np.abs(cum[-1]))
        halves.append(t[m[j]] - t0)
    res = {"camera": src.describe(), "fps": (len(t) - 1) / (t[-1] - t[0]), "steps_used": len(onsets),
           "onset_s_median": float(np.median(onsets)) if onsets else float("nan"),
           "onset_s_p25_p75": [float(np.percentile(onsets, 25)), float(np.percentile(onsets, 75))] if onsets else [],
           "half_s_median": float(np.median(halves)) if halves else float("nan")}
    out = resolve_path("output")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"latency_{src.width}x{src.height}_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w", encoding="utf-8") as fh:
        json.dump({**res, "onsets": onsets, "halves": halves}, fh, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
