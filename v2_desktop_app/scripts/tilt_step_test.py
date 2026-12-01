"""Tilt step-response test (system identification). MOVES THE REAL TILT SERVOS in small steps (<= 10 deg).

The camera must ride on the tilting part and look at a STATIC, textured scene (nobody walking through it). The script commands
tilt steps exactly the way the tracker does (one RAVAN motion packet; the firmware slews at its 240 deg/s limit) and measures the
resulting image shift with phase correlation against a reference frame. From the camera's own view it measures:

  * direction  : does a Y1 increase move the camera DOWN (scene shifts UP in the image)? Must hold for SERVO_Y_DIRECTION = 1.
  * px / deg   : image pixels per COMMANDED degree -> the effective CAMERA_HFOV_DEG (includes the servo's real pulse-to-angle scale).
  * dead time  : command -> first visible motion in a delivered frame (serial + servo + camera exposure/transfer) -> SERVO_DELAY_S.
  * 10-90 % rise time, overshoot and settling (servo lag and mount wobble).

    .venv\\Scripts\\python scripts\\tilt_step_test.py --yes --set CAMERA_BACKEND="dshow"

Writes output/stepresp_<stamp>.json, .csv (every frame) and .png (plot).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from camera import CameraCapture, make_source  # noqa: E402
from config import load_config, parse_override, resolve_path  # noqa: E402
from controller import ServoAngles, VerticalMechanism  # noqa: E402
from servo_controller import SerialSetupError, ServoController  # noqa: E402

# (tilt offset from centre in COMMANDED Y1 degrees, hold seconds). Every step starts from a settled level.
SEQUENCE: List[Tuple[float, float]] = [(0, 2.0), (3, 1.2), (0, 1.2), (-3, 1.2), (0, 1.2), (6, 1.2), (0, 1.2), (-6, 1.2), (0, 1.2),
                                       (10, 1.5), (0, 1.5), (-10, 1.5), (0, 1.5)]
SCALE = 0.5                               # analyse at half resolution (phase correlation is sub-pixel anyway)


def shifts(frames: List[np.ndarray], ref: np.ndarray) -> List[Tuple[float, float, float]]:
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    out = []
    for f in frames:
        (dx, dy), resp = cv2.phaseCorrelate(ref, f.astype(np.float32), win)
        out.append((dx / SCALE, dy / SCALE, resp))
    return out


def analyse_steps(t: np.ndarray, dy: np.ndarray, cmds: List[Tuple[float, float, float]]) -> List[Dict[str, float]]:
    """cmds: (t_command, previous_offset, new_offset). dy: vertical image shift (full-res px) per frame time t."""
    res = []
    for k in range(1, len(cmds)):
        t0, prev, new = cmds[k]
        t_end = cmds[k + 1][0] if k + 1 < len(cmds) else t[-1]
        before = (t > t0 - 0.35) & (t <= t0)
        after = (t > t_end - 0.4) & (t <= t_end)
        seg = (t > t0) & (t <= t_end)
        if before.sum() < 3 or after.sum() < 3 or seg.sum() < 10:
            continue
        s0, s1 = float(np.median(dy[before])), float(np.median(dy[after]))
        d = s1 - s0
        if abs(d) < 3.0:
            res.append({"t_cmd": t0, "from": prev, "to": new, "step_deg": new - prev, "shift_px": d, "note": "no visible motion"})
            continue
        ts, frac = t[seg] - t0, (dy[seg] - s0) / d
        def first(th: float) -> float:
            i = np.argmax(frac >= th)
            return float(ts[i]) if frac[i] >= th else float("nan")
        outside = np.nonzero(np.abs(frac - 1.0) > 0.05)[0]
        res.append({"t_cmd": t0, "from": prev, "to": new, "step_deg": new - prev, "shift_px": d,
                    "px_per_deg": d / (new - prev), "dead_time_s": first(0.10), "t50_s": first(0.5), "rise_10_90_s": first(0.9) - first(0.1),
                    "overshoot_pct": max(0.0, float(frac.max()) - 1.0) * 100.0,
                    "settle_5pct_s": float(ts[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(ts) else float(ts[0])})
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation (the operator already agreed)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(overrides=dict(parse_override(s) for s in args.set))
    mech = VerticalMechanism(cfg)
    if not args.yes and input("MOVES THE TILT SERVOS by up to 10 deg. Camera on the tilt, static scene, mechanism clear? Type YES: ").strip() != "YES":
        return 1

    src = make_source(cfg)
    src.open()
    cam = CameraCapture(src, reconnect=False)
    cam.start()
    sc = ServoController(cfg)
    sc.start()
    try:
        if not sc.wait_ready(cfg.serial_handshake_timeout_s + 4):
            print("ERROR: Arduino handshake timed out")
            return 5
    except SerialSetupError as exc:
        print("ERROR:", exc)
        return 5
    sc.set_motion_enabled(True)
    x0 = cfg.servo_x_center

    def command(offset: float) -> float:
        y1, y2 = mech.angles_for_tilt(cfg.servo_y1_center + offset)
        t = time.perf_counter()
        sc.publish(ServoAngles(x0, y1, y2), t)
        return t

    frames: List[np.ndarray] = []
    times: List[float] = []
    cmds: List[Tuple[float, float, float]] = []
    seq, prev = 0, 0.0
    print(f"camera {src.describe()}\nrunning {len(SEQUENCE)} steps ...", flush=True)
    try:
        for offset, hold in SEQUENCE:
            cmds.append((command(offset), prev, offset))
            prev = offset
            t_end = time.perf_counter() + hold
            while time.perf_counter() < t_end:
                item = cam.slot.get(seq, timeout=0.1)
                if item is None:
                    continue
                seq, pkt = item
                g = cv2.cvtColor(pkt.frame, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))
                times.append(pkt.t_capture)
            if not sc.healthy:
                print("ERROR: serial link unhealthy, stopping")
                break
    finally:
        command(0.0)
        time.sleep(0.6)
        sc.set_motion_enabled(False)
        sc.stop()
        cam.stop()

    t = np.array(times)
    ref_idx = [i for i, ti in enumerate(t) if cmds[0][0] + 1.0 < ti <= cmds[1][0]]       # settled at centre, before the first step
    ref = np.mean([frames[i].astype(np.float32) for i in ref_idx], axis=0)
    sh = shifts(frames, ref)
    dy = np.array([s[1] for s in sh])
    steps = analyse_steps(t, dy, cmds)
    good = [s for s in steps if "px_per_deg" in s]
    big = [s for s in good if abs(s["step_deg"]) >= 6] or good
    w = src.width
    summary: Dict[str, object] = {"camera": src.describe(), "frames": len(t), "fps": (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0,
                                  "phase_corr_response_min": float(min(s[2] for s in sh)), "steps": steps}
    if big:
        ppd = float(np.median([s["px_per_deg"] for s in big]))
        focal = abs(ppd) * 180.0 / math.pi
        # sign: + Y1 step with SERVO_Y_DIRECTION=1 should tilt the camera DOWN -> the scene moves UP in the image (dy < 0)
        down_when_y1_up = ppd < 0
        summary.update({
            "px_per_commanded_deg": ppd,
            "y1_increase_tilts_camera": "DOWN" if down_when_y1_up else "UP",
            "servo_y_direction_ok": (cfg.servo_y_direction == 1) == down_when_y1_up,
            "effective_hfov_deg": math.degrees(2 * math.atan((w / 2.0) / focal)),
            "configured_hfov_deg": cfg.camera_hfov_deg,
            "dead_time_s_median": float(np.nanmedian([s["dead_time_s"] for s in good])),
            "t50_s_median": float(np.nanmedian([s["t50_s"] for s in good])),
            "rise_10_90_s_median": float(np.nanmedian([s["rise_10_90_s"] for s in good])),
            "overshoot_pct_median": float(np.median([s["overshoot_pct"] for s in good])),
            "settle_5pct_s_median": float(np.median([s["settle_5pct_s"] for s in good])),
        })

    out = resolve_path("output")
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out, f"stepresp_{stamp}")
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(base + ".csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "dx_px", "dy_px", "response"])
        for ti, (dx, dyy, r) in zip(t, sh):
            wr.writerow([f"{ti - t[0]:.4f}", f"{dx:.2f}", f"{dyy:.2f}", f"{r:.3f}"])
        wr.writerow([])
        wr.writerow(["t_command", "offset_deg"])
        for tc, _, off in cmds:
            wr.writerow([f"{tc - t[0]:.4f}", off])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(t - t[0], dy, ".-", ms=3, lw=1, label="measured image shift dy (px)")
        if big:
            ct, cv_ = [], []
            for k, (tc, _, off) in enumerate(cmds):
                t_next = cmds[k + 1][0] if k + 1 < len(cmds) else t[-1]
                ct += [tc - t[0], t_next - t[0]]
                cv_ += [off * summary["px_per_commanded_deg"]] * 2      # type: ignore[operator]
            ax.step(ct, cv_, where="post", lw=1, alpha=0.7, label="commanded tilt x px/deg")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("px")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(base + ".png", dpi=110)
    except Exception as exc:
        print("plot skipped:", exc)

    print(json.dumps({k: v for k, v in summary.items() if k != "steps"}, indent=2))
    for s in steps:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "t_cmd"})
    print("saved", base + ".json / .csv / .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
