"""Find a stationary target by sweeping the tilt. MOVES THE REAL TILT SERVOS (slowly, 5 deg steps, inside the configured limits).

Sweeps Y1 from the centre DOWN (Y1 increasing with SERVO_Y_DIRECTION=1), then UP, runs Model B on a few frames at every stop and
reports the tilt at which the Foe is seen closest to the image centre. Saves a snapshot of each hit to output/find_<stamp>_<angle>.jpg.

    .venv_train\\Scripts\\python.exe scripts\\find_target.py --set CAMERA_BACKEND="dshow"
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

from camera import CameraCapture, make_source  # noqa: E402
from config import load_config, parse_override, resolve_path  # noqa: E402
from controller import CameraGeometry, ServoAngles, VerticalMechanism  # noqa: E402
from detr_inference import make_detr_engine  # noqa: E402
from servo_controller import ServoController  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--conf", type=float, default=0.6)
    args = ap.parse_args()
    cfg = load_config(overrides=dict(parse_override(s) for s in args.set))
    mech = VerticalMechanism(cfg)
    eng = make_detr_engine(cfg.resolved_model_b_path(), conf_floor=0.3, color_resolve=True)
    src = make_source(cfg)
    src.open()
    eng.warmup((src.height, src.width))
    geo = CameraGeometry(src.width, src.height, cfg.camera_hfov_deg)
    cam = CameraCapture(src, reconnect=False)
    cam.start()
    sc = ServoController(cfg)
    sc.start()
    if not sc.wait_ready(cfg.serial_handshake_timeout_s + 4):
        print("ERROR: Arduino handshake timed out")
        return 5
    sc.set_motion_enabled(True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = resolve_path("output")
    os.makedirs(out, exist_ok=True)
    cur = cfg.servo_y1_center

    def goto(a: float) -> None:
        nonlocal cur
        a = mech.clamp_tilt(a)
        while abs(a - cur) > 0.01:                     # 30 deg/s ramp
            cur += max(-0.6, min(0.6, a - cur))
            y1, y2 = mech.angles_for_tilt(cur)
            sc.publish(ServoAngles(cfg.servo_x_center, y1, y2))
            time.sleep(0.02)

    lo, hi = mech.clamp_tilt(-1e9), mech.clamp_tilt(1e9)
    c0, step = cfg.servo_y1_center, args.step
    down = [c0 + k * step * cfg.servo_y_direction for k in range(0, 40)]
    up = [c0 - k * step * cfg.servo_y_direction for k in range(1, 40)]
    plan = [a for a in down if lo <= a <= hi] + [a for a in up if lo <= a <= hi]
    hits = []
    seq = 0
    try:
        for a in plan:
            goto(a)
            time.sleep(0.45)                           # settle + flush the camera's latency
            best = None
            for _ in range(4):
                item = cam.slot.get(seq, timeout=0.5)
                if item is None:
                    continue
                seq, pkt = item
                det, _ = eng.infer(pkt.frame)
                for i in range(len(det)):
                    if int(det.cls[i]) != eng.foe_id:
                        continue
                    x1, y1_, x2, y2_ = (float(v) for v in det.xyxy[i])
                    conf = float(det.conf[i])
                    if best is None or conf > best["conf"]:
                        best = {"tilt": a, "conf": conf, "cx": (x1 + x2) / 2, "cy": (y1_ + y2_) / 2, "h_px": y2_ - y1_, "frame": pkt.frame}
            if best and best["conf"] >= args.conf:
                ey = best["cy"] - src.height / 2
                best["err_px_y"] = ey
                best["centre_tilt_estimate"] = a + cfg.servo_y_direction * geo.px_to_deg(ey)
                cv2.imwrite(os.path.join(out, f"find_{stamp}_{a:.0f}.jpg"), best.pop("frame"))
                hits.append(best)
                print(f"tilt {a:6.1f}: Foe conf {best['conf']:.2f} at y={best['cy']:.0f} (err {ey:+.0f} px) -> centre at ~{best['centre_tilt_estimate']:.1f}", flush=True)
                if abs(ey) < src.height * 0.25:
                    break                              # close enough to the centre: stop searching
            else:
                print(f"tilt {a:6.1f}: nothing" + (f" (best conf {best['conf']:.2f})" if best else ""), flush=True)
        if hits:
            h = min(hits, key=lambda d: abs(d["err_px_y"]))
            print("FOUND", json.dumps({k: round(v, 2) for k, v in h.items()}))
            goto(h["centre_tilt_estimate"])
            time.sleep(0.5)
        else:
            print("NOT FOUND")
            goto(c0)
    finally:
        time.sleep(0.3)
        sc.set_motion_enabled(False)
        sc.stop()
        cam.stop()
    return 0 if hits else 3


if __name__ == "__main__":
    sys.exit(main())
