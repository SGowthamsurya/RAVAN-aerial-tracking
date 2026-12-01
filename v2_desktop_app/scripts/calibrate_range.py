"""Range calibration with the rocket at a KNOWN distance: python scripts/calibrate_range.py 60
Opens the camera only (no serial / servos), runs Model B for ~3 s, measures the rocket's body length (aiming.body_of), and prints the
AIM_RANGE_SCALE that makes the estimated range equal the known distance."""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from aiming import AimModel, body_of  # noqa: E402
from camera import CameraCapture, make_source  # noqa: E402
from config import load_config  # noqa: E402
from controller import CameraGeometry  # noqa: E402
from detr_inference import make_detr_engine  # noqa: E402


def main() -> int:
    known = float(sys.argv[1])
    cfg = load_config()
    src = make_source(cfg)
    src.open()
    eng = make_detr_engine(cfg.resolved_model_b_path(), conf_floor=cfg.model_b_conf_floor, color_resolve=True)
    eng.warmup((src.height, src.width))
    geo = CameraGeometry(src.width, src.height, cfg.camera_hfov_deg)
    aim = AimModel(cfg, geo.focal_px)
    cam = CameraCapture(src, reconnect=False)
    cam.start()
    lens, seq, t_end = [], 0, time.perf_counter() + 3.5
    while time.perf_counter() < t_end:
        item = cam.slot.get(seq, timeout=0.2)
        if item is None:
            continue
        seq, pkt = item
        det, _ = eng.infer(pkt.frame)
        foes = [i for i in range(len(det)) if int(det.cls[i]) == eng.foe_id and det.conf[i] >= cfg.model_b_confidence_threshold]
        if foes:
            i = max(foes, key=lambda k: det.conf[k])
            b = body_of(pkt.frame, det.xyxy[i])
            lens.append(b.length_px)
    cam.stop()
    if len(lens) < 10:
        print(f"ERROR: rocket seen in only {len(lens)} frames")
        return 2
    L = float(np.median(lens))
    raw = geo.focal_px * cfg.aim_target_length_cm / L
    scale = known / raw
    print(f"frames {len(lens)}  rocket length median {L:.1f} px (p10 {np.percentile(lens,10):.1f} p90 {np.percentile(lens,90):.1f})")
    print(f"estimated range {raw:.1f} cm vs known {known:.1f} cm  ->  AIM_RANGE_SCALE = {scale:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
