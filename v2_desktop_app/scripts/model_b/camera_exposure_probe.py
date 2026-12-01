"""Which exposure / gain controls does the integrated webcam accept, and what do they do to brightness and delivered FPS?

Fast targets (10-15 km/h = 2.8-4.2 m/s) smear across the frame when the exposure is long: the exposure, not the detector, decides whether a fast rocket is
visible at all. This probe tries manual exposure values on both OpenCV backends, measures mean brightness and the real frame interval for each, and
ALWAYS restores automatic exposure at the end (driver settings can persist between sessions). Uses the webcam for about a minute. Detection-only: no
serial / servo / GPIO / trigger code.

    .venv\\Scripts\\python scripts/model_b/camera_exposure_probe.py [--out output/model_b/camera_exposure_probe.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from camera_discovery import resolve_camera_index      # noqa: E402

PROPS = {"auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "exposure": cv2.CAP_PROP_EXPOSURE, "gain": cv2.CAP_PROP_GAIN, "brightness": cv2.CAP_PROP_BRIGHTNESS,
         "fps": cv2.CAP_PROP_FPS, "width": cv2.CAP_PROP_FRAME_WIDTH, "height": cv2.CAP_PROP_FRAME_HEIGHT}


def read_props(cap):
    return {k: float(cap.get(v)) for k, v in PROPS.items()}


def measure(cap, n=45):
    for _ in range(8):                                   # let the sensor settle on the new setting
        cap.read()
    ts, means, sharp = [], [], []
    for _ in range(n):
        ok, f = cap.read()
        ts.append(time.perf_counter())
        if ok and f is not None:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            means.append(float(g.mean()))
            sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    dt = np.diff(ts)
    return dict(fps=float(1.0 / dt.mean()) if len(dt) else 0.0, mean_brightness=float(np.mean(means)) if means else None,
                sharpness=float(np.median(sharp)) if sharp else None, frames=len(means))


def probe(backend_name, backend):
    idx, dev = resolve_camera_index(backend_name)
    cap = cv2.VideoCapture(idx, backend)
    if not cap.isOpened():
        return dict(backend=backend_name, error="cannot open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    res = dict(backend=backend_name, device=dev.name, index=idx, initial=read_props(cap))
    res["auto"] = measure(cap)
    trials = []
    # manual mode: DirectShow uses 0.25 = manual / 0.75 = auto (OpenCV convention); exposure values are log2(seconds): -5 = 31 ms ... -10 = 1 ms
    for manual_flag in (0.0,):
        ok_flag = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_flag)
        for ev in (-5, -6, -7, -8, -9):
            ok = cap.set(cv2.CAP_PROP_EXPOSURE, ev)
            m = measure(cap, n=30)
            trials.append(dict(auto_flag_set=manual_flag, auto_flag_accepted=bool(ok_flag), exposure_set=ev, accepted=bool(ok),
                               exposure_read=float(cap.get(cv2.CAP_PROP_EXPOSURE)), **m))
        if any(t["accepted"] for t in trials):
            break
    res["manual_trials"] = trials
    # restore automatic exposure and verify. MEASURED on this webcam (DirectShow): AUTO_EXPOSURE=1.0 restores auto; trying several flags in a row
    # (0.75, 1.0, 3.0) left it in MANUAL mode with black frames, and the driver kept that setting for the next program. Never loop over flags here.
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
    res["after_restore"] = dict(props=read_props(cap), **measure(cap))
    cap.release()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "model_b", "camera_exposure_probe.json"))
    a = ap.parse_args()
    out = [probe("dshow", cv2.CAP_DSHOW), probe("msmf", cv2.CAP_MSMF)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for r in out:
        print(f"\n=== {r['backend']} ({r.get('device')}) initial props: {r.get('initial')}")
        if "auto" in r:
            print(f"  AUTO exposure: {r['auto']}")
        for t in r.get("manual_trials", []):
            print(f"  flag {t['auto_flag_set']:<4} exposure {t['exposure_set']:>3} accepted={t['accepted']!s:<5} read={t['exposure_read']:>6.1f} "
                  f"fps={t['fps']:5.1f} brightness={t['mean_brightness'] or 0:6.1f} sharpness={t['sharpness'] or 0:7.1f}")
        if "after_restore" in r:
            ar = r["after_restore"]
            print(f"  AFTER RESTORE: auto_exposure={ar['props']['auto_exposure']} exposure={ar['props']['exposure']} fps={ar['fps']:.1f} brightness={ar['mean_brightness']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
