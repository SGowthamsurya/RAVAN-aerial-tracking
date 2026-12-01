"""Guided webcam recording of RAVAN training / test footage (detection data only: no serial, servo, GPIO, trigger or tracker code).

Records RAW camera frames (no overlay) from the integrated webcam with exactly the settings the application uses (MSMF, 1280x720, 30 FPS, automatic exposure;
the exposure is never changed: manual exposure gives near-black frames on this camera, see camera_exposure_probe.py). Every scenario is recorded as TWO takes, so
whole takes (never single frames) can be held out for testing.

    .venv\\Scripts\\python scripts/model_b/record_session.py [--session NAME] [--max-segment 30]

Keys (click the window first):  SPACE start / stop the current take   N skip this scenario   R discard and redo the last take   Q finish and quit
Output: datasets/ravan_video/raw/<session>/<NN>_<scenario>_take<k>.avi (MJPG) + .csv (per-frame capture time, brightness) + session.json (manifest)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from camera_discovery import resolve_camera_index      # noqa: E402

SCENARIOS = [
    ("empty_bright", "bright", "NO rocket in view. Normal room light. Move around naturally (sit, lean, wave your arms)."),
    ("still_bright", "bright", "Hold the rocket STILL at different spots: near / far, left / right, tilted. Pause 1-2 s at each spot."),
    ("slow_bright", "bright", "Move the rocket SLOWLY across the view in different directions and distances."),
    ("fast_bright", "bright", "Move the rocket FAST: brisk swings across the view (10-15 km/h), near AND 2-3 m away. Keep it in view."),
    ("empty_dim", "dim", "DIM THE LIGHTS (lamp off / curtains). NO rocket in view. Move around naturally."),
    ("still_dim", "dim", "Lights still dim. Hold the rocket STILL at different spots, near / far, tilted."),
    ("slow_dim", "dim", "Lights still dim. Move the rocket SLOWLY across the view."),
    ("fast_dim", "dim", "Lights still dim. Move the rocket FAST (brisk swings, 10-15 km/h), near and far."),
    ("friendly_mixed", "bright", "OPTIONAL (press N to skip): lights normal. Green (Friendly) rocket and the red one, still and moving."),
]
TAKES = 2


class Writer(threading.Thread):
    """Encodes frames on a background thread so a slow disk never stalls the capture loop (a stalled capture would change the real frame timing)."""

    def __init__(self, path: str, size, fps: float, quality: int) -> None:
        super().__init__(daemon=True)
        self.q: "queue.Queue" = queue.Queue(maxsize=256)
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"MJPG"), fps, size)
        if not self.vw.isOpened():
            raise RuntimeError(f"cannot open video writer {path}")
        self.vw.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)
        self.dropped = 0
        self.written = 0

    def put(self, frame) -> None:
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def run(self) -> None:
        while True:
            f = self.q.get()
            if f is None:
                break
            self.vw.write(f)
            self.written += 1
        self.vw.release()

    def close(self) -> None:
        self.q.put(None)
        self.join(timeout=30)


def panel(frame_small, lines, rec: bool):
    h, w = frame_small.shape[:2]
    over = frame_small.copy()
    cv2.rectangle(over, (0, 0), (w, 30 + 26 * len(lines)), (20, 20, 20), -1)
    out = cv2.addWeighted(over, 0.75, frame_small, 0.25, 0)
    for i, (text, col) in enumerate(lines):
        cv2.putText(out, text, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
    if rec:
        cv2.circle(out, (w - 30, 30), 12, (0, 0, 255), -1)
    return out


def wrap(text, width=78):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 > width:
            lines.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    return lines + ([cur] if cur else [])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=time.strftime("session_%Y%m%d_%H%M%S"))
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "ravan_video", "raw"))
    ap.add_argument("--max-segment", type=float, default=30.0, help="a take stops by itself after this many seconds")
    ap.add_argument("--max-session", type=float, default=2400.0, help="the whole session ends after this many seconds (safety limit)")
    ap.add_argument("--quality", type=int, default=92)
    a = ap.parse_args()

    out_dir = os.path.join(a.out, a.session)
    os.makedirs(out_dir, exist_ok=True)
    idx, dev = resolve_camera_index("msmf")
    cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("STOP: cannot open the integrated camera (is another program using it?)")
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = cap.read()
    if not ok:
        print("STOP: camera returned no frame")
        cap.release()
        return 2
    H, W = frame.shape[:2]
    manifest_path = os.path.join(out_dir, "session.json")
    manifest = dict(session=a.session, camera=dict(name=dev.name, index=idx, backend="msmf", width=W, height=H, exposure="automatic (never changed)"),
                    started=time.strftime("%Y-%m-%d %H:%M:%S"), segments=[])
    print(f"Recording session '{a.session}' -> {out_dir}\nCamera: {dev.name} (MSMF index {idx}) {W}x{H}\n"
          "Click the window, then SPACE = start/stop a take, N = skip scenario, R = redo last take, Q = quit.", flush=True)

    win = "RAVAN recorder (SPACE start/stop, N skip, R redo, Q quit)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t_session = time.perf_counter()
    si, take, seg_no = 0, 1, 0
    rec = None                       # dict while recording
    fps_t, fps_n, fps_val = time.perf_counter(), 0, 0.0
    quit_req = False

    def finish_take(r):
        r["writer"].close()
        r["csv_fh"].close()
        ts = np.array(r["ts"])
        seg = dict(file=os.path.basename(r["path"]), scenario=r["scenario"], lighting=r["lighting"], take=r["take"], frames=r["writer"].written,
                   dropped_by_writer=r["writer"].dropped, duration_s=float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
                   real_fps=float((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 1 else 0.0, mean_brightness=float(np.mean(r["bright"])) if r["bright"] else None,
                   started=r["started"])
        manifest["segments"].append(seg)
        json.dump(manifest, open(manifest_path, "w"), indent=1)
        print(f"  saved {seg['file']}: {seg['frames']} frames, {seg['duration_s']:.1f} s, {seg['real_fps']:.1f} FPS, brightness {seg['mean_brightness']:.0f}"
              + (f", WRITER DROPPED {seg['dropped_by_writer']}" if seg["dropped_by_writer"] else ""), flush=True)

    while True:
        ok, frame = cap.read()
        now = time.perf_counter()
        if not ok or frame is None:
            continue
        fps_n += 1
        if now - fps_t >= 1.0:
            fps_val, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        bright = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        if rec is not None:
            rec["writer"].put(frame)
            rec["csv"].writerow([len(rec["ts"]), f"{now - rec['t0']:.6f}", f"{bright:.1f}"])
            rec["ts"].append(now)
            rec["bright"].append(bright)
            if now - rec["t0"] >= a.max_segment:
                finish_take(rec)
                rec = None
                take += 1
                if take > TAKES:
                    si, take = si + 1, 1
        if si >= len(SCENARIOS):
            quit_req = True
        if quit_req or now - t_session > a.max_session:
            if rec is not None:
                finish_take(rec)
                rec = None
            break
        name, light, instr = SCENARIOS[si]
        lines = [(f"Scenario {si + 1}/{len(SCENARIOS)}: {name}   take {take}/{TAKES}", (0, 215, 255))]
        lines += [(t, (255, 255, 255)) for t in wrap(instr)]
        if rec is None:
            lines.append(("READY - press SPACE to start this take (N skip, R redo last, Q quit)", (120, 255, 120)))
        else:
            lines.append((f"RECORDING {now - rec['t0']:4.1f} s / {a.max_segment:.0f} s - SPACE to stop", (80, 80, 255)))
        lines.append((f"camera {fps_val:4.1f} FPS   brightness {bright:5.1f}   session {now - t_session:5.0f} s", (200, 200, 200)))
        cv2.imshow(win, panel(small, lines, rec is not None))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            if rec is None:
                seg_no += 1
                path = os.path.join(out_dir, f"{seg_no:02d}_{name}_take{take}.avi")
                fh = open(path.replace(".avi", ".csv"), "w", newline="")
                wr = csv.writer(fh)
                wr.writerow(["frame", "t_s", "brightness"])
                w = Writer(path, (W, H), 30.0, a.quality)
                w.start()
                rec = dict(path=path, writer=w, csv_fh=fh, csv=wr, ts=[], bright=[], t0=now, scenario=name, lighting=light, take=take,
                           started=time.strftime("%H:%M:%S"))
                print(f"  recording {os.path.basename(path)} ...", flush=True)
            else:
                finish_take(rec)
                rec = None
                take += 1
                if take > TAKES:
                    si, take = si + 1, 1
        elif k in (ord("n"), ord("N")) and rec is None:
            print(f"  skipped scenario {name}", flush=True)
            si, take = si + 1, 1
        elif k in (ord("r"), ord("R")) and rec is None and manifest["segments"]:
            last = manifest["segments"].pop()
            for ext in (".avi", ".csv"):
                p = os.path.join(out_dir, last["file"].replace(".avi", ext))
                if os.path.isfile(p):
                    os.remove(p)
            json.dump(manifest, open(manifest_path, "w"), indent=1)
            si = next(i for i, s in enumerate(SCENARIOS) if s[0] == last["scenario"])
            take = last["take"]
            print(f"  discarded {last['file']} - redo it", flush=True)
        elif k in (ord("q"), ord("Q")):
            quit_req = True
    cap.release()
    cv2.destroyAllWindows()
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(manifest, open(manifest_path, "w"), indent=1)
    tot = sum(s["frames"] for s in manifest["segments"])
    print(f"Session done: {len(manifest['segments'])} takes, {tot} frames -> {out_dir}\nCamera released.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
