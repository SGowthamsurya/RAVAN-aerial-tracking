"""Hand-labelling tool for recorded RAVAN takes (motion-blurred and dim frames, where automatic labels proved unreliable: the rocket's pink is too close to
skin colour). Detection data only: no serial / servo / GPIO / trigger code.

Frames are queued in ROUNDS across all rocket takes (round 1 = every 30th frame of every take, round 2 = every 15th, then denser in fast and slow takes),
so stopping at any point leaves a balanced set. Every answer is saved immediately; running the tool again resumes where it stopped.

Keys (click the window first):
  mouse drag      draw the box around the rocket - for a motion-blurred rocket: the whole visible smear of the rocket, NOT the arm
  ENTER / SPACE   accept the box shown (yellow = model suggestion, green = your box) and go to the next frame
  N               no rocket visible in this frame (it becomes a negative example)
  S               unsure / skip (frame is not used)
  C               clear the box          B / BACKSPACE   back one frame          Q   save and quit

    .venv_train\\Scripts\\python scripts/model_b/label_tool.py --session session_01
Output: datasets/ravan_video/labels/<session>/manual.json   {"<take>.avi": {"<frame>": [x1, y1, x2, y2, cls] | "none" | "skip"}}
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
VID = os.path.join(ROOT, "datasets", "ravan_video")
STRIDES = {"still": [30], "slow": [30, 10], "fast": [30, 10, 5, 3]}


def build_queue(segs, done):
    """Rounds of increasing density, round-robin over takes within a round. Frames already answered are dropped."""
    rounds = {}
    for seg in segs:
        kind = seg["scenario"].split("_")[0]
        if kind not in STRIDES:
            continue
        n = seg["frames"]
        seen = set()
        for lvl, st in enumerate(STRIDES[kind]):
            fr = [t for t in range(st // 2, n, st) if t not in seen]
            seen.update(fr)
            rounds.setdefault(lvl, []).append((seg["file"], fr))
    q = []
    for lvl in sorted(rounds):
        lists = rounds[lvl]
        for i in range(max(len(f) for _, f in lists)):
            for take, fr in lists:
                if i < len(fr) and str(fr[i]) not in done.get(take, {}):
                    q.append((take, fr[i], lvl + 1))
    return q


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.pos = 0

    def get(self, t):
        if t != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, f = self.cap.read()
        self.pos = t + 1
        return f if ok else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--scale", type=float, default=0.75, help="display scale (0.75 -> 960x540)")
    ap.add_argument("--suggest", type=float, default=0.5, help="show the model's box as a suggestion when its confidence is at least this")
    a = ap.parse_args()
    raw = os.path.join(VID, "raw", a.session)
    lab = os.path.join(VID, "labels", a.session)
    os.makedirs(lab, exist_ok=True)
    man = json.load(open(os.path.join(raw, "session.json"), encoding="utf-8"))
    out_path = os.path.join(lab, "manual.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.isfile(out_path) else {}
    segs = [s for s in man["segments"] if not s["scenario"].startswith(("empty", "friendly"))]
    info = {s["file"]: s for s in segs}
    sugg = {}
    for s in segs:
        p = os.path.join(lab, s["file"].replace(".avi", ".json"))
        if os.path.isfile(p):
            rd = json.load(open(p, encoding="utf-8")).get("raw_detections", {})
            sugg[s["file"]] = {int(t): d[0] for t, d in rd.items() if d and d[0][4] >= a.suggest}
    queue = build_queue(segs, done)
    total = len(queue) + sum(len(v) for v in done.values())
    print(f"{len(queue)} frames to label ({total - len(queue)} already done). Click the window. Keys: drag = box, ENTER = accept, N = no rocket, S = skip, "
          "C = clear, B = back, Q = save + quit", flush=True)
    vids = {}
    gains = {}
    win = "RAVAN labelling (drag = box, ENTER accept, N none, S skip, C clear, B back, Q quit)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"p0": None, "p1": None, "drag": False}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state.update(p0=(x, y), p1=(x, y), drag=True)
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["p1"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and state["drag"]:
            state.update(p1=(x, y), drag=False)

    cv2.setMouseCallback(win, on_mouse)
    history = []
    i = 0
    t_start = time.perf_counter()
    n_session = 0
    while 0 <= i < len(queue):
        take, t, lvl = queue[i]
        if take not in vids:
            vids[take] = Video(os.path.join(raw, take))
        f = vids[take].get(t)
        if f is None:
            i += 1
            continue
        if take not in gains:
            g = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).mean()
            gains[take] = float(np.clip(120.0 / max(g, 1.0), 1.0, 5.0))
        disp_base = cv2.resize(f, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        if gains[take] > 1.05:
            disp_base = cv2.convertScaleAbs(disp_base, alpha=gains[take])
        prev = done.get(take, {}).get(str(t))
        sg = sugg.get(take, {}).get(t)
        state.update(p0=None, p1=None, drag=False)
        if isinstance(prev, list):
            state.update(p0=(int(prev[0] * a.scale), int(prev[1] * a.scale)), p1=(int(prev[2] * a.scale), int(prev[3] * a.scale)))
        answer = None
        while answer is None:
            disp = disp_base.copy()
            user_box = state["p0"] is not None and state["p1"] is not None and abs(state["p1"][0] - state["p0"][0]) > 3 and abs(state["p1"][1] - state["p0"][1]) > 3
            if user_box:
                cv2.rectangle(disp, state["p0"], state["p1"], (0, 255, 0), 2)
            elif sg is not None:
                cv2.rectangle(disp, (int(sg[0] * a.scale), int(sg[1] * a.scale)), (int(sg[2] * a.scale), int(sg[3] * a.scale)), (0, 220, 255), 2)
                cv2.putText(disp, f"model {sg[4]:.2f}", (int(sg[0] * a.scale), max(14, int(sg[1] * a.scale) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
            bar = np.zeros((54, disp.shape[1], 3), np.uint8)
            sc = info[take]["scenario"]
            el = time.perf_counter() - t_start
            rate = el / n_session if n_session else 0
            cv2.putText(bar, f"{i + 1 + total - len(queue)}/{total}  round {lvl}  {sc}  take {info[take]['take']}  frame {t}" + (f"  (dim view x{gains[take]:.1f})" if gains[take] > 1.05 else ""),
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bar, f"drag=box  ENTER=accept  N=no rocket  S=skip  C=clear  B=back  Q=quit      {n_session} done, {rate:.1f} s/frame",
                        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 255, 160), 1, cv2.LINE_AA)
            cv2.imshow(win, np.vstack([bar, disp]))
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 32):
                if user_box:
                    x1, x2 = sorted([state["p0"][0], state["p1"][0]])
                    y1, y2 = sorted([state["p0"][1], state["p1"][1]])
                    answer = [round(x1 / a.scale, 1), round(y1 / a.scale, 1), round(x2 / a.scale, 1), round(y2 / a.scale, 1), 0]
                elif sg is not None:
                    answer = [round(float(v), 1) for v in sg[:4]] + [0]
            elif k in (ord("n"), ord("N")):
                answer = "none"
            elif k in (ord("s"), ord("S")):
                answer = "skip"
            elif k in (ord("c"), ord("C")):
                state.update(p0=None, p1=None)
                sg = None
            elif k in (ord("b"), ord("B"), 8):
                answer = "back"
            elif k in (ord("q"), ord("Q")):
                answer = "quit"
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    answer = "quit"
            except cv2.error:
                answer = "quit"
        if answer == "quit":
            break
        if answer == "back":
            if history:
                i = history.pop()
            continue
        done.setdefault(take, {})[str(t)] = answer
        json.dump(done, open(out_path, "w", encoding="utf-8"), indent=0)
        history.append(i)
        n_session += 1
        i += 1
    cv2.destroyAllWindows()
    n_done = sum(len(v) for v in done.values())
    n_box = sum(1 for v in done.values() for x in v.values() if isinstance(x, list))
    n_none = sum(1 for v in done.values() for x in v.values() if x == "none")
    print(f"saved {out_path}: {n_done} frames answered ({n_box} boxes, {n_none} no-rocket); {len(queue) - min(i, len(queue))} left in the queue", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
