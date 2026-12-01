"""Camera-view HUD in the telemetry window style: translucent top status bar with pills, corner-bracket boxes with a soft glow on the
locked target, pill labels, and a bottom hint strip. Pure OpenCV (anti-aliased) so it stays cheap at 30 FPS on the display thread."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from detections import Detections
from tracker import TargetObservation, TargetState

HUD = {                         # warm cockpit palette (BGR), same as telemetry.py
    "acc": (61, 179, 242),      # amber gold - locked target, primary accent
    "pink": (77, 96, 229),      # coral - Foe (name kept for the call sites)
    "ok": (127, 191, 143),      # sage - tracking / Friendly / locked
    "warn": (58, 145, 232),     # burnt orange - caution (coasting, acquiring)
    "bad": (77, 96, 229),       # coral - lost / fire
    "sand": (163, 201, 217),    # sand - neutral info / loading
    "txt": (218, 230, 236),
    "dim": (128, 141, 150),
    "panel": (13, 15, 16),
}
_F = cv2.FONT_HERSHEY_DUPLEX


def _rrect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, r: int, color, thickness: int = -1) -> None:
    """Rounded rectangle, anti-aliased; filled when thickness < 0."""
    r = max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
    for cx, cy, a0 in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(img, (cx, cy), (r, r), 0, a0, a0 + 90, color, thickness, cv2.LINE_AA)


def _brackets(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color, t: int = 2, frac: float = 0.22, dashed: bool = False) -> None:
    """Corner brackets instead of a full box."""
    lx, ly = max(8, int((x1 - x0) * frac)), max(8, int((y1 - y0) * frac))
    segs = [((x0, y0), (x0 + lx, y0)), ((x0, y0), (x0, y0 + ly)), ((x1, y0), (x1 - lx, y0)), ((x1, y0), (x1, y0 + ly)),
            ((x0, y1), (x0 + lx, y1)), ((x0, y1), (x0, y1 - ly)), ((x1, y1), (x1 - lx, y1)), ((x1, y1), (x1, y1 - ly))]
    for a, b in segs:
        if not dashed:
            cv2.line(img, a, b, color, t, cv2.LINE_AA)
            continue
        for k in (0, 2):
            p = (int(a[0] + (b[0] - a[0]) * k / 4), int(a[1] + (b[1] - a[1]) * k / 4))
            q = (int(a[0] + (b[0] - a[0]) * (k + 1) / 4), int(a[1] + (b[1] - a[1]) * (k + 1) / 4))
            cv2.line(img, p, q, color, t, cv2.LINE_AA)


def _pill_size(text: str, scale: float) -> Tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(text, _F, scale, 1)
    return tw + 20, th + 12


def draw_hud(frame: np.ndarray, dets: Detections, obs: TargetObservation, names: Dict[int, str], foe_id: int,
             info: Dict[str, str]) -> np.ndarray:
    """info keys: mode (AUTO / MANUAL), phase, fps, hint."""
    h, w = frame.shape[:2]
    target_states = (TargetState.TRACKING, TargetState.TARGET_LOST, TargetState.REACQUIRING)
    locked = obs.box if (obs.box is not None and obs.state in target_states) else None

    # ---- soft glow under the locked target's brackets
    if locked is not None:
        x1, y1, x2, y2 = (int(v) for v in locked)
        col = HUD["acc"] if obs.measured else HUD["warn"]
        glow = frame.copy()
        _brackets(glow, x1 - 6, y1 - 6, x2 + 6, y2 + 6, col, 8)
        cv2.rectangle(glow, (x1, y1), (x2, y2), col, -1)
        cv2.addWeighted(glow, 0.12, frame, 0.88, 0, dst=frame)

    # ---- translucent layer: bars + pill fills
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 52), HUD["panel"], -1)
    cv2.rectangle(ov, (0, h - 30), (w, h), HUD["panel"], -1)

    labels: List[Tuple[int, int, str, Tuple[int, int, int]]] = []
    others: List[Tuple[int, int, int, int, Tuple[int, int, int]]] = []
    for i in range(len(dets)):
        x1, y1, x2, y2 = (int(v) for v in dets.xyxy[i])
        if locked is not None and abs(x1 - locked[0]) < 6 and abs(y1 - locked[1]) < 6:
            continue
        k, conf = int(dets.cls[i]), float(dets.conf[i])
        col = HUD["pink"] if k == foe_id else HUD["ok"]
        others.append((x1, y1, x2, y2, col))
        labels.append((x1, y1, f"{str(names.get(k, k)).upper()}  {conf * 100:.0f}%", col))
    if locked is not None:
        x1, y1, x2, y2 = (int(v) for v in locked)
        col = HUD["acc"] if obs.measured else HUD["warn"]
        tag = f"TARGET  {obs.conf * 100:.0f}%  #{obs.track_id}" if obs.measured else f"TARGET  COASTING  #{obs.track_id}"
        labels.append((x1 - 6, y1 - 6, tag, col))

    pills: List[Tuple[str, Tuple[int, int, int]]] = []
    sc = {TargetState.TRACKING: HUD["ok"], TargetState.ACQUIRING: HUD["warn"], TargetState.TARGET_LOST: HUD["bad"],
          TargetState.REACQUIRING: HUD["warn"], TargetState.SAFE_IDLE: HUD["bad"]}.get(obs.state, HUD["dim"])
    pills.append((obs.state.value, sc))
    if info.get("mode"):
        pills.append((info["mode"], HUD["ok"] if info["mode"] == "AUTO" else HUD["warn"]))
    ph = info.get("phase", "")
    if ph:
        pc = HUD["acc"]
        if ph.startswith("LOADING"):
            pc = HUD["sand"]
        elif ph.startswith(("FIRE", "FIRED")):
            pc = HUD["bad"]
        elif ph == "AIMING":
            pc = HUD["acc"]
        elif ph.startswith("LOCKED"):
            pc = HUD["ok"]
        pills.append((ph, pc))

    title_w = cv2.getTextSize("RAVAN", _F, 0.9, 1)[0][0] + 8 + cv2.getTextSize("HUD", _F, 0.9, 1)[0][0]
    px = 14 + title_w + 22
    pill_pos = []
    for text, col in pills:
        pw, ph_ = _pill_size(text, 0.5)
        pill_pos.append((px, 13, pw, ph_, text, col))
        _rrect(ov, px, 13, px + pw, 13 + ph_, ph_ // 2, tuple(int(c * 0.30) for c in col), -1)
        px += pw + 8
    label_pos = []
    for lx, ly, text, col in labels:
        pw, ph_ = _pill_size(text, 0.45)
        yy = max(ly - ph_ - 6, 58)
        xx = min(max(lx, 4), w - pw - 4)
        label_pos.append((xx, yy, pw, ph_, text, col))
        _rrect(ov, xx, yy, xx + pw, yy + ph_, ph_ // 2, tuple(int(c * 0.30) for c in col), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, dst=frame)

    # ---- crisp layer
    for x1, y1, x2, y2, col in others:
        _brackets(frame, x1, y1, x2, y2, col, 1)
    if locked is not None:
        x1, y1, x2, y2 = (int(v) for v in locked)
        _brackets(frame, x1 - 6, y1 - 6, x2 + 6, y2 + 6, HUD["acc"] if obs.measured else HUD["warn"], 2, dashed=not obs.measured)
    cv2.putText(frame, "RAVAN", (14, 35), _F, 0.9, HUD["txt"], 1, cv2.LINE_AA)
    cv2.putText(frame, "HUD", (14 + cv2.getTextSize("RAVAN", _F, 0.9, 1)[0][0] + 8, 35), _F, 0.9, HUD["acc"], 1, cv2.LINE_AA)
    for xx, yy, pw, ph_, text, col in pill_pos:
        _rrect(frame, xx, yy, xx + pw, yy + ph_, ph_ // 2, col, 1)
        cv2.putText(frame, text, (xx + 10, yy + ph_ - 7), _F, 0.5, col, 1, cv2.LINE_AA)
    for xx, yy, pw, ph_, text, col in label_pos:
        _rrect(frame, xx, yy, xx + pw, yy + ph_, ph_ // 2, col, 1)
        cv2.putText(frame, text, (xx + 10, yy + ph_ - 7), _F, 0.45, HUD["txt"], 1, cv2.LINE_AA)
    hint = info.get("hint", "")
    if hint:
        cv2.putText(frame, hint, (14, h - 10), _F, 0.45, HUD["dim"], 1, cv2.LINE_AA)
    fps = info.get("fps", "")
    if fps:
        tw = cv2.getTextSize(fps, _F, 0.45, 1)[0][0]
        cv2.putText(frame, fps, (w - tw - 14, h - 10), _F, 0.45, HUD["dim"], 1, cv2.LINE_AA)
    return frame
