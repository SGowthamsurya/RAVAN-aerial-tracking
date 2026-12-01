"""Overlay drawing. Runs on the main (GUI) thread only, never on the vision thread, and is skipped entirely when the display is off.

Cheap by design: boxes + a one-line status are always drawn; the multi-line debug block (DEBUG_ENABLED / 'd' key) is optional
because ~15 putText calls cost real time at 1280x720.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from detections import Detections
from tracker import TargetObservation, TargetState

COLORS = {
    "foe": (60, 60, 240),          # red (BGR)
    "friend": (80, 200, 80),       # green
    "target": (0, 255, 255),       # yellow: the locked target
    "text": (255, 255, 255),
    "dim": (200, 200, 200),
}
STATE_COLOR = {
    TargetState.SAFE_IDLE: (0, 0, 255), TargetState.SEARCHING: (200, 200, 200), TargetState.ACQUIRING: (0, 200, 255),
    TargetState.TRACKING: (0, 255, 0), TargetState.TARGET_LOST: (0, 140, 255), TargetState.REACQUIRING: (0, 200, 255),
}


def _label(img: np.ndarray, text: str, x: int, y: int, color, scale: float = 0.5) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, h + 4)
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + base - 2), color, cv2.FILLED)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, dets: Detections, obs: TargetObservation, names: Dict[int, str], foe_id: int,
                 header: str, debug_lines: Optional[Sequence[str]] = None, motion_text: str = "") -> np.ndarray:
    h, w = frame.shape[:2]
    # frame centre cross (this is what the servos try to put the target on)
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 12, cy), (cx + 12, cy), COLORS["dim"], 1)
    cv2.line(frame, (cx, cy - 12), (cx, cy + 12), COLORS["dim"], 1)

    for i in range(len(dets)):
        x1, y1, x2, y2 = (int(v) for v in dets.xyxy[i])
        k = int(dets.cls[i])
        col = COLORS["foe"] if k == foe_id else COLORS["friend"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1 if dets.conf[i] < 0.5 else 2)
        _label(frame, f"{names.get(k, k)} {int(dets.conf[i] * 100)}%", x1, y1, col)

    if obs.box is not None and obs.state is TargetState.TRACKING:
        x1, y1, x2, y2 = (int(v) for v in obs.box)
        cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), COLORS["target"], 2)
        tx, ty = (int(obs.center[0]), int(obs.center[1])) if obs.center else ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(frame, (tx, ty), 4, COLORS["target"], -1)
        cv2.line(frame, (cx, cy), (tx, ty), COLORS["target"], 1)
        _label(frame, f"TARGET id={obs.track_id}{'' if obs.measured else ' (coast)'}", x1, y2 + 18, COLORS["target"])

    col = STATE_COLOR.get(obs.state, COLORS["text"])
    cv2.putText(frame, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 1, cv2.LINE_AA)
    cv2.putText(frame, f"{obs.state.value}  {motion_text}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, f"{obs.state.value}  {motion_text}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)

    if debug_lines:
        y = 74
        for line in debug_lines:
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["text"], 1, cv2.LINE_AA)
            y += 17
    return frame
