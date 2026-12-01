"""Target body (colour centroid + orientation) and the camera-view reticle, from the PC aiming.py.

Raspberry Pi build: only the vision parts are kept (``Body``, ``body_of``, ``draw_crosshair``). The ballistics, firing solution and shot
controller of the PC version drive the trigger servo and are removed with the rest of the hardware; ``draw_crosshair`` is the PC function
with its shot-phase branches removed (on the PC they only draw when a trigger is configured).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------------------------- target body: centroid + orientation
@dataclass
class Body:
    center: Tuple[float, float]          # aim point in camera px (body centroid, or box centre as fallback)
    angle_deg: float                     # orientation of the body's long axis (0 = horizontal, 90 = vertical)
    elongation: float                    # major / minor axis ratio (1 = round)
    from_mask: bool                      # False = fell back to the box centre
    length_px: float = 0.0               # length along the body's long axis (shrinks when the rocket turns toward the camera)
    width_px: float = 0.0                # width across the long axis = the cylinder's diameter (does NOT shrink with that rotation)


def body_of(frame: Optional[np.ndarray], box: np.ndarray, min_fill: float = 0.12) -> Body:
    """Centroid and orientation of the Foe's red/pink body inside its box (image moments of a colour mask). A tilted or lying rocket
    then gets aimed at its body; its bounding-box centre can be off the body. Falls back to the box centre if too few pixels match."""
    x1, y1, x2, y2 = (float(v) for v in box)
    bc = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    fallback = Body(bc, 90.0 if (y2 - y1) >= (x2 - x1) else 0.0, max(y2 - y1, x2 - x1) / max(min(y2 - y1, x2 - x1), 1.0), False,
                    max(y2 - y1, x2 - x1))
    if frame is None:
        return fallback
    import cv2
    H, W = frame.shape[:2]
    ix1, iy1, ix2, iy2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), W), min(int(y2), H)
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return fallback
    hsv = cv2.cvtColor(frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (((h <= 12) | (h >= 155)) & (s > 50) & (v > 60)).astype(np.uint8)
    if mask.mean() < min_fill:
        return fallback
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 0:
        return fallback
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)                 # long axis, image coordinates (y down)
    common = math.sqrt(max(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2, 0.0))
    l1, l2 = (mu20 + mu02) / 2.0 + common, (mu20 + mu02) / 2.0 - common
    elong = math.sqrt(l1 / l2) if l2 > 1e-6 else 99.0
    ys, xs = np.nonzero(mask)
    proj = (xs - cx) * math.cos(theta) + (ys - cy) * math.sin(theta)            # pixel positions along the long axis
    length = float(np.percentile(proj, 99.5) - np.percentile(proj, 0.5)) if len(proj) > 20 else max(y2 - y1, x2 - x1)
    width = float(np.percentile(-(xs - cx) * math.sin(theta) + (ys - cy) * math.cos(theta), 97)
                  - np.percentile(-(xs - cx) * math.sin(theta) + (ys - cy) * math.cos(theta), 3)) if len(xs) > 20 else 0.0
    return Body((ix1 + cx, iy1 + cy), (-math.degrees(theta)) % 180.0, elong, True, length, width)


# ----------------------------------------------------------------------------------------------- crosshair overlay
def draw_crosshair(frame: np.ndarray, body: Optional[Body], alpha: float = 0.45) -> None:
    """Thin, semi-transparent reticle: gapped centre cross + ring; the target body's centroid and long axis."""
    import cv2
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    col = (218, 230, 236)                                    # warm cockpit palette (BGR): off-white idle
    ov = frame.copy()
    r, gap, arm = 26, 9, 34
    for (x0, y0, x1, y1) in ((cx - arm - gap, cy, cx - gap, cy), (cx + gap, cy, cx + arm + gap, cy),
                             (cx, cy - arm - gap, cx, cy - gap), (cx, cy + gap, cx, cy + arm + gap)):
        cv2.line(ov, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), r, col, 1, cv2.LINE_AA)
    for k in range(4):                                       # four short ticks on the ring
        a = math.pi / 4 + k * math.pi / 2
        cv2.line(ov, (int(cx + (r - 4) * math.cos(a)), int(cy + (r - 4) * math.sin(a))),
                 (int(cx + (r + 4) * math.cos(a)), int(cy + (r + 4) * math.sin(a))), col, 1, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), 1, col, -1, cv2.LINE_AA)
    if body is not None:
        bx, by = int(body.center[0]), int(body.center[1])
        cv2.circle(ov, (bx, by), 3, (127, 191, 143), -1, cv2.LINE_AA)
        if body.from_mask and body.elongation > 1.3:
            a = math.radians(body.angle_deg)
            L = 22
            cv2.line(ov, (int(bx - L * math.cos(a)), int(by + L * math.sin(a))), (int(bx + L * math.cos(a)), int(by - L * math.sin(a))),
                     (127, 191, 143), 1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, frame, 1.0 - alpha, 0, dst=frame)
