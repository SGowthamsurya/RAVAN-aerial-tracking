"""Manual control (M): the arrow keys turn the gimbal; the operator aims with the HUD's firing solution and fires with F.

Arrow keys arrive as press / release events (the HUD repeats a held arrow every 60 ms; the OpenCV window delivers the OS key repeat).
    tap          one press, released quickly        -> the camera turns MANUAL_TAP_DEG (SHIFT: a fifth of it)
    hold         presses keep coming                -> after MANUAL_HOLD_DELAY_S it turns continuously at MANUAL_JOG_SPEED_DEG_S
                                                       (SHIFT: MANUAL_FINE_SPEED_DEG_S)
    release      explicit release, OR no press for MANUAL_KEY_TIMEOUT_S (a key-up lost with the window focus never leaves it running)

Directions are in CAMERA terms (right / down, degrees); the pipeline converts them to servo angles with SERVO_X/Y_DIRECTION.
Thread-safe: press() / release() run on the key thread, step() on the vision thread.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from config import Config

# key codes used by the HUD bridge (webhud.KEYS) and the OpenCV window: the Unicode arrows; +FINE = SHIFT held, +RELEASE = key up
ARROW_LEFT, ARROW_UP, ARROW_RIGHT, ARROW_DOWN = 0x2190, 0x2191, 0x2192, 0x2193
FINE, RELEASE = 0x10000, 0x20000
ARROWS: Dict[int, Tuple[int, int]] = {ARROW_LEFT: (0, -1), ARROW_RIGHT: (0, +1), ARROW_UP: (1, -1), ARROW_DOWN: (1, +1)}   # (axis, sign)
CV_ARROWS = {2424832: ARROW_LEFT, 2490368: ARROW_UP, 2555904: ARROW_RIGHT, 2621440: ARROW_DOWN}   # cv2.waitKeyEx on Windows


def decode(code: int) -> Optional[Tuple[int, int, bool, bool]]:
    """Key code -> (axis 0 = pan / 1 = tilt, sign (+ = right / down), fine, released), or None if it is not an arrow."""
    a = ARROWS.get(code & 0xFFFF)
    if a is None or code & ~(0xFFFF | FINE | RELEASE):
        return None
    return a[0], a[1], bool(code & FINE), bool(code & RELEASE)


@dataclass
class _Held:
    sign: int
    fine: bool
    t_press: float
    t_last: float


class ManualJog:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._held: Dict[int, Optional[_Held]] = {0: None, 1: None}
        self._tap = [0.0, 0.0]
        self._t_step: Optional[float] = None

    def press(self, axis: int, sign: int, fine: bool, now: float) -> None:
        with self._lock:
            h = self._held[axis]
            if h is None or h.sign != sign or now - h.t_last > self.cfg.manual_key_timeout_s:
                self._tap[axis] += sign * self.cfg.manual_tap_deg * (0.2 if fine else 1.0)    # a new press: one tap step right away
                self._held[axis] = _Held(sign, fine, now, now)
            else:
                h.fine, h.t_last = fine, now

    def release(self, axis: int) -> None:
        with self._lock:
            self._held[axis] = None

    def clear(self) -> None:
        with self._lock:
            self._held = {0: None, 1: None}
            self._tap = [0.0, 0.0]
            self._t_step = None

    @property
    def active(self) -> bool:
        with self._lock:
            return any(h is not None for h in self._held.values()) or any(self._tap)

    def step(self, now: float) -> Tuple[float, float]:
        """Camera turn (right, down) in degrees since the previous call."""
        c = self.cfg
        with self._lock:
            dt = 0.0 if self._t_step is None else min(max(now - self._t_step, 0.0), 0.1)
            self._t_step = now
            out = list(self._tap)
            self._tap = [0.0, 0.0]
            for axis, h in self._held.items():
                if h is None:
                    continue
                if now - h.t_last > c.manual_key_timeout_s:              # no repeat: the key-up was lost -> stop
                    self._held[axis] = None
                    continue
                if now - h.t_press >= c.manual_hold_delay_s:
                    out[axis] += h.sign * (c.manual_fine_speed_deg_s if h.fine else c.manual_jog_speed_deg_s) * dt
            return out[0], out[1]
