"""RAVAN telemetry window: a separate, dark dashboard (Pillow-rendered with Windows fonts) so the camera view stays clean.

Sections: SHOT (mode, phase, shots, trigger), TARGET (state, confidence, range big, range method, orientation), BALLISTICS (drop, aim offset,
pitch), SERVOS (pan / tilt bars), SYSTEM (FPS, latency, link). Rendered at TELEMETRY_FPS on the display thread.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

W, H = 460, 760
# warm cockpit palette (RGB): 60 % charcoal panels / 30 % warm off-white text / 10 % amber accent
BG = (16, 15, 13)
CARD = (28, 26, 23)
LINE = (52, 48, 42)
TXT = (236, 230, 218)
DIM = (150, 141, 128)
ACC = (242, 179, 61)          # amber gold - primary accent
OK = (143, 191, 127)          # sage - good / locked
WARN = (232, 145, 58)         # burnt orange - caution
BAD = (229, 96, 77)           # coral - alert / fire
PINK = (217, 201, 163)        # sand - neutral info / loading (name kept for the call sites)

_FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


def _font(name: str, size: int):
    from PIL import ImageFont
    for n in (name, "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(os.path.join(_FONT_DIR, n), size)
        except OSError:
            continue
    return ImageFont.load_default()


class Telemetry:
    def __init__(self) -> None:
        self.f_title = _font("bahnschrift.ttf", 22)
        self.f_sec = _font("seguisb.ttf", 13)
        self.f_lab = _font("segoeui.ttf", 15)
        self.f_val = _font("seguisb.ttf", 15)
        self.f_big = _font("bahnschrift.ttf", 48)
        self.f_mono = _font("consola.ttf", 14)
        self.f_pill = _font("segoeuib.ttf", 13)

    # ------------------------------------------------------------------ primitives
    @staticmethod
    def _card(d, y0: int, y1: int, title: str, f) -> None:
        d.rounded_rectangle((14, y0, W - 14, y1), radius=12, fill=CARD, outline=LINE)
        d.text((28, y0 + 9), title, font=f, fill=DIM)

    def _row(self, d, y: int, label: str, value: str, color=TXT) -> None:
        d.text((28, y), label, font=self.f_lab, fill=DIM)
        tw = d.textlength(value, font=self.f_val)
        d.text((W - 28 - tw, y), value, font=self.f_val, fill=color)

    def _pill(self, d, x: int, y: int, text: str, color) -> int:
        tw = d.textlength(text, font=self.f_pill)
        d.rounded_rectangle((x, y, x + tw + 20, y + 24), radius=12, fill=tuple(int(c * 0.22) for c in color), outline=color)
        d.text((x + 10, y + 3), text, font=self.f_pill, fill=color)
        return int(x + tw + 28)

    def _bar(self, d, y: int, label: str, value: float, lo: float, hi: float, color) -> None:
        d.text((28, y), label, font=self.f_lab, fill=DIM)
        x0, x1 = 120, W - 90
        d.rounded_rectangle((x0, y + 6, x1, y + 14), radius=4, fill=LINE)
        frac = (min(max(value, lo), hi) - lo) / (hi - lo)
        xm = x0 + (x1 - x0) * (90 - lo) / (hi - lo)
        d.line((xm, y + 2, xm, y + 18), fill=DIM, width=1)
        xv = x0 + (x1 - x0) * frac
        d.rounded_rectangle((min(xm, xv), y + 6, max(xm, xv), y + 14), radius=4, fill=color)
        d.ellipse((xv - 6, y + 4, xv + 6, y + 16), fill=color)
        t = f"{value:6.1f}\u00b0"
        d.text((W - 28 - d.textlength(t, font=self.f_val), y), t, font=self.f_val, fill=TXT)

    # ------------------------------------------------------------------ frame
    def render(self, s: Dict[str, Any]) -> np.ndarray:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((18, 14), "RAVAN", font=self.f_title, fill=TXT)
        d.text((18 + d.textlength("RAVAN ", font=self.f_title), 14), "TELEMETRY", font=self.f_title, fill=ACC)
        link = s.get("link", "-")
        self._pill(d, W - 150, 16, f"LINK {link}", OK if link == "READY" else BAD)

        # --- SHOT
        y = 58
        self._card(d, y, y + 132, "SHOT", self.f_sec)
        x = 28
        x = self._pill(d, x, y + 32, "AUTO" if s.get("auto", True) else "MANUAL", OK if s.get("auto", True) else WARN)
        phase = s.get("phase", "-")
        pc = {"AIMING": WARN, "FIRE": BAD, "TARGET STILL": ACC, "LOCKED - READY": OK}.get(phase, DIM)
        if phase.startswith("LOADING"):
            pc = PINK
        if phase.startswith("FIRED"):
            pc = BAD
        if phase.startswith("TOO CLOSE"):
            pc = WARN
        self._pill(d, x, y + 32, phase, pc)
        self._row(d, y + 66, "Shots fired", str(s.get("shots", 0)))
        self._row(d, y + 90, "Trigger", s.get("trigger", "-"), PINK)
        prog = float(s.get("progress", 0.0))
        d.rounded_rectangle((28, y + 116, W - 28, y + 122), radius=3, fill=LINE)
        if prog > 0:
            d.rounded_rectangle((28, y + 116, 28 + (W - 56) * prog, y + 122), radius=3, fill=pc)

        # --- TARGET
        y = 202
        self._card(d, y, y + 196, "TARGET", self.f_sec)
        rng = s.get("range_cm")
        big = f"{rng:.0f}" if rng is not None else "--"
        d.text((28, y + 28), big, font=self.f_big, fill=TXT if rng is not None else DIM)
        d.text((32 + d.textlength(big, font=self.f_big), y + 54), "cm", font=self.f_sec, fill=DIM)
        meth = s.get("range_method", "")
        d.text((W - 28 - d.textlength(meth, font=self.f_lab), y + 50), meth, font=self.f_lab, fill=ACC)
        st = s.get("state", "-")
        self._row(d, y + 96, "Tracker", st, OK if st == "TRACKING" else (WARN if "LOST" in st or "REACQ" in st else DIM))
        conf = s.get("conf")
        self._row(d, y + 120, "Confidence", f"{conf * 100:.0f} %" if conf else "-", OK if conf and conf >= 0.8 else DIM)
        ori = s.get("orientation")
        self._row(d, y + 144, "Orientation", f"{ori:.0f}\u00b0  ({s.get('pose', '-')})" if ori is not None else "-")
        self._row(d, y + 168, "Range: length | width", s.get("range_parts", "-"), DIM)

        # --- BALLISTICS
        y = 410
        self._card(d, y, y + 112, "BALLISTICS", self.f_sec)
        self._row(d, y + 34, "Gravity drop", s.get("drop", "-"))
        self._row(d, y + 58, "Aim offset (impact point)", s.get("aim_offset", "-"), WARN if s.get("phase") == "AIMING" else TXT)
        self._row(d, y + 82, "Target elevation", s.get("elevation", "-"))

        # --- SERVOS
        y = 534
        self._card(d, y, y + 104, "SERVOS", self.f_sec)
        self._bar(d, y + 34, "Pan  X", float(s.get("x", 90.0)), 5.0, 175.0, ACC)
        self._bar(d, y + 64, "Tilt Y1", float(s.get("y1", 90.0)), 25.0, 155.0, PINK)

        # --- SYSTEM
        y = 650
        self._card(d, y, y + 96, "SYSTEM", self.f_sec)
        d.text((28, y + 32), s.get("sys1", ""), font=self.f_mono, fill=TXT)
        d.text((28, y + 54), s.get("sys2", ""), font=self.f_mono, fill=DIM)
        d.text((28, y + 74), s.get("sys3", ""), font=self.f_mono, fill=DIM)
        return np.asarray(img)[:, :, ::-1].copy()          # RGB -> BGR for cv2.imshow
