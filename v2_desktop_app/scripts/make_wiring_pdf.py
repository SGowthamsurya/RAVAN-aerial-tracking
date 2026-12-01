"""Generates docs/RAVAN_3_Servo_Arduino_Wiring.pdf (vector wiring diagram + wrapped tables). Requires reportlab (requirements-dev.txt).

    python scripts/make_wiring_pdf.py

The pin / servo mapping below is taken from the AUDIT of the original `Servo control.ino` (docs/AUDIT.md), not assumed.
Anything that depends on the actual servo model is labelled [SERVO MODEL]: the servo models are not recorded anywhere in the project.
All running text uses reportlab Paragraphs/Tables, so it wraps instead of overflowing.
"""
from __future__ import annotations

import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "RAVAN_3_Servo_Arduino_Wiring.pdf")
W, H = landscape(A4)            # 841.9 x 595.3 pt
BAR = 46                        # title bar height

NAVY = colors.HexColor("#1f2a44")
GREY = colors.HexColor("#5b6472")
LIGHT = colors.HexColor("#eef1f6")
RED = colors.HexColor("#c0392b")
ORANGE = colors.HexColor("#e67e22")
BROWN = colors.HexColor("#6d4c41")
GREEN = colors.HexColor("#2e7d32")
WARN_BG = colors.HexColor("#fdecea")
NOTE_BG = colors.HexColor("#fff7e0")

# ---- verified against the original Servo control.ino ------------------------------------------------------------------
SERVOS = [
    dict(key="X", role="X (left / right)", pin="D10", var="myServoc", cmd="1", ch="0", limits="10-170", fwl="5-175", neutral="100"),
    dict(key="Y1", role="Y1 (vertical #1)", pin="D9", var="myServos1", cmd="2", ch="1", limits="25-155", fwl="25-155", neutral="80"),
    dict(key="Y2", role="Y2 (vertical #2)", pin="D11", var="myServos2", cmd="3", ch="2", limits="25-155", fwl="25-155", neutral="100 (= 180 - Y1)"),
]

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.4, leading=11.2, textColor=NAVY)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.8, leading=9.8)
CELLH = ParagraphStyle("cellh", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.2)
WARN = ParagraphStyle("warn", parent=BODY, fontSize=7.9, leading=10.4, textColor=colors.HexColor("#5a1d17"))
WARNH = ParagraphStyle("warnh", parent=WARN, fontName="Helvetica-Bold", fontSize=9.6, leading=12, textColor=RED)


def P(t: str, st: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(t, st)


def bullets(items, st=BUL):
    return [Paragraph(t, st, bulletText="•") for t in items]


# ====================================================================================== drawing helpers
def header(c: canvas.Canvas, title: str, page: int) -> None:
    c.setFillColor(NAVY)
    c.rect(0, H - BAR, W, BAR, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(28, H - 30, title)
    c.setFont("Helvetica", 9)
    c.drawRightString(W - 28, H - 28, f"RAVAN PC  |  page {page}/3")
    c.setFillColor(GREY)
    c.setFont("Helvetica", 7.2)
    c.drawString(28, 16, "Mapping verified against the original 'Servo control.ino'. Items marked [SERVO MODEL] depend on hardware not recorded in the project.")


def box(c, x, y, w, h, fill=LIGHT, stroke=NAVY, r=6, lw=1.2):
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(lw)
    c.roundRect(x, y, w, h, r, stroke=1, fill=1)


def text(c, x, y, s, size=9, bold=False, color=NAVY, align="l"):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[align](x, y, s)


def poly(c, pts, color, lw=2.2, dash=None, hops=(), hop_r=4.0):
    """Polyline; where a HORIZONTAL segment passes an x in ``hops`` it jumps over it with a small arc (crossing, no connection)."""
    c.setStrokeColor(color)
    c.setLineWidth(lw)
    c.setDash(*dash) if dash else c.setDash()
    p = c.beginPath()
    p.moveTo(*pts[0])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 == y1 and hops:
            lo, hi = sorted((x0, x1))
            xs = sorted((h for h in hops if lo + hop_r < h < hi - hop_r), reverse=(x1 < x0))
            for hx in xs:
                p.lineTo(hx - hop_r if x1 > x0 else hx + hop_r, y0)
                p.curveTo(hx - hop_r if x1 > x0 else hx + hop_r, y0 + 2 * hop_r, hx + hop_r if x1 > x0 else hx - hop_r, y0 + 2 * hop_r,
                          hx + hop_r if x1 > x0 else hx - hop_r, y0)
        p.lineTo(x1, y1)
    c.drawPath(p, stroke=1, fill=0)
    c.setDash()


def dot(c, x, y, color, r=3.2):
    c.setFillColor(color)
    c.circle(x, y, r, stroke=0, fill=1)


# ====================================================================================== page 1: the wiring diagram
def draw_diagram(c: canvas.Canvas, doc) -> None:
    header(c, "RAVAN - 3-servo Arduino wiring", 1)

    # ---- PC and USB
    box(c, 28, 462, 112, 70)
    text(c, 84, 513, "Windows PC", 9.5, True, align="c")
    text(c, 84, 500, "RTX GPU + USB camera", 7.5, False, GREY, "c")
    text(c, 84, 489, "python main.py", 7.5, False, GREY, "c")
    poly(c, [(140, 497), (196, 497)], NAVY, 2.8)
    text(c, 168, 503, "USB", 8, True, align="c")
    text(c, 168, 484, "115200 baud", 7, False, GREY, "c")

    # ---- Arduino
    ax, ay, aw, ah = 196, 280, 176, 252
    box(c, ax, ay, aw, ah, fill=colors.HexColor("#dfe9f7"))
    text(c, ax + aw / 2, ay + ah - 20, "Arduino (Uno / Nano class)", 10, True, align="c")
    text(c, ax + aw / 2, ay + ah - 33, "firmware/RAVAN_Servo", 7.5, False, GREY, "c")
    text(c, ax + aw / 2, ay + ah - 44, "board model is an ASSUMPTION", 7, False, RED, "c")
    right = ax + aw
    pin_y = {"D10": 468, "D9": 418, "D11": 368, "GND": 300}
    for name, py in pin_y.items():
        c.setFillColor(NAVY)
        c.rect(right - 4, py - 5, 8, 10, stroke=0, fill=1)
        text(c, right - 10, py - 3, name if name == "GND" else f"pin {name}", 9, True, align="r")
    text(c, ax + 10, ay + 12, "5 V pin: NOT used for the servos", 7.5, True, RED)

    # ---- layout constants shared by the wires
    sx, sw, sh = 590, 225, 72
    tops = {"X": 532, "Y1": 452, "Y2": 372}
    sig_y = {k: t - 18 for k, t in tops.items()}
    vp_y = {k: t - 34 for k, t in tops.items()}
    gn_y = {k: t - 50 for k, t in tops.items()}
    bus_gnd, bus_vp = 478, 512
    sup_top = 234
    jog_x = {"D10": 420, "D9": 432, "D11": 444}
    pin_of = {"X": "D10", "Y1": "D9", "Y2": "D11"}

    # ---- servos + their three wires
    for s in SERVOS:
        k = s["key"]
        top = tops[k]
        box(c, sx, top - sh, sw, sh, fill=colors.white)
        text(c, sx + 10, top - 16, f"Servo {s['role']}", 9.5, True)
        text(c, sx + 10, top - 29, f"Arduino {s['pin']}  |  orig. `{s['var']}`  |  legacy cmd {s['cmd']}", 7.4, False, GREY)
        text(c, sx + 10, top - 42, f"PC limits {s['limits']} deg  (firmware {s['fwl']})", 7.2, False, GREY)
        text(c, sx + 10, top - 54, f"neutral {s['neutral']} deg", 7.2, False, GREY)
        # signal: Arduino pin -> servo, hopping over the power buses (a crossing, NOT a connection)
        py = pin_y[pin_of[k]]
        # hop only over a bus that really exists at this height (the buses start at the X servo's V+/GND leads)
        crossed = tuple(bx for bx, top_y in ((bus_gnd, gn_y["X"]), (bus_vp, vp_y["X"])) if sig_y[k] < top_y)
        poly(c, [(right + 4, py), (jog_x[pin_of[k]], py), (jog_x[pin_of[k]], sig_y[k]), (sx, sig_y[k])], ORANGE, 2.2, hops=crossed)
        poly(c, [(bus_vp, vp_y[k]), (sx, vp_y[k])], RED, 2.2)
        poly(c, [(bus_gnd, gn_y[k]), (sx, gn_y[k])], BROWN, 2.2, hops=(bus_vp,))
        text(c, sx - 5, sig_y[k] + 3, "signal", 6.5, False, ORANGE, "r")
        text(c, sx - 5, vp_y[k] + 3, "V+", 6.5, False, RED, "r")
        text(c, sx - 5, gn_y[k] + 3, "GND", 6.5, False, BROWN, "r")
        dot(c, bus_vp, vp_y[k], RED)
        dot(c, bus_gnd, gn_y[k], BROWN)

    # ---- buses down to the external supply
    poly(c, [(bus_vp, vp_y["X"]), (bus_vp, sup_top)], RED, 2.8)
    poly(c, [(bus_gnd, gn_y["X"]), (bus_gnd, sup_top)], BROWN, 2.8)
    text(c, bus_gnd - 6, gn_y["X"] - 1, "GND bus", 7, True, BROWN, "r")
    text(c, bus_vp + 6, vp_y["X"] + 6, "V+ bus", 7, True, RED)

    # ---- bulk capacitor drawn BETWEEN the rails (electrolytic: + plate to V+)
    cy = 268
    poly(c, [(bus_gnd, cy), (489, cy)], NAVY, 1.6)
    poly(c, [(501, cy), (bus_vp, cy)], NAVY, 1.6)
    c.setStrokeColor(NAVY)
    c.setLineWidth(1.8)
    c.line(489, cy - 8, 489, cy + 8)                       # - plate
    c.line(501, cy - 8, 501, cy + 8)                       # + plate
    dot(c, bus_gnd, cy, BROWN)
    dot(c, bus_vp, cy, RED)
    text(c, 496, cy + 13, "+", 8, True, RED, "c")
    text(c, bus_vp + 12, cy + 2, "bulk capacitor 470-1000 uF, rated >= 2x supply V", 7.4, True)
    text(c, bus_vp + 12, cy - 8, "[SERVO MODEL]  mount close to the servos, observe polarity", 6.9, False, RED)

    # ---- external supply
    bx, by, bw, bh = 440, 170, 300, sup_top - 170
    box(c, bx, by, bw, bh, fill=colors.HexColor("#e8f5e9"), stroke=GREEN)
    for tx, lab, col in ((bus_gnd, "-", BROWN), (bus_vp, "+", RED)):
        c.setFillColor(col)
        c.rect(tx - 5, sup_top - 5, 10, 10, stroke=0, fill=1)
        text(c, tx, sup_top - 19, lab, 11, True, col, "c")
    text(c, bx + bw / 2 + 28, by + bh - 17, "EXTERNAL servo power supply", 9.5, True, GREEN, "c")
    text(c, bx + bw / 2 + 28, by + bh - 30, "voltage per servo datasheet (often 4.8-6 V)  [SERVO MODEL]", 7.3, False, GREY, "c")
    text(c, bx + bw / 2 + 28, by + bh - 41, "current: size for 3 x STALL current, not idle  [SERVO MODEL]", 7.3, False, GREY, "c")

    # ---- common ground: Arduino GND -> the GND bus
    gy = pin_y["GND"]
    poly(c, [(right + 4, gy), (bus_gnd, gy)], colors.black, 3.0, dash=(7, 3))          # only up to the junction: the bus stays brown
    dot(c, bus_gnd, gy, colors.black, 4)
    text(c, bus_gnd - 8, gy + 14, "COMMON GROUND", 8, True, colors.black, "r")
    text(c, bus_gnd - 8, gy + 5, "(required)", 7.2, False, colors.black, "r")

    # ---- legend
    lx, ly = 28, 410
    text(c, lx, ly + 18, "Legend", 9, True)
    for i, (col, lab, dash) in enumerate(((ORANGE, "signal (Arduino pin -> servo)", None), (RED, "servo V+ (external supply +)", None),
                                         (BROWN, "servo GND (external supply -)", None), (colors.black, "common ground Arduino <-> supply", (6, 3)))):
        yy = ly - i * 14
        poly(c, [(lx, yy), (lx + 30, yy)], col, 2.6, dash=dash)
        text(c, lx + 38, yy - 3, lab, 7.4, False, NAVY)
    text(c, lx, ly - 66, "A small arc = wires cross WITHOUT connecting.", 7.2, False, GREY)
    text(c, lx, ly - 77, "A dot = connected.", 7.2, False, GREY)

    # ---- warning box (background; the text is a wrapping Frame in the story)
    box(c, 28, 52, 398, 126, fill=WARN_BG, stroke=RED)


def page1_story():
    return [
        P("WARNING - do not power the servos from the Arduino", WARNH),
        P("Three servos can draw amps when they start, stall or hit an end stop. The Arduino 5 V pin is a small regulator (or just the USB "
          "port) and is not designed for that: brown-outs reset the Arduino mid-motion and can damage the regulator or the PC USB port.", WARN),
        Spacer(1, 3),
        P("Use a separate supply for the servos and join its ground to the Arduino GND (the dashed black wire). Without the shared ground the "
          "signal wires have no reference and the servos jitter or run away.", WARN),
        Spacer(1, 3),
        P("Never connect the supply V+ to any Arduino pin. Power the servos only AFTER verifying polarity.", WARN),
    ]


# ====================================================================================== pages 2 and 3
def pin_table():
    head = ["Servo role", "Arduino pin", "Servo signal wire", "Servo V+", "Servo GND", "Original variable", "Legacy cmd", "FW channel",
            "PC limits (deg)", "Firmware limits (deg)", "Neutral (deg)"]
    rows = [[P(h, CELLH) for h in head]]
    for s in SERVOS:
        rows.append([P(f"<b>{s['role']}</b>", CELL), P(f"<b>{s['pin']}</b>", CELL), P("orange / yellow / white", CELL), P("red → ext. supply +", CELL),
                     P("brown / black → ext. supply −", CELL), P(s["var"], CELL), P(s["cmd"], CELL), P(s["ch"], CELL),
                     P(s["limits"], CELL), P(s["fwl"], CELL), P(s["neutral"], CELL)])
    t = Table(rows, colWidths=[80, 52, 84, 96, 108, 66, 44, 44, 52, 62, 72], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, colors.white]),
                           ("GRID", (0, 0), (-1, -1), 0.4, GREY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def verified_box():
    inner = [P("<b>Which servo is which axis?</b> (verified vs. assumed)", ParagraphStyle("vh", parent=BODY, textColor=ORANGE, fontSize=9.4))]
    inner += bullets([
        "<b>VERIFIED</b> from the code: command 1 → <font name='Courier'>myServoc</font> → pin 10; command 2 → "
        "<font name='Courier'>myServos1</font> → pin 9; command 3 → <font name='Courier'>myServos2</font> → pin 11.",
        "<b>VERIFIED</b>: the Python code drove command 1 from the HORIZONTAL image error, command 2 from the vertical error and command 3 = 180 − command 2 (mirror).",
        "<b>ASSUMED</b>: that pin 10 is physically the pan servo and pin 9 / 11 the two tilt servos. Confirm with the jog test (README, \"Servo calibration\") before enabling tracking.",
        "Y1 and Y2 are a mirrored pair: Y2 = 180 − Y1 (neutral 80 / 100). Keep them mechanically opposed; never drive them independently.",
    ], SMALL)
    t = Table([[inner]], colWidths=[W - 56])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NOTE_BG), ("BOX", (0, 0), (-1, -1), 1, ORANGE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def page2_story():
    s = [P("Pin / servo mapping (verified from the original Arduino code)", H2), pin_table(), Spacer(1, 4),
         P("Wire colours differ between servo brands (Futaba / Hitec / JR / Tower Pro): check the datasheet. The signal wire is the odd one out; V+ is almost always red. "
           "[SERVO MODEL]", SMALL),
         P("Pins 9, 10 and 11 are the three pins used by the original sketch (all on timer 1 of the Servo library; pins 9/10 lose analogWrite(), irrelevant here). "
           "The optional 4th (trigger) servo on pin 6 is <b>not</b> part of this 3-servo wiring and is disabled in the firmware.", SMALL),
         Spacer(1, 6), verified_box(), Spacer(1, 4), P("Power notes", H2)]
    s += bullets([
        "<b>Servo supply:</b> separate from the Arduino. Voltage per the servo datasheet (commonly 4.8–6 V; some servos are 7.4 V). [SERVO MODEL]",
        "<b>Current:</b> size the supply for the sum of the <i>stall</i> currents (often 0.5–2.5 A per standard-size servo), with margin. [SERVO MODEL]",
        "<b>Common ground:</b> Arduino GND, supply GND and all three servo GND wires meet at one point (star), as drawn.",
        "<b>Bulk capacitor</b> across the servo supply, close to the servos, to absorb start-up current spikes: a few hundred to ~1000 µF, voltage rating at "
        "least twice the supply voltage, observe polarity. A fuse or current limit on the supply is recommended. [SERVO MODEL]",
        "The Arduino stays powered by USB from the PC. Do <b>not</b> also feed the servo supply into the Arduino 5V pin or VIN.",
        "Use short, thick wires for V+ and GND to the servos; thin signal wires are fine.",
        "<b>Power-up order:</b> USB first, then the servo supply. Opening the serial port resets the Arduino, which moves the servos to the neutral pose "
        "(X 100°, Y1 80°, Y2 100°), so keep the mechanism clear.",
    ])
    return s


def page3_story():
    s = [P("Before the first power-up", H2)]
    s += bullets([
        "Remove horns, linkages and the camera payload from the servos for the first test.",
        "Double-check the polarity of the supply and of the capacitor; verify the common ground with a multimeter (continuity).",
        "Flash <font name='Courier'>firmware/RAVAN_Servo</font> (Arduino IDE, board = your model, library \"Servo\"). The old <font name='Courier'>Servo control.ino</font> "
        "is <b>not</b> compatible with the new PC program: the PC refuses to start without the RAVAN handshake.",
        "Run <font name='Courier'>python main.py --serial-ping</font>: measures the USB round-trip time and cannot move any servo (ping packets only).",
    ])
    s.append(P("Mechanical limits", H2))
    s += bullets([
        "PC limits (<font name='Courier'>config/ravan.toml</font>) default to X 10–170, Y1 25–155, Y2 25–155°. The firmware enforces X 5–175, Y1/Y2 25–155° as a "
        "second layer, and the PC refuses to start if its limits are not inside the firmware's. Narrow them to what <b>your</b> mechanism allows; never leave a servo pushing against an end stop.",
        "The two vertical servos are limited <b>together</b>: tilt is restricted to the range where both are inside their own limits.",
    ])
    s.append(P("Servo calibration", H2))
    s += bullets([
        "Use <font name='Courier'>python scripts/servo_jog.py</font>: small, slow, bounded moves, one servo at a time, with a typed confirmation.",
        "Confirm which servo is X / Y1 / Y2, the direction of motion (<font name='Courier'>SERVO_X_DIRECTION</font>, <font name='Courier'>SERVO_Y_DIRECTION</font>), the real end stops, "
        "and that Y1/Y2 stay mirrored without fighting each other (<font name='Courier'>SERVO_Y2_INVERT</font> / <font name='Courier'>SERVO_Y2_OFFSET_DEG</font>).",
    ])
    s.append(P("Runtime safety built into the software", H2))
    s += bullets([
        "Servo motion is <b>off</b> at start: press <b>e</b> in the window to enable it; pressing <b>e</b> again stops it immediately.",
        "Every angle is clamped three times (controller, serial layer, firmware). Corrupt or out-of-range packets are rejected whole.",
        "Camera lost, serial lost, GPU error, invalid value or any exception → SAFE_IDLE: no new motion commands, and the firmware is told to hold.",
        "Firmware watchdog: no valid packet for 1 s → stops moving and reports it. Servos are never detached, so a payload cannot drop.",
        "Shutdown (Ctrl+C / q / error): tracking stops, the servos ramp to neutral on a normal exit, the port is closed and no thread keeps sending. After a fault the "
        "position is held instead (<font name='Courier'>PARK_ON_FAULT=false</font>).",
    ])
    s.append(P("Not covered", H2))
    s += bullets([
        "This document cannot know your servo models, supply, wiring lengths or mechanics. Values marked <b>[SERVO MODEL]</b> must come from the datasheets of the servos you actually use.",
        "Software cannot replace a hardware cut-off. If a mechanism could hurt someone, add a physical power switch / e-stop in the servo supply line.",
    ])
    return s


def build() -> str:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc = BaseDocTemplate(OUT, pagesize=(W, H), title="RAVAN 3-servo Arduino wiring", author="RAVAN PC")
    text_frame = Frame(28, 34, W - 56, H - BAR - 34 - 14, id="text", leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0)
    warn_frame = Frame(36, 56, 382, 118, id="warn", leftPadding=2, rightPadding=2, topPadding=2, bottomPadding=2)

    def page2(c: canvas.Canvas, d) -> None:
        header(c, "Pin table, wire colours and power", 2)

    def page3(c: canvas.Canvas, d) -> None:
        header(c, "Safety notes and first power-up", 3)

    doc.addPageTemplates([
        PageTemplate(id="diagram", frames=[warn_frame], onPage=draw_diagram),
        PageTemplate(id="text2", frames=[text_frame], onPage=page2),
        PageTemplate(id="text3", frames=[text_frame], onPage=page3),
    ])
    story = page1_story() + [NextPageTemplate("text2"), PageBreak()] + page2_story() + [NextPageTemplate("text3"), PageBreak()] + page3_story()
    doc.build(story)
    return OUT


if __name__ == "__main__":
    print("written", build())
    sys.exit(0)
