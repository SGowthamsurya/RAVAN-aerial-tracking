"""Trigger servo (D5) jog: Right arrow = angle up, Left arrow = angle down, the angle is printed after every key.

    E:\\RAVAN\\RAVAN_PC\\.venv\\Scripts\\python.exe scripts\\trigger_jog.py

keys:  ->  angle + step        <-  angle - step        [ / ]  smaller / larger step (1 2 5 10 deg)
       c   back to the rest angle (TRIGGER_REST_DEG)    q / Esc  rest angle, then quit
Only the trigger servo is moved; the pan / tilt servos are not commanded. Opening the port resets the Arduino (all servos -> 90).
"""
from __future__ import annotations

import msvcrt
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import load_config  # noqa: E402
from servo_controller import SerialSetupError, ServoController  # noqa: E402

STEPS = [1.0, 2.0, 5.0, 10.0]
LO, HI = 0.0, 180.0                     # firmware trigger limits (0..180 deg)


def main() -> int:
    cfg = load_config()
    sc = ServoController(cfg)
    sc.start()
    try:
        if not sc.wait_ready(cfg.serial_handshake_timeout_s + 4):
            print("ERROR: Arduino handshake timed out")
            return 5
    except SerialSetupError as exc:
        print("ERROR:", exc)
        return 5
    if not (sc.firmware and sc.firmware.trigger_enabled):
        print("ERROR: the firmware has no trigger channel (flash firmware/RAVAN_Servo with ENABLE_TRIGGER_SERVO 1)")
        sc.stop()
        return 6
    rest = cfg.trigger_rest_deg
    angle, step_i = rest, 2
    sc.send_trigger(angle)
    print(__doc__.split("\n\n")[1])
    print(f"trigger angle: {angle:5.1f} deg   (step {STEPS[step_i]:g})", flush=True)
    try:
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.01)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):                          # arrow keys arrive as a 2-character sequence
                ch = {"M": "right", "K": "left"}.get(msvcrt.getwch(), "")
            if ch == "right":
                angle = min(HI, angle + STEPS[step_i])
            elif ch == "left":
                angle = max(LO, angle - STEPS[step_i])
            elif ch == "[":
                step_i = max(0, step_i - 1)
            elif ch == "]":
                step_i = min(len(STEPS) - 1, step_i + 1)
            elif ch.lower() == "c":
                angle = rest
            elif ch.lower() == "q" or ch == "\x1b":
                break
            else:
                continue
            ok = sc.send_trigger(angle)
            print(f"trigger angle: {angle:5.1f} deg   (step {STEPS[step_i]:g}){'' if ok else '   NOT SENT (link not ready)'}", flush=True)
    finally:
        sc.send_trigger(rest)
        time.sleep(0.4)
        print(f"trigger back to rest {rest:.1f} deg - bye", flush=True)
        sc.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
