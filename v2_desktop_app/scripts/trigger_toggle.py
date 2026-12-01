"""Trigger servo (D5) toggle: starts at 90 deg; ENTER jumps straight to 40 deg, ENTER again jumps straight back to 90 deg.

    E:\\RAVAN\\RAVAN_PC\\.venv\\Scripts\\python.exe scripts\\trigger_toggle.py

keys:  ENTER    toggle 90 <-> 40 deg (one direct move, no small steps)
       q / Esc  back to 90 deg, then quit
Only the trigger servo is moved. Opening the port resets the Arduino (all servos -> 90).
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

HOME_DEG = 90.0
FIRE_DEG = 40.0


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
    angle = HOME_DEG
    sc.send_trigger(angle)
    print("ENTER = toggle 90 <-> 40 deg    q / Esc = quit")
    print(f"trigger angle: {angle:.0f} deg", flush=True)
    try:
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.01)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):                       # ignore arrow / function keys
                msvcrt.getwch()
                continue
            if ch in ("\r", "\n"):
                angle = FIRE_DEG if angle == HOME_DEG else HOME_DEG
                ok = sc.send_trigger(angle)
                print(f"trigger angle: {angle:.0f} deg{'' if ok else '   NOT SENT (link not ready)'}", flush=True)
            elif ch.lower() == "q" or ch == "\x1b":
                break
    finally:
        sc.send_trigger(HOME_DEG)
        time.sleep(0.4)
        print(f"trigger back to {HOME_DEG:.0f} deg - bye", flush=True)
        sc.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
