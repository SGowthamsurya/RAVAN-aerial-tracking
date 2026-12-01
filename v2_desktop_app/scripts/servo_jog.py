"""Servo calibration jog tool. MOVES REAL SERVOS - run it yourself, with the mechanism clear and an eye on it.

    python scripts/servo_jog.py            # real Arduino on SERIAL_PORT
    python scripts/servo_jog.py --mock     # rehearse with the mock Arduino (nothing moves)

What it is for: confirm which servo is which axis, the direction of motion (SERVO_X_DIRECTION / SERVO_Y_DIRECTION), the real end stops
and that Y1/Y2 stay mirrored. Safety: asks for a typed confirmation, every move is slow (<= 25 deg/s), one servo at a time, steps of
at most 5 deg, always clamped to the configured limits, Space/q returns to the neutral pose slowly, nothing else is ever sent.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import msvcrt
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from config import load_config
from controller import ServoAngles
from servo_controller import SerialSetupError, ServoController

MAX_SPEED = 25.0          # deg/s
STEPS = [0.5, 1.0, 2.0, 5.0]

HELP = """
keys:  1 / 2 / 3  select servo  X (pin 6) / Y1 (pin 10) / Y2 (pin 11)
       d or ->    increase the selected angle by one step       a or <-   decrease it
       [ / ]      smaller / larger step (0.5 1 2 5 deg)
       c          move ALL servos slowly back to the neutral pose
       q          neutral pose, then quit
What to look for:
  X  : press 'd' (angle UP). If the camera turns LEFT keep SERVO_X_DIRECTION = -1 (default). If it turns RIGHT set it to 1.
  Y1 : press 'd' (angle UP). If the camera tilts DOWN keep SERVO_Y_DIRECTION = 1 (default). If it tilts UP set it to -1.
  Y2 : must move the OPPOSITE way to Y1 (mirrored). If both servos push the same way they fight: fix SERVO_Y2_INVERT.
  Note the angle at which each servo reaches a mechanical stop and set SERVO_*_MIN / MAX a few degrees inside it.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    factory = None
    if args.mock:
        from mock_arduino import MockSerialPort
        cfg = dataclasses.replace(cfg, serial_port="MOCK")
        factory = lambda n, b: MockSerialPort()
    else:
        print("This will MOVE the real servos (Opening the port also resets the Arduino -> neutral pose).")
        if input("Mechanism clear, supply connected, you are watching it? Type YES to continue: ").strip() != "YES":
            print("aborted")
            return 1
    sc = ServoController(cfg, port_factory=factory)
    sc.start()
    try:
        sc.wait_ready(cfg.serial_handshake_timeout_s + 4)
    except SerialSetupError as exc:
        print("ERROR:", exc)
        sc.stop()
        return 5
    time.sleep(0.4)
    st = sc.stats().last_status
    cur = [st.x / 10, st.y1 / 10, st.y2 / 10] if st else [cfg.servo_x_center, cfg.servo_y1_center, cfg.servo_y2_center]
    lim = [(cfg.servo_x_min, cfg.servo_x_max), (cfg.servo_y1_min, cfg.servo_y1_max), (cfg.servo_y2_min, cfg.servo_y2_max)]
    neutral = [cfg.servo_x_center, cfg.servo_y1_center, cfg.servo_y2_center]
    names = ["X (pin 6)", "Y1 (pin 10)", "Y2 (pin 11)"]
    sel, step_i = 0, 1
    sc.set_motion_enabled(True)
    print(HELP)

    def goto(target):
        """Slow, speed-limited move of all three servos to `target` (clamped)."""
        tgt = [min(max(t, lo), hi) for t, (lo, hi) in zip(target, lim)]
        last = time.perf_counter()
        while any(abs(t - c) > 0.05 for t, c in zip(tgt, cur)):
            now = time.perf_counter()
            dt, last = now - last, now
            for i in range(3):
                d = tgt[i] - cur[i]
                cur[i] += math.copysign(min(abs(d), MAX_SPEED * dt), d)
            sc.publish(ServoAngles(*cur))
            time.sleep(0.02)
        for i in range(3):
            cur[i] = tgt[i]
        sc.publish(ServoAngles(*cur))

    try:
        while True:
            print(f"\r selected {names[sel]:11s} step {STEPS[step_i]:3.1f} deg | X {cur[0]:6.1f}  Y1 {cur[1]:6.1f}  Y2 {cur[2]:6.1f}   ", end="", flush=True)
            if not sc.healthy:
                print("\nlink unhealthy - stopping")
                break
            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                ch = {"M": "d", "K": "a"}.get(msvcrt.getwch(), "")
            ch = ch.lower()
            if ch in "123":
                sel = int(ch) - 1
            elif ch in ("d", "a"):
                t = list(cur)
                t[sel] += STEPS[step_i] * (1 if ch == "d" else -1)
                goto(t)
            elif ch == "[":
                step_i = max(0, step_i - 1)
            elif ch == "]":
                step_i = min(len(STEPS) - 1, step_i + 1)
            elif ch == "c":
                goto(neutral)
            elif ch in ("q", "\x1b", " "):
                break
    except KeyboardInterrupt:
        pass
    finally:
        print("\nreturning to the neutral pose...")
        try:
            goto(neutral)
            time.sleep(0.3)
        finally:
            sc.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
