# The trigger: what it was, what it is now

## What the old code did (documented before redesign)

When a confident Foe's bounding-box centre moved less than 5 px between detections for more than 2 s (the log message said 3 s), a
servo on Raspberry Pi **GPIO 27** swept 10 -> 100 -> 90 -> 45 -> 10 degrees with 1 s per step and then the timer restarted.
Two other historical variants exist (`trig.py`, and a commented-out Arduino "channel 4" double press that rested at 180 deg).
See `docs/AUDIT.md` section 4.

**The code never says what the actuator physically does.** Because of that, and because it was triggered fully automatically,
the redesign treats it as an optional hazard-class output and ships it **disabled**.

## What is implemented (`trigger.py`)

* `TRIGGER_ENABLED = false` by default. Nothing happens, the keys `a`/`f` only print a warning.
* Decision (`TriggerLogic`, runs in the vision loop, never blocks) is separate from action (`TriggerSequencer`, own thread, abortable,
  *always* ends at `TRIGGER_REST_DEG`). The old 5 s `time.sleep` chain that froze tracking is gone.
* **All** of these must hold at the moment of firing:
  enabled, operator **ARMED** (key `a`), state TRACKING with a fresh measurement, confidence >= `CONFIDENCE_THRESHOLD`,
  target within `TRIGGER_CENTER_PX` of the frame centre, serial link healthy, motion enabled, **no Friendly in view**
  (`TRIGGER_INHIBIT_ON_FRIENDLY`), cooldown elapsed.
* `TRIGGER_MODE = "manual"`: the operator presses `f` (a request is consumed when evaluated and never remembered).
  `"auto"`: the original behaviour, i.e. stable (< `TRIGGER_STABLE_PX`) for `TRIGGER_STABLE_S`.
* Disarms automatically on SAFE_IDLE, link loss, motion disabled, target loss, shutdown, and **after every shot**
  (`TRIGGER_REARM_AFTER_FIRE`, single shot; the original repeated every 2 s).
* Bugs of the original fixed: the stability timer used boxes of *other classes* (B7) and was not reset when the target vanished (B8:
  a Foe returning to the same spot after 10 s fired instantly); covered by regression tests in `tests/test_trigger.py`.

## Hardware path

The Raspberry Pi GPIO is gone. The trigger servo would be a **4th servo on the Arduino**, driven by `T,<seq>,<angle>` packets, only if the
firmware is built with `ENABLE_TRIGGER_SERVO 1` (pin 6 is taken from the commented-out original code and is an assumption). The firmware
default is **off**; with it off, `T` packets are answered with `E,TRIG` and nothing moves. The 3-servo wiring PDF therefore does not include it.

## If the trigger actuates anything that could injure a person or damage property

A software "armed" flag is not a safety system. Use an independent hardware interlock (key switch / physical enable / e-stop in the actuator
power path) and test with the actuator disconnected first. This project does not provide, and does not claim, such an interlock.
