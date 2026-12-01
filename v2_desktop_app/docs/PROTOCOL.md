# PC <-> Arduino serial protocol (v2)

115200 baud, 8N1, ASCII lines. Implemented in `protocol.py` (PC) and `firmware/RAVAN_Servo/ravan_core.h` (Arduino); the two are
cross-checked by `tests/test_firmware_host.py`, which compiles the real firmware logic with g++ and replays identical byte streams
(including random fuzz) through both implementations.

## Why it changed

The original protocol was `1<deg>\a`, `2<deg>\a`, `3<deg>\a`: one command per servo, each answered by a text reply that the PC *waited for*
(`while ser.in_waiting<=0: sleep(0.01)`, no timeout). Three blocking round trips per frame, the three servos updated at three different
instants, junk parsed as angle 0 (`"1abc"` moved the X servo to 0 deg), a lost reply hung the program forever.

| | v1 (legacy) | v2 |
|---|---|---|
| servos per packet | 1 | **3 (synchronised)** |
| PC waits for a reply | **yes, every command** | **never** |
| corruption protection | none (`toInt()` of garbage = 0) | XOR checksum, strict parser, whole-packet reject |
| angle resolution | 1 deg (`Servo.write(int)`) | 0.1 deg (`writeMicroseconds`) |
| bytes per update | ~3 x 5 + 3 x ~10 reply | ~26 out, replies only at 10 Hz |
| `String` objects on the AVR | yes (heap fragmentation) | none |

Legacy commands are still accepted by the new firmware (with the old reply) so the old PC script can still drive it, but with
strict parsing: junk is rejected, not read as 0.

## Framing

```
<payload>*<CS>\n         CS = XOR of all payload bytes, two upper-case hex digits. Terminators accepted: \n \r \a.
```

## PC -> Arduino

| Payload | Meaning |
|---|---|
| `M,<seq>,<x>,<y1>,<y2>` | motion target, **tenths of a degree** (0..1800), seq 0..65535. All three or nothing. |
| `P,<seq>` | ping: answered with `R`, never moves anything (used for keep-alive and latency measurement) |
| `H` | hello request |
| `K` | hold: stop slewing now (target := current position) |
| `T,<seq>,<a>` | optional trigger-servo target (only if the firmware was built with `ENABLE_TRIGGER_SERVO 1`) |

Example: `M,42,1000,800,1000*5C` = X 100.0 deg, Y1 80.0 deg, Y2 100.0 deg. (`protocol.encode_motion(42, 100.0, 80.0, 100.0)`.)

## Arduino -> PC

| Line | Meaning |
|---|---|
| `HELLO,RAVAN,2,<fw>,<xmin>,<xmax>,<y1min>,<y1max>,<y2min>,<y2max>,<trigger>*CS` | sent at boot and on `H`. The PC refuses to start if its configured limits are not inside these. |
| `S,<seq>,<x>,<y1>,<y2>,<rx>,<rej>,<wd>,<ms>*CS` | status every 100 ms: last applied seq, *current* positions, counters, watchdog flag |
| `R,<seq>,<ms>*CS` | pong |
| `E,<code>*CS` | `CS` checksum, `RANGE` out of limits, `PARSE`, `OVF` line too long, `UNK`, `TRIG`. Rate-limited to 10/s. |

None of these is ever *waited for*: the PC's serial thread parses them as they arrive; a late or missing status only changes the
link-health flag.

## Firmware behaviour

* All servos are pre-positioned to the neutral pose **before** `attach()` (no jump to 90 deg at power-up).
* Out-of-range or corrupt packet: rejected as a whole, nothing moves, counter + error report.
* Each servo is slew-limited to 240 deg/s as a last line of defence (the PC controller stays well below).
* Hard limits live in the firmware too: X 5-175, Y1 25-155, Y2 25-155 deg (the PC defaults are inside these).
* Watchdog: no valid frame for 1 s -> stop slewing, flag `wd=1`. The servos are never detached; position is held.
* `loop()` never blocks; no dynamic memory.

## Sending rate

At most one `M` packet every `MIN_COMMAND_INTERVAL_S` (default 20 ms = the 50 Hz servo frame), always the newest target
("latest command wins"; stale ones are discarded, never queued). 50 packets/s x 26 bytes = 1.3 kB/s of the 11.5 kB/s link.
A ping is sent every 0.5 s (and as keep-alive whenever idle) so the firmware watchdog and the PC link-health logic always have data.
