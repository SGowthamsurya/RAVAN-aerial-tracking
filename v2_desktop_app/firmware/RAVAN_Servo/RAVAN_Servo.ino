// RAVAN servo controller firmware v2 - three servos (X, Y1, Y2) driven from the PC over USB serial.
//
// Wiring (2026-10-03: this Uno's pin 9 signal path failed, so Y1 moved to pin 10; X is on D6 for the upgraded rig):
//   pin  6 -> X  servo (left/right, pan) original `myServoc` (was pin 10) / legacy command '1'
//   pin 10 -> Y1 servo (vertical #1, LEFT stand from the front)  original `myServos1` (was pin 9) / legacy command '2'
//   pin 11 -> Y2 servo (vertical #2, RIGHT stand from the front) original `myServos2` / legacy command '3'
//   Verified on the bench: Y2 = 180 - Y1 tilts both the same way; Y1 > 90 = down/forward, Y1 < 90 = up.
//   pin  5 -> TRIGGER servo (shoot-down actuator, 2026-10-03). Rests at 90 deg; only moved by explicit T packets.
// Servos must be powered from an EXTERNAL supply with the ground shared with the Arduino (see docs / wiring PDF).
//
// All logic lives in ravan_core.h (testable on a PC). This file only provides millis(), Serial and Servo.
//
// Behaviour:
//  * Servos are pre-positioned to the neutral pose BEFORE attach(), so they do not jump to 90 deg at power-up.
//  * One packet "M,seq,x,y1,y2*CS" updates all three servos together; out-of-range or corrupt packets are rejected whole.
//  * No per-command reply. A status line is sent every TELEMETRY_MS (PC uses it for link health / latency).
//  * Each servo is slew-limited (MAX_SLEW_DEG_PER_S) as a last line of defence; hard angle limits are enforced here too.
//  * Watchdog: no valid frame for WATCHDOG_MS -> stop slewing (hold position) and report it. Nothing is ever detached.
//  * loop() never blocks, no String objects are used.
#include <Servo.h>
#include "ravan_core.h"

// ----------------------------------------------------------------------------- configuration
#define ENABLE_TRIGGER_SERVO 1          // trigger servo fitted on PIN_TRIG (D5)
#define LEGACY_ACK 1                    // 1 = answer old "<ch><deg>\a" commands like the original firmware

static const uint8_t PIN_X = 6;
static const uint8_t PIN_Y1 = 10;
static const uint8_t PIN_Y2 = 11;
static const uint8_t PIN_TRIG = 5;

static const uint32_t BAUD = 115200;
static const uint16_t SERVO_MIN_US = 544;   // same as Servo.write(): 0 deg
static const uint16_t SERVO_MAX_US = 2400;  // same as Servo.write(): 180 deg

// Hard limits in TENTHS of a degree. The PC configuration must stay inside these (it checks the HELLO line).
//   X : original firmware allowed 0..180; narrowed by 5 deg on each side to protect the end stops.
//   Y1/Y2: identical to the original firmware (25..155).
static const ravan::Config CONFIG = {
    /*limits   */ {{50, 1750}, {250, 1550}, {250, 1550}},
    /*neutral  */ {900, 900, 900},          // X=90, Y1=90, Y2=90 (servo mid-travel; the tilt horns were mounted at 90 on the bench; Y2 = 180 - Y1)
    /*trig lim */ {0, 1800},
    /*trig rest*/ 900,                      // 90 deg: servo mid-travel at power-up (the original Pi sweep rested at 10).
                                            // Keep equal to TRIGGER_REST_DEG in config/ravan.toml.
    /*slew     */ 48,                       // 4.8 deg / 20 ms tick = 240 deg/s
    /*tick_ms  */ 20,
    /*watchdog */ 1000,
    /*telemetry*/ 100,
    /*legacy   */ LEGACY_ACK,
    /*trigger  */ ENABLE_TRIGGER_SERVO,
};

// ----------------------------------------------------------------------------- glue
static Servo servos[4];   // GLOBAL on purpose: zero-initialised members make write-before-attach safe

static void writeUs(uint8_t channel, uint16_t us, void *) {
  if (channel < 4) servos[channel].writeMicroseconds(us);
}

static void emitLine(const char *line, void *) { Serial.println(line); }

static ravan::Core core(CONFIG, writeUs, emitLine, nullptr);

void setup() {
  Serial.begin(BAUD);
  const uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 2000) {}     // native-USB boards; never hang forever

  core.begin(millis());
  core.writeAll();                                  // preload neutral pulse widths first...
  servos[ravan::CH_X].attach(PIN_X, SERVO_MIN_US, SERVO_MAX_US);
  servos[ravan::CH_Y1].attach(PIN_Y1, SERVO_MIN_US, SERVO_MAX_US);
  servos[ravan::CH_Y2].attach(PIN_Y2, SERVO_MIN_US, SERVO_MAX_US);
#if ENABLE_TRIGGER_SERVO
  servos[ravan::CH_TRIG].attach(PIN_TRIG, SERVO_MIN_US, SERVO_MAX_US);
#endif
  core.writeAll();                                  // ...and once more after attach
  core.sendHello();
}

void loop() {
  while (Serial.available() > 0) {
    core.feed((uint8_t)Serial.read(), millis());
  }
  core.tick(millis());
}
