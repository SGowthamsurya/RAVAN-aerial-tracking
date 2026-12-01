// RAVAN bench test for the two mirrored vertical servos (Y1, Y2). NOT the production firmware.
//
// Wiring (NOTE: Y1 differs from firmware/RAVAN_Servo, which still uses pin 9 for Y1 and pin 10 for X):
//   pin 10 -> Y1 servo (LEFT stand, viewed from the front)  [moved off pin 9: its signal path failed on the bench]
//   pin 11 -> Y2 servo (RIGHT stand, viewed from the front)
//
// On power-up both servos go to 90 deg and stay there until a command arrives (115200 baud, newline-terminated):
//   C        centre: Y1=90, Y2=90
//   M<a>     mirrored move: Y1=a, Y2=180-a           (M110 -> Y1=110, Y2=70)
//   P<a>,<b> raw move, each servo set independently (P110,110 -> both 110)
//   ?        report current angles
// All angles are clamped to 25..155 (the production Y1/Y2 limits) and moved slowly (1 deg every 15 ms).

#include <Servo.h>

static const uint8_t PIN_Y1 = 10;
static const uint8_t PIN_Y2 = 11;
static const int LIMIT_LO = 25;
static const int LIMIT_HI = 155;
static const uint8_t STEP_MS = 15;

static Servo y1Servo;
static Servo y2Servo;
static int cur1 = 90, cur2 = 90;
static int tgt1 = 90, tgt2 = 90;

static int clampAngle(int a) { return a < LIMIT_LO ? LIMIT_LO : (a > LIMIT_HI ? LIMIT_HI : a); }

static void report(const char *tag) {
  Serial.print(tag);
  Serial.print(" Y1=");
  Serial.print(cur1);
  Serial.print(" Y2=");
  Serial.println(cur2);
}

static void setTarget(int a, int b) {
  tgt1 = clampAngle(a);
  tgt2 = clampAngle(b);
  Serial.print("MOVING to Y1=");
  Serial.print(tgt1);
  Serial.print(" Y2=");
  Serial.println(tgt2);
}

static void handle(char *line) {
  switch (line[0]) {
    case 'C': case 'c': setTarget(90, 90); break;
    case 'M': case 'm': { int a = atoi(line + 1); setTarget(a, 180 - a); break; }
    case 'P': case 'p': {
      char *comma = strchr(line + 1, ',');
      if (!comma) { Serial.println("ERR use P<a>,<b>"); return; }
      setTarget(atoi(line + 1), atoi(comma + 1));
      break;
    }
    case '?': report("AT"); break;
    default: Serial.println("ERR commands: C, M<a>, P<a>,<b>, ?"); break;
  }
}

void setup() {
  Serial.begin(115200);
  y1Servo.write(90);   // preload 90 deg before attach so the first pulse is already 90
  y2Servo.write(90);
  y1Servo.attach(PIN_Y1);
  y2Servo.attach(PIN_Y2);
  report("READY");
}

void loop() {
  static char buf[24];
  static uint8_t len = 0;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) { buf[len] = '\0'; handle(buf); len = 0; }
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }

  static uint32_t last = 0;
  if (millis() - last >= STEP_MS) {
    last = millis();
    bool moved = false;
    if (cur1 != tgt1) { cur1 += (tgt1 > cur1) ? 1 : -1; y1Servo.write(cur1); moved = true; }
    if (cur2 != tgt2) { cur2 += (tgt2 > cur2) ? 1 : -1; y2Servo.write(cur2); moved = true; }
    if (moved && cur1 == tgt1 && cur2 == tgt2) report("AT");
  }
}
