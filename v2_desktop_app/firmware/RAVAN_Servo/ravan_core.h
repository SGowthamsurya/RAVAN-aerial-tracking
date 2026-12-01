// RAVAN servo firmware core - hardware independent (no Arduino API, no String class, no heap).
//
// This header contains ALL the protocol / safety / motion logic so that it can be compiled and tested on a PC
// (see tests/firmware_host/) exactly as it runs on the Arduino. The .ino only supplies millis(), the serial port
// and the Servo objects through the two callbacks below.
//
// Units: every angle in this file is in TENTHS of a degree (0..1800).
// Protocol: see protocol.py in the PC project (v2, checksummed ASCII lines) + legacy "<1|2|3><deg>\a" commands.
//
// 2.1.0 adds the CALIBRATION move used by the PC start-up self-test (additive: older PC code never sends it):
//   C,<seq>,<x>,<y1>,<y2>,<trig>  -> "A,<seq>" as soon as the command is accepted (receipt), then
//                                    "D,<seq>,<x>,<y1>,<y2>,<trig>,<ms>" once EVERY channel's output has reached its target and
//                                    stayed there CAL_DWELL_MS (time for the horn to physically follow the pulse).
//   The D line reports the ACTUAL output positions, so a move that was overridden (M / K / watchdog) is visible to the PC.
#ifndef RAVAN_CORE_H
#define RAVAN_CORE_H

#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>

#define RAVAN_PROTOCOL_VERSION 2
#define RAVAN_FW_VERSION "2.1.0"

namespace ravan {

enum Channel : uint8_t { CH_X = 0, CH_Y1 = 1, CH_Y2 = 2, CH_TRIG = 3 };

struct Limits {
  int16_t lo;
  int16_t hi;
};

struct Config {
  Limits limits[3];        // X, Y1, Y2 absolute hard limits (tenths of a degree)
  int16_t neutral[3];      // power-on position, written BEFORE the servos are attached
  Limits trig_limits;      // optional 4th (trigger) servo
  int16_t trig_rest;
  uint16_t slew_per_tick;  // max movement per servo tick, tenths of a degree (safety slew limit)
  uint16_t tick_ms;        // servo update period (20 ms matches the 50 Hz servo frame)
  uint16_t watchdog_ms;    // no valid frame for this long -> stop slewing and flag it (0 = off)
  uint16_t telemetry_ms;   // period of unsolicited status lines (0 = off)
  bool legacy_ack;         // reply to legacy commands like the original firmware did
  bool trigger_enabled;    // ENABLE_TRIGGER_SERVO
};

typedef void (*WriteUsFn)(uint8_t channel, uint16_t microseconds, void *ctx);
typedef void (*EmitFn)(const char *line, void *ctx);   // line has no terminator; the caller appends it

class Core {
 public:
  Core(const Config &cfg, WriteUsFn write_us, EmitFn emit, void *ctx)
      : cfg_(cfg), write_us_(write_us), emit_(emit), ctx_(ctx) {}

  // Same mapping as Servo::write(): 0..180 deg -> 544..2400 us.
  static uint16_t angleToUs(int16_t tenths) {
    return (uint16_t)(544L + ((long)tenths * (2400L - 544L)) / 1800L);
  }

  // Call once. Sets neutral positions and returns; the sketch then attaches the servos.
  void begin(uint32_t now) {
    for (uint8_t i = 0; i < 3; ++i) {
      pos_[i] = tgt_[i] = clampTo(cfg_.limits[i], cfg_.neutral[i]);
    }
    pos_[CH_TRIG] = tgt_[CH_TRIG] = cfg_.trig_rest;
    lastTick_ = lastTelem_ = lastErr_ = now;
    len_ = 0;
    overflow_ = false;
  }

  // Preload pulse widths. Call BEFORE attach() so servos never see a 90 deg default pulse.
  void writeAll() {
    for (uint8_t i = 0; i < channels(); ++i) write_us_(i, angleToUs(pos_[i]), ctx_);
  }

  void sendHello() {
    emitFramed("HELLO,RAVAN,%d,%s,%d,%d,%d,%d,%d,%d,%d", RAVAN_PROTOCOL_VERSION, RAVAN_FW_VERSION,
               cfg_.limits[0].lo, cfg_.limits[0].hi, cfg_.limits[1].lo, cfg_.limits[1].hi,
               cfg_.limits[2].lo, cfg_.limits[2].hi, cfg_.trigger_enabled ? 1 : 0);
  }

  // Feed one received byte.
  void feed(uint8_t c, uint32_t now) {
    if (c == '\n' || c == '\r' || c == '\a') {
      if (overflow_) {
        overflow_ = false;
        len_ = 0;
        error("OVF", now);
        return;
      }
      if (len_ > 0) {
        line_[len_] = 0;
        dispatch(now);
        len_ = 0;
      }
      return;
    }
    if (overflow_) return;
    if (len_ >= LINE_MAX - 1) {
      overflow_ = true;
      len_ = 0;
      return;
    }
    line_[len_++] = (char)c;
  }

  // Call as often as possible (every loop()). Never blocks.
  void tick(uint32_t now) {
    if ((uint32_t)(now - lastTick_) >= cfg_.tick_ms) {
      lastTick_ = now;
      if (!wd_ && cfg_.watchdog_ms && everValid_ && (uint32_t)(now - lastValid_) > cfg_.watchdog_ms) {
        wd_ = true;                                  // hold: stop wherever we are
        for (uint8_t i = 0; i < channels(); ++i) tgt_[i] = pos_[i];
      }
      for (uint8_t i = 0; i < 3; ++i) {
        int16_t d = (int16_t)(tgt_[i] - pos_[i]);
        if (d == 0) continue;
        int16_t s = (int16_t)cfg_.slew_per_tick;
        int16_t step = d > s ? s : (d < -s ? (int16_t)-s : d);
        pos_[i] = (int16_t)(pos_[i] + step);
        write_us_(i, angleToUs(pos_[i]), ctx_);
      }
      if (cfg_.trigger_enabled && pos_[CH_TRIG] != tgt_[CH_TRIG]) {   // trigger actuator: no slew limit
        pos_[CH_TRIG] = tgt_[CH_TRIG];
        write_us_(CH_TRIG, angleToUs(pos_[CH_TRIG]), ctx_);
      }
      if (calActive_) {                              // calibration move: confirm only after every output settled
        bool at = true;
        for (uint8_t i = 0; i < channels(); ++i)
          if (pos_[i] != tgt_[i]) at = false;
        if (!at) {
          calSettled_ = false;
        } else if (!calSettled_) {
          calSettled_ = true;
          calSettledAt_ = now;
        }
        if (calSettled_ && (uint32_t)(now - calSettledAt_) >= CAL_DWELL_MS) {
          calActive_ = false;
          emitFramed("D,%u,%d,%d,%d,%d,%lu", (unsigned)calSeq_, pos_[0], pos_[1], pos_[2],
                     cfg_.trigger_enabled ? pos_[CH_TRIG] : -1, (unsigned long)now);
        }
      }
    }
    if (cfg_.telemetry_ms && (uint32_t)(now - lastTelem_) >= cfg_.telemetry_ms) {
      lastTelem_ = now;
      emitFramed("S,%u,%d,%d,%d,%u,%u,%d,%lu", (unsigned)lastSeq_, pos_[0], pos_[1], pos_[2], (unsigned)rx_,
                 (unsigned)rej_, wd_ ? 1 : 0, (unsigned long)now);
    }
  }

  int16_t position(uint8_t ch) const { return pos_[ch]; }
  int16_t target(uint8_t ch) const { return tgt_[ch]; }
  bool watchdogTripped() const { return wd_; }
  uint16_t accepted() const { return rx_; }
  uint16_t rejected() const { return rej_; }

 private:
  static const uint8_t LINE_MAX = 56;

  uint8_t channels() const { return cfg_.trigger_enabled ? 4 : 3; }

  static int16_t clampTo(const Limits &l, int16_t v) { return v < l.lo ? l.lo : (v > l.hi ? l.hi : v); }
  static bool within(const Limits &l, long v) { return v >= l.lo && v <= l.hi; }

  static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  }

  // "12,345,6" -> out[]; strict: digits and single commas only, at most 6 digits per field, nothing trailing.
  static bool parseUInts(const char *s, long *out, uint8_t n) {
    for (uint8_t i = 0; i < n; ++i) {
      if (*s < '0' || *s > '9') return false;
      long v = 0;
      uint8_t digits = 0;
      while (*s >= '0' && *s <= '9') {
        v = v * 10 + (*s - '0');
        if (++digits > 6) return false;
        ++s;
      }
      out[i] = v;
      if (i + 1 < n) {
        if (*s != ',') return false;
        ++s;
      }
    }
    return *s == 0;
  }

  void emitFramed(const char *fmt, ...) {
    char buf[OUT_MAX];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf) - 4, fmt, ap);
    va_end(ap);
    if (n < 0 || n >= (int)(sizeof(buf) - 4)) return;
    uint8_t cs = 0;
    for (int i = 0; i < n; ++i) cs ^= (uint8_t)buf[i];
    snprintf(buf + n, 4, "*%02X", cs);
    emit_(buf, ctx_);
  }

  void error(const char *code, uint32_t now) {
    if (everErr_ && (uint32_t)(now - lastErr_) < 100) return;   // flood limit: <= 10 error lines/s
    everErr_ = true;
    lastErr_ = now;
    emitFramed("E,%s", code);
  }

  void markAlive(uint32_t now) {
    everValid_ = true;
    lastValid_ = now;
    wd_ = false;
  }

  void dispatch(uint32_t now) {
    if (line_[0] >= '1' && line_[0] <= '4') {      // legacy "<ch><deg>"
      legacy(now);
      return;
    }
    char *star = strrchr(line_, '*');
    if (!star || strlen(star + 1) != 2) {
      error("CS", now);
      return;
    }
    int hi = hexval(star[1]), lo = hexval(star[2]);
    uint8_t cs = 0;
    for (const char *p = line_; p < star; ++p) cs ^= (uint8_t)*p;
    if (hi < 0 || lo < 0 || (uint8_t)((hi << 4) | lo) != cs) {
      error("CS", now);
      return;
    }
    *star = 0;
    const char cmd = line_[0];
    const char *args = line_[1] == ',' ? line_ + 2 : line_ + 1;
    long v[4];
    switch (cmd) {
      case 'M':
        if (line_[1] != ',' || !parseUInts(args, v, 4) || v[0] > 65535L) {
          error("PARSE", now);
          return;
        }
        if (!within(cfg_.limits[0], v[1]) || !within(cfg_.limits[1], v[2]) || !within(cfg_.limits[2], v[3])) {
          ++rej_;                                   // reject the WHOLE packet, never half-apply
          error("RANGE", now);
          return;
        }
        for (uint8_t i = 0; i < 3; ++i) tgt_[i] = (int16_t)v[1 + i];
        lastSeq_ = (uint16_t)v[0];
        ++rx_;
        markAlive(now);
        return;
      case 'P':
        if (line_[1] != ',' || !parseUInts(args, v, 1) || v[0] > 65535L) {
          error("PARSE", now);
          return;
        }
        markAlive(now);
        emitFramed("R,%u,%lu", (unsigned)v[0], (unsigned long)now);
        return;
      case 'H':
        if (line_[1] != 0) {
          error("PARSE", now);
          return;
        }
        markAlive(now);
        sendHello();
        return;
      case 'K':
        if (line_[1] != 0) {
          error("PARSE", now);
          return;
        }
        for (uint8_t i = 0; i < channels(); ++i) tgt_[i] = pos_[i];
        markAlive(now);
        return;
      case 'T':
        if (!cfg_.trigger_enabled) {
          error("TRIG", now);
          return;
        }
        if (line_[1] != ',' || !parseUInts(args, v, 2) || v[0] > 65535L) {
          error("PARSE", now);
          return;
        }
        if (!within(cfg_.trig_limits, v[1])) {
          ++rej_;
          error("RANGE", now);
          return;
        }
        tgt_[CH_TRIG] = (int16_t)v[1];
        markAlive(now);
        return;
      case 'C': {
        long c[5];
        if (line_[1] != ',' || !parseUInts(args, c, 5) || c[0] > 65535L) {
          error("PARSE", now);
          return;
        }
        if (!within(cfg_.limits[0], c[1]) || !within(cfg_.limits[1], c[2]) || !within(cfg_.limits[2], c[3]) ||
            (cfg_.trigger_enabled && !within(cfg_.trig_limits, c[4]))) {
          ++rej_;
          error("RANGE", now);
          return;
        }
        for (uint8_t i = 0; i < 3; ++i) tgt_[i] = (int16_t)c[1 + i];
        if (cfg_.trigger_enabled) tgt_[CH_TRIG] = (int16_t)c[4];
        calSeq_ = (uint16_t)c[0];
        calActive_ = true;
        calSettled_ = false;
        ++rx_;
        markAlive(now);
        emitFramed("A,%u", (unsigned)calSeq_);
        return;
      }
      default:
        error("UNK", now);
        return;
    }
  }

  // Original protocol: "<1|2|3|4><whole degrees>". Stricter than the old toInt(): junk is rejected, not read as 0.
  void legacy(uint32_t now) {
    const uint8_t ch = (uint8_t)(line_[0] - '1');   // 0=X 1=Y1 2=Y2 3=trigger
    const char *s = line_ + 1;
    long deg = 0;
    uint8_t digits = 0;
    while (*s >= '0' && *s <= '9') {
      deg = deg * 10 + (*s - '0');
      if (++digits > 3) break;
      ++s;
    }
    while (*s == ' ') ++s;
    if (digits == 0 || digits > 3 || *s != 0) {
      error("PARSE", now);
      return;
    }
    const long t = deg * 10;
    if (ch == CH_TRIG) {
      if (!cfg_.trigger_enabled) {
        error("TRIG", now);
        return;
      }
      if (!within(cfg_.trig_limits, t)) {
        ++rej_;
        error("RANGE", now);
        return;
      }
    } else if (!within(cfg_.limits[ch], t)) {
      ++rej_;
      error("RANGE", now);
      return;
    }
    tgt_[ch] = (int16_t)t;
    ++rx_;
    markAlive(now);
    if (cfg_.legacy_ack) {                          // old PC code blocked waiting for this line
      char buf[24];
      snprintf(buf, sizeof(buf), "%c%ld %u", line_[0], deg, (unsigned)legacyCounter_++);
      emit_(buf, ctx_);
    }
  }

  static const uint8_t OUT_MAX = 72;
  static const uint16_t CAL_DWELL_MS = 200;        // horn travel allowance after the pulse reached the target

  Config cfg_;
  WriteUsFn write_us_;
  EmitFn emit_;
  void *ctx_;

  char line_[LINE_MAX];
  uint8_t len_ = 0;
  bool overflow_ = false;

  int16_t pos_[4] = {0, 0, 0, 0};
  int16_t tgt_[4] = {0, 0, 0, 0};
  uint16_t lastSeq_ = 0;
  uint16_t rx_ = 0;
  uint16_t rej_ = 0;
  uint16_t legacyCounter_ = 0;
  bool wd_ = false;
  bool everValid_ = false;
  bool everErr_ = false;
  uint32_t lastValid_ = 0;
  uint32_t lastTick_ = 0;
  uint32_t lastTelem_ = 0;
  uint32_t lastErr_ = 0;
  bool calActive_ = false;
  bool calSettled_ = false;
  uint16_t calSeq_ = 0;
  uint32_t calSettledAt_ = 0;
};

}  // namespace ravan

#endif  // RAVAN_CORE_H
