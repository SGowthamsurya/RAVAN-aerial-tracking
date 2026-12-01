// Host test harness: compiles the REAL firmware core (ravan_core.h) on a PC and drives it from a script on stdin.
//
// Script commands (one per line):
//   TIME <ms>            set the clock
//   RX <text>            feed bytes; escapes: \n \r \a \\ \xHH
//   RUN <ms>             advance the clock 1 ms at a time for <ms> ms, calling tick() each step
//   HELLO                core.sendHello()
//   STATE                print positions / targets / counters
// Output: "EMIT <line>" for every line the firmware would print, "US <ch> <us>" for every servo write, and "STATE ...".
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "../../firmware/RAVAN_Servo/ravan_core.h"

static void writeUs(uint8_t ch, uint16_t us, void *) { std::printf("US %d %d\n", ch, us); }
static void emitLine(const char *line, void *) { std::printf("EMIT %s\n", line); }

static std::string unescape(const std::string &s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '\\' || i + 1 >= s.size()) {
      out.push_back(s[i]);
      continue;
    }
    char c = s[++i];
    if (c == 'n') out.push_back('\n');
    else if (c == 'r') out.push_back('\r');
    else if (c == 'a') out.push_back('\a');
    else if (c == '\\') out.push_back('\\');
    else if (c == 'x' && i + 2 < s.size() + 0) {
      out.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
      i += 2;
    } else out.push_back(c);
  }
  return out;
}

int main(int argc, char **argv) {
  ravan::Config cfg = {
      {{50, 1750}, {250, 1550}, {250, 1550}}, {900, 900, 900}, {0, 1800}, 100, 48, 20, 1000, 100, true, false};
  for (int i = 1; i < argc; ++i) {                      // --trigger enables the optional channel
    if (!std::strcmp(argv[i], "--trigger")) cfg.trigger_enabled = true;
    if (!std::strcmp(argv[i], "--no-telemetry")) cfg.telemetry_ms = 0;
    if (!std::strcmp(argv[i], "--no-legacy-ack")) cfg.legacy_ack = false;
  }
  ravan::Core core(cfg, writeUs, emitLine, nullptr);
  uint32_t now = 0;
  core.begin(now);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("TIME ", 0) == 0) {
      now = (uint32_t)std::strtoul(line.c_str() + 5, nullptr, 10);
    } else if (line.rfind("RX ", 0) == 0) {
      for (unsigned char c : unescape(line.substr(3))) core.feed(c, now);
    } else if (line.rfind("RUN ", 0) == 0) {
      uint32_t n = (uint32_t)std::strtoul(line.c_str() + 4, nullptr, 10);
      for (uint32_t i = 0; i < n; ++i) core.tick(++now);
    } else if (line == "HELLO") {
      core.sendHello();
    } else if (line == "STATE") {
      std::printf("STATE pos=%d,%d,%d tgt=%d,%d,%d acc=%u rej=%u wd=%d\n", core.position(0), core.position(1),
                  core.position(2), core.target(0), core.target(1), core.target(2), core.accepted(),
                  core.rejected(), core.watchdogTripped() ? 1 : 0);
    }
  }
  return 0;
}
