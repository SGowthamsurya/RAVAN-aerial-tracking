"""Non-blocking keyboard events for the OpenCV window and, when there is one, the console. Nothing here ever waits for input.

    ENTER  -> 'switch'   (Model A <-> Model B)
    Q / ESC -> 'quit'

* OpenCV window: ``cv2.waitKey(1)`` is already non-blocking; pass its return value to ``from_cv_key``. (It only sees keys while the window has focus.)
* Console: ``msvcrt.kbhit()`` is polled; ``getwch()`` is called only when a key is already waiting, so it cannot block. Used when the program is
  started from a terminal and the terminal has focus. Without a console (service, redirected stdin) it quietly does nothing.
* Debounce: holding ENTER auto-repeats at ~30 Hz; repeats inside ``debounce_s`` count once so a held key cannot flip the model back and forth.

No serial / Arduino / servo imports.
"""
from __future__ import annotations

import time
from typing import List, Optional

ENTER_CODES = (13, 10)
QUIT_CODES = (ord("q"), ord("Q"), 27)


def from_cv_key(code: int) -> Optional[str]:
    """Map a ``cv2.waitKey`` return value to an event name, or None (no key = -1 -> 255 after '& 0xFF')."""
    code &= 0xFF
    if code in ENTER_CODES:
        return "switch"
    if code in QUIT_CODES:
        return "quit"
    return None


def from_console_char(ch: str) -> Optional[str]:
    if ch in ("\r", "\n"):
        return "switch"
    if ch in ("q", "Q", "\x1b"):
        return "quit"
    return None


class HotKeys:
    def __init__(self, debounce_s: float = 0.25, use_console: bool = True) -> None:
        self.debounce_s = debounce_s
        self.use_console = use_console
        self._last_switch = -1e9

    def _debounced(self, ev: Optional[str], now: float) -> Optional[str]:
        if ev == "switch":
            if now - self._last_switch < self.debounce_s:
                return None
            self._last_switch = now
        return ev

    def poll(self, cv_code: int = -1, now: Optional[float] = None) -> List[str]:
        """Events since the last call. ``cv_code`` is the value returned by ``cv2.waitKey`` in the same loop iteration (-1 = none)."""
        now = time.perf_counter() if now is None else now
        events: List[str] = []
        ev = self._debounced(from_cv_key(cv_code), now) if cv_code != -1 else None
        if ev:
            events.append(ev)
        if self.use_console:
            try:
                import msvcrt
                while msvcrt.kbhit():
                    ev = self._debounced(from_console_char(msvcrt.getwch()), now)
                    if ev:
                        events.append(ev)
            except Exception:
                self.use_console = False               # no console attached: stop trying
        return events
