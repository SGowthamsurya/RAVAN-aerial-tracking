"""Trigger actuator logic (OPTIONAL, disabled by default). See docs/TRIGGER.md.

Original behaviour (docs/AUDIT.md section 4): when a confident Foe sat still in the image (< 5 px frame-to-frame) for more than 2 s,
sweep a servo through 10 -> 100 -> 90 -> 45 -> 10 deg with 1 s dwells, blocking the whole program for 5 s.

Here the DECISION (TriggerLogic, called from the vision loop, never blocks) is separated from the ACTION (TriggerSequencer, its
own thread, abortable, always ends at the rest angle). The decision logic fixes the timer bugs of the original: the stability
timer only looks at the locked Foe, restarts whenever ANY condition fails (including target loss / state change / missing frame).

Safety interlocks - all must hold at the moment of firing:
    TRIGGER_ENABLED, operator ARMED, state TRACKING with a fresh measurement, target centred, link healthy, motion enabled,
    no Friendly in view (TRIGGER_INHIBIT_ON_FRIENDLY), cooldown elapsed. The trigger DISARMS on any fault / target loss and
    (TRIGGER_REARM_AFTER_FIRE) after every shot.
"""
from __future__ import annotations

import enum
import logging
import math
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

from config import Config
from tracker import TargetObservation, TargetState

log = logging.getLogger("ravan.trigger")


class TriggerSequencer(threading.Thread):
    """Runs a list of (angle, dwell) steps on its own thread. ``abort()`` stops immediately and returns to rest."""

    def __init__(self, send: Callable[[float], bool], rest_deg: float) -> None:
        super().__init__(name="trigger-sequencer", daemon=True)
        self._send = send
        self.rest_deg = rest_deg
        self._req = threading.Event()
        self._abort = threading.Event()
        self._halt = threading.Event()
        self._seq: List[float] = []
        self._dwell = 1.0
        self.busy = False
        self.fired = 0
        self.completed = 0
        self.aborted = 0
        self.history: List[Tuple[float, float]] = []       # (monotonic time, angle) for diagnostics / tests

    def fire(self, sequence: Sequence[float], dwell_s: float) -> bool:
        if self.busy or self._halt.is_set():
            return False
        self._seq, self._dwell = list(sequence), dwell_s
        self.busy = True
        self.fired += 1
        self._abort.clear()
        self._req.set()
        return True

    def abort(self) -> None:
        self._abort.set()

    def run(self) -> None:
        while not self._halt.is_set():
            if not self._req.wait(0.05):
                continue
            self._req.clear()
            ok = True
            for angle in self._seq:
                if self._abort.is_set() or self._halt.is_set():
                    ok = False
                    break
                if not self._emit(angle):
                    ok = False
                    break
                if self._abort.wait(self._dwell) or self._halt.is_set():
                    ok = False
                    break
            self._emit(self.rest_deg)                       # ALWAYS finish at the rest position
            self.completed += 1 if ok else 0
            self.aborted += 0 if ok else 1
            self.busy = False

    def _emit(self, angle: float) -> bool:
        self.history.append((time.monotonic(), angle))
        try:
            ok = bool(self._send(angle))
        except Exception:
            log.exception("trigger send failed")
            return False
        if not ok:
            log.error("trigger command %.1f refused (firmware without trigger channel / link down)", angle)
        return ok

    def stop(self, timeout: float = 2.0) -> None:
        self._abort.set()
        self._halt.set()
        self._req.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)


class TriggerStatus(enum.Enum):
    DISABLED = "DISABLED"
    SAFE = "SAFE (disarmed)"
    ARMED = "ARMED"
    CHARGING = "ARMED - stabilising"
    FIRING = "FIRING"
    COOLDOWN = "COOLDOWN"


class TriggerLogic:
    def __init__(self, cfg: Config, sequencer: Optional[TriggerSequencer],
                 interlock_ok: Callable[[], bool] = lambda: True) -> None:
        self.cfg = cfg
        self.sequencer = sequencer
        self.interlock_ok = interlock_ok
        self.armed = False
        self._manual_request = False
        self._stable_since: Optional[float] = None
        self._last_center: Optional[Tuple[float, float]] = None
        self._last_fire = -1e9
        self.status = TriggerStatus.DISABLED if not cfg.trigger_enabled else TriggerStatus.SAFE
        self.last_block_reason = ""

    # --- operator actions
    def arm(self) -> bool:
        if not self.cfg.trigger_enabled or self.sequencer is None:
            log.warning("trigger is disabled in the configuration (TRIGGER_ENABLED=false)")
            return False
        self.armed = True
        self.status = TriggerStatus.ARMED
        log.warning("TRIGGER ARMED")
        return True

    def disarm(self, reason: str = "operator") -> None:
        if self.armed:
            log.warning("trigger disarmed (%s)", reason)
        self.armed = False
        self._stable_since = None
        self._manual_request = False
        if self.cfg.trigger_enabled:
            self.status = TriggerStatus.SAFE

    def request_manual_fire(self) -> None:
        if self.cfg.trigger_mode == "manual":
            self._manual_request = True

    # --- called every frame by the vision loop (cheap, never blocks)
    def update(self, obs: TargetObservation, err_px: Tuple[float, float], now: float) -> None:
        cfg = self.cfg
        if not cfg.trigger_enabled or self.sequencer is None:
            return
        if self.sequencer.busy:
            self.status = TriggerStatus.FIRING
            return
        if not self.armed:
            self._stable_since = None
            self._manual_request = False
            return
        # hard disarm conditions
        if obs.state in (TargetState.SAFE_IDLE,):
            self.disarm("safe idle")
            return
        if not self.interlock_ok():
            self.disarm("link/motion interlock")
            return
        if obs.state in (TargetState.TARGET_LOST, TargetState.SEARCHING) :
            self._stable_since = None                      # fixes B8: losing the target restarts the timer
            self._last_center = None
            self._manual_request = False
            self.status = TriggerStatus.ARMED
            return

        ready, why = self._conditions(obs, err_px, now)
        self.last_block_reason = why
        if not ready:
            if self._manual_request:                        # a request is consumed when evaluated, never kept for later
                log.warning("manual trigger request refused: %s", why)
                self._manual_request = False
            self._stable_since = None
            self.status = TriggerStatus.COOLDOWN if now - self._last_fire < cfg.trigger_cooldown_s else TriggerStatus.ARMED
            return
        fire = False
        if cfg.trigger_mode == "manual":
            fire = self._manual_request
            self.status = TriggerStatus.ARMED
        else:
            c = obs.center
            moved = None if (self._last_center is None or c is None) else math.hypot(c[0] - self._last_center[0], c[1] - self._last_center[1])
            self._last_center = c
            if moved is None or moved >= cfg.trigger_stable_px:
                self._stable_since = now                    # not stable: restart the clock
            elif self._stable_since is None:
                self._stable_since = now
            self.status = TriggerStatus.CHARGING
            fire = now - (self._stable_since or now) >= cfg.trigger_stable_s
        self._manual_request = False
        if fire:
            self._fire(now)

    def _conditions(self, obs: TargetObservation, err_px: Tuple[float, float], now: float) -> Tuple[bool, str]:
        cfg = self.cfg
        if obs.state is not TargetState.TRACKING or not obs.measured:
            return False, "no fresh measurement of a locked target"
        if obs.conf < cfg.confidence_threshold:
            return False, "confidence below threshold"
        if abs(err_px[0]) > cfg.trigger_center_px or abs(err_px[1]) > cfg.trigger_center_px:
            return False, "target not centred"
        if cfg.trigger_inhibit_on_friendly and obs.friendly_present:
            return False, "Friendly in view (inhibit)"
        if now - self._last_fire < cfg.trigger_cooldown_s:
            return False, "cooldown"
        return True, ""

    def _fire(self, now: float) -> None:
        cfg = self.cfg
        assert self.sequencer is not None
        if self.sequencer.fire(cfg.trigger_sequence_deg, cfg.trigger_step_s):
            log.warning("TRIGGER FIRED (mode=%s)", cfg.trigger_mode)
            self._last_fire = now
            self.status = TriggerStatus.FIRING
            self._stable_since = None
            if cfg.trigger_rearm_after_fire:
                self.disarm("single shot - re-arm required")
