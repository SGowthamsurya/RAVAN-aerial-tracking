"""Aiming + automatic firing for the D5 trigger servo (Path Prediction variant).

Shot cycle (ShotController, called from the vision loop every frame; never blocks). Trigger servo: 90 deg = LOAD / RELEASE, 40 deg = LOCKED.

    LOADING       launch / operator R: trigger at 90 for TRIGGER_STARTUP_HOLD_S (6 s) with NO detection (load it), then locks at 40;
                  R also sends pan / tilt to 90 and, if a target was tracked just before, returns there once locked (pipeline)
    TRACK         normal tracking, trigger locked at 40
    STABILISING   the locked target has been STATIONARY - its image position within TRIGGER_STABLE_RADIUS_PX of its mean AND the camera
                  still - for TRIGGER_STABLE_S (3 s)
    AIMING        the controller re-centres on the predicted POINT OF IMPACT instead of the image centre, using the target's BODY
                  centroid (colour mask, so a tilted / lying rocket is aimed at its body, not at its bounding-box centre); waits until the
                  body sits on the impact point for AIM_SETTLE_S (or gives up after AIM_TIMEOUT_S)
    FIRE -> EMPTY trigger straight from 40 to 90 (release) in one move; stays at 90 until the operator reloads with R

Operator keys: F fires NOW whenever the trigger is locked (any mode; pan / tilt untouched, no reload). R reloads. A switches automatic
shooting off / on. Manual control (M, pipeline + manual.py) never shoots by itself; ``solution()`` tells the operator where to aim.

Point of impact (AimModel), at target range R, relative to the camera's optical axis (barrel parallel to it):
    x = AIM_BARREL_RIGHT_CM                                   (barrel to the right of the camera -> hits right of the aim point)
    y = -AIM_BARREL_UP_CM + drop,  drop = 0.5 * g * AIM_FLIGHT_TIME_S^2 if AIM_GRAVITY_COMP
To hit the target it must appear at the impact point:  offset_px = f_px * (x, y) / R.   R = AIM_RANGE_CM, or estimated from the target's
pixel height when AIM_TARGET_HEIGHT_CM > 0.  Barrel 3.25 cm above the camera at 75 cm -> the target is held ~43 px ABOVE the image centre.

Safety: fires only when TRIGGER_ENABLED, the link is healthy, motion is enabled, the locked Foe is freshly measured above the confidence
threshold, no Friendly is in view (TRIGGER_INHIBIT_ON_FRIENDLY) and the cooldown has elapsed; any fault returns the trigger to rest.
"""
from __future__ import annotations

import enum
import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Tuple

import numpy as np

from config import Config
from tracker import TargetObservation, TargetState

log = logging.getLogger("ravan.aim")
G_CM_S2 = 981.0


# ----------------------------------------------------------------------------------------------- target body: centroid + orientation
@dataclass
class Body:
    center: Tuple[float, float]          # aim point in camera px (body centroid, or box centre as fallback)
    angle_deg: float                     # orientation of the body's long axis (0 = horizontal, 90 = vertical)
    elongation: float                    # major / minor axis ratio (1 = round)
    from_mask: bool                      # False = fell back to the box centre
    length_px: float = 0.0               # length along the body's long axis (shrinks when the rocket turns toward the camera)
    width_px: float = 0.0                # width across the long axis = the cylinder's diameter (does NOT shrink with that rotation)


def body_of(frame: Optional[np.ndarray], box: np.ndarray, min_fill: float = 0.12) -> Body:
    """Centroid and orientation of the Foe's red/pink body inside its box (image moments of a colour mask). A tilted or lying rocket
    then gets aimed at its body; its bounding-box centre can be off the body. Falls back to the box centre if too few pixels match."""
    x1, y1, x2, y2 = (float(v) for v in box)
    bc = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    fallback = Body(bc, 90.0 if (y2 - y1) >= (x2 - x1) else 0.0, max(y2 - y1, x2 - x1) / max(min(y2 - y1, x2 - x1), 1.0), False,
                    max(y2 - y1, x2 - x1))
    if frame is None:
        return fallback
    import cv2
    H, W = frame.shape[:2]
    ix1, iy1, ix2, iy2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), W), min(int(y2), H)
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return fallback
    hsv = cv2.cvtColor(frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (((h <= 12) | (h >= 155)) & (s > 50) & (v > 60)).astype(np.uint8)
    if mask.mean() < min_fill:
        return fallback
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 0:
        return fallback
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)                 # long axis, image coordinates (y down)
    common = math.sqrt(max(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2, 0.0))
    l1, l2 = (mu20 + mu02) / 2.0 + common, (mu20 + mu02) / 2.0 - common
    elong = math.sqrt(l1 / l2) if l2 > 1e-6 else 99.0
    ys, xs = np.nonzero(mask)
    proj = (xs - cx) * math.cos(theta) + (ys - cy) * math.sin(theta)            # pixel positions along the long axis
    length = float(np.percentile(proj, 99.5) - np.percentile(proj, 0.5)) if len(proj) > 20 else max(y2 - y1, x2 - x1)
    width = float(np.percentile(-(xs - cx) * math.sin(theta) + (ys - cy) * math.cos(theta), 97)
                  - np.percentile(-(xs - cx) * math.sin(theta) + (ys - cy) * math.cos(theta), 3)) if len(xs) > 20 else 0.0
    return Body((ix1 + cx, iy1 + cy), (-math.degrees(theta)) % 180.0, elong, True, length, width)


# ----------------------------------------------------------------------------------------------- ballistics / parallax
class AimModel:
    def __init__(self, cfg: Config, focal_px: float) -> None:
        self.cfg, self.f = cfg, focal_px

    @property
    def speed_cm_s(self) -> float:
        """Projectile speed from the measurement: AIM_CAL_RANGE_CM covered in AIM_CAL_FLIGHT_TIME_S (75 cm / 0.15 s = 5 m/s)."""
        return self.cfg.aim_cal_range_cm / max(self.cfg.aim_cal_flight_time_s, 1e-3)

    @property
    def launch_tan(self) -> float:
        """Barrel elevation above the camera axis (tan). Shots at AIM_ZERO_RANGE_CM land exactly at the barrel offset (they were
        perfect there with no drop correction), so the barrel must point up just enough to cancel the drop at that range."""
        R0 = self.cfg.aim_zero_range_cm
        return 0.5 * G_CM_S2 * (R0 / self.speed_cm_s) ** 2 / R0 if self.cfg.aim_gravity_comp else 0.0

    def range_parts(self, length_px: Optional[float], width_px: Optional[float] = None) -> Tuple[float, Optional[float], Optional[float], str]:
        """(range, from length, from width, method). Length (calibrated at a known 60 cm) is precise but SHRINKS when the rocket turns
        toward / away from the camera (foreshortening -> range too far); the width is the cylinder's diameter and does not. If the length
        says > AIM_FORESHORTEN_RATIO further than the width, the rocket is foreshortened -> trust the width; otherwise blend both."""
        c = self.cfg
        r_len = min(max(c.aim_range_scale * self.f * c.aim_target_length_cm / length_px, 15.0), 2000.0) \
            if (c.aim_target_length_cm > 0 and length_px and length_px > 6) else None
        r_wid = min(max(self.f * c.aim_target_width_cm / width_px, 15.0), 2000.0) \
            if (c.aim_target_width_cm > 0 and width_px and width_px > 4) else None
        if r_len is None and r_wid is None:
            return c.aim_range_cm, None, None, "fallback"
        if r_wid is None:
            return r_len, r_len, None, "length"
        if r_len is None:
            return r_wid, None, r_wid, "width"
        if r_len > r_wid * c.aim_foreshorten_ratio:
            return r_wid, r_len, r_wid, "width (turned)"
        return 0.7 * r_len + 0.3 * r_wid, r_len, r_wid, "length+width"

    def range_cm(self, length_px: Optional[float], width_px: Optional[float] = None) -> float:
        return self.range_parts(length_px, width_px)[0]

    def drop_cm(self, R: float) -> float:
        return 0.5 * G_CM_S2 * (R / self.speed_cm_s) ** 2 if self.cfg.aim_gravity_comp else 0.0

    def solve_pitch_deg(self, R: float, target_elev_deg: float) -> Optional[float]:
        """EXACT ballistic solution: camera pitch (deg, up +) at which the projectile - launched from the barrel AIM_BARREL_UP_CM above
        the camera axis, at the barrel elevation implied by the zero range, at the measured speed, under gravity - passes through a
        target at range R and elevation target_elev_deg (works shooting up or down a slope). Bisection on the miss distance."""
        c, v, g = self.cfg, self.speed_cm_s, G_CM_S2
        alpha = math.asin(min(g * c.aim_zero_range_cm / v ** 2, 1.0)) / 2.0           # exact zero: hits the barrel line at R0
        phi = math.radians(target_elev_deg)
        tx, ty = R * math.cos(phi), R * math.sin(phi)

        def miss(theta: float) -> float:
            x0, y0 = -c.aim_barrel_up_cm * math.sin(theta), c.aim_barrel_up_cm * math.cos(theta)
            a = theta + alpha
            vx, vy = v * math.cos(a), v * math.sin(a)
            if vx <= 1e-6:
                return 1e9
            t = (tx - x0) / vx
            return (y0 + vy * t - 0.5 * g * t * t) - ty          # + = passes above the target

        lo, hi = phi - math.radians(40), phi + math.radians(40)
        flo, fhi = miss(lo), miss(hi)
        if flo * fhi > 0:
            return None
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = miss(mid)
            if (fm > 0) == (fhi > 0):
                hi, fhi = mid, fm
            else:
                lo, flo = mid, fm
        return math.degrees(0.5 * (lo + hi))

    def impact_offset_px(self, length_px: Optional[float] = None, target_elev_deg: float = 0.0,
                         width_px: Optional[float] = None) -> Tuple[float, float, float, float]:
        """With AIM_EXACT_BALLISTICS: exact trajectory solution (falls back to the small-angle model below if unsolvable)."""
        c = self.cfg
        if c.aim_exact_ballistics and c.aim_gravity_comp:
            R = self.range_cm(length_px, width_px)
            th = self.solve_pitch_deg(R, target_elev_deg)
            if th is not None:
                dy = self.f * math.tan(math.radians(th - target_elev_deg))    # camera pitched above the target -> target below centre
                return self.f * c.aim_barrel_right_cm / R + c.aim_trim_x_px, dy + c.aim_trim_y_px, R, self.drop_cm(R)
        return self.impact_offset_small_angle(length_px)

    def impact_offset_small_angle(self, length_px: Optional[float] = None) -> Tuple[float, float, float, float]:
        """(dx, dy, range_cm, drop_cm): where the target must appear relative to the image centre so that the shot hits it.
        Point of impact below the camera axis at range R:  -barrel_up - R*tan(elevation) + 0.5*g*(R/v)^2."""
        c = self.cfg
        R = self.range_cm(length_px)
        drop = self.drop_cm(R)
        poi_x = c.aim_barrel_right_cm
        poi_y = -c.aim_barrel_up_cm - R * self.launch_tan + drop
        return self.f * poi_x / R + c.aim_trim_x_px, self.f * poi_y / R + c.aim_trim_y_px, R, drop


# ----------------------------------------------------------------------------------------------- shot state machine
@dataclass
class Solution:
    """Firing solution for a target seen at `aim_point`: how far the camera must turn so that the shot hits it."""
    turn_x: float                        # camera must turn RIGHT by this (deg; negative = left)
    turn_y: float                        # camera must turn DOWN by this (deg; negative = up)
    pose: Tuple[float, float]            # servo X / Y1 angles for the shot (unclamped)
    range_cm: float
    drop_cm: float
    elevation_deg: float                 # target elevation above horizontal
    impact_px: Tuple[float, float]       # where the target must appear relative to the image centre to be hit


class ShotPhase(enum.Enum):
    DISABLED = "TRIGGER OFF"
    LOADING = "LOADING"                        # trigger at 90 (load), NO detection, then locks at 40
    TRACK = "LOCKED - READY"
    STABILISING = "TARGET STILL"
    AIMING = "AIMING"
    FIRING = "FIRE"
    EMPTY = "FIRED - PRESS R TO RELOAD"        # trigger at 90 (released) until the operator reloads


class ShotController:
    def __init__(self, cfg: Config, sequencer, aim: AimModel, interlock_ok: Callable[[], bool] = lambda: True) -> None:
        self.cfg, self.seq, self.aim = cfg, sequencer, aim
        self.interlock_ok = interlock_ok
        self.phase = ShotPhase.DISABLED if (not cfg.trigger_enabled or sequencer is None) else ShotPhase.LOADING
        self._t_start: Optional[float] = None
        self._hist: Deque[Tuple[float, float, float, float, float]] = deque()   # (t, img x, img y, cam x, cam y)
        self._phase_t = 0.0
        self._settled_since: Optional[float] = None
        self._last_fire = -1e9
        self.shots = 0
        self.block_reason = ""
        self.progress = 0.0                                  # 0..1 of the 3 s stillness timer (display)
        self.offset_px = (0.0, 0.0)                          # where the target must sit relative to the image centre (AIMING / FIRING)
        self.fine_x = False                                  # pan fine-centring request (hysteresis), read by the pipeline
        self.goto_pose: Optional[Tuple[float, float]] = None  # AIMING: absolute pan / tilt servo angles for the shot
        self._last_cam: Optional[Tuple[float, float]] = None
        self.last_range_cm = cfg.aim_range_cm
        self.auto = True                                     # A key: automatic shooting on / off
        self.manual = False                                  # M key: manual control (arrow keys) -> never shoots by itself
        self.on_reload: Callable[[float], None] = lambda delay: None   # pipeline: return pan / tilt to 90 (after `delay` s)
        self.on_loaded: Callable[[float], None] = lambda now: None     # pipeline: reload finished (locked) -> return to the last target
        self._reload_armed: Optional[float] = None           # R pressed once while loaded: a second R within RELOAD_CONFIRM_S reloads
        self.length_px: Optional[float] = None               # latest body length / width (range estimate)
        self.width_px: Optional[float] = None
        self.frame_h = 720.0
        self.live: dict = {}                                  # telemetry: range parts, orientation, pose
        self._last_meas_t: Optional[float] = None

    @property
    def aiming(self) -> bool:
        return self.phase in (ShotPhase.AIMING, ShotPhase.FIRING)

    @property
    def locked(self) -> bool:
        """Trigger at the 40 deg lock = a round is (assumed) loaded and F fires it."""
        return self.phase in (ShotPhase.TRACK, ShotPhase.STABILISING, ShotPhase.AIMING, ShotPhase.FIRING)

    @property
    def loading(self) -> bool:
        """Trigger at 90 for loading: detections are ignored (no tracking, no shooting)."""
        return self.phase is ShotPhase.LOADING

    def begin(self, now: float) -> None:
        """Camera window is up: trigger at 90 (load) for TRIGGER_STARTUP_HOLD_S with no detection, then lock at 40."""
        if self.phase is ShotPhase.DISABLED:
            return
        self._t_start = now
        self.reload(now)

    def reload(self, now: float, home_delay: float = 0.0, home: bool = True) -> None:
        """Launch / operator R: trigger straight to 90 (load), pan / tilt back to 90, countdown TRIGGER_STARTUP_HOLD_S with no
        detection, then lock at 40."""
        if self.phase is ShotPhase.DISABLED:
            return
        self._t_start = self._t_start if self._t_start is not None else now
        self._reload_armed = None
        self.seq._emit(self.cfg.trigger_rest_deg)
        if home:
            self.on_reload(home_delay)
        log.warning("trigger %.0f deg (load) - locking at %.0f deg in %.0f s", self.cfg.trigger_rest_deg, self.cfg.trigger_lock_deg,
                    self.cfg.trigger_startup_hold_s)
        self._go(ShotPhase.LOADING, now)

    def request_reload(self, now: float) -> str:
        """R key. Returns "reload", "confirm" (the trigger is LOCKED: opening it would release the round, so with
        RELOAD_CONFIRM_WHEN_LOADED a second R within RELOAD_CONFIRM_S is needed) or "disabled"."""
        if self.phase is ShotPhase.DISABLED:
            return "disabled"
        if self.cfg.reload_confirm_when_loaded and self.locked and not self.confirm_pending(now):
            self._reload_armed = now
            log.warning("R while LOADED: press R again within %.0f s to open the trigger (releases the round) and reload",
                        self.cfg.reload_confirm_s)
            return "confirm"
        self.reload(now)
        return "reload"

    def confirm_pending(self, now: float) -> bool:
        return self._reload_armed is not None and now - self._reload_armed <= self.cfg.reload_confirm_s

    def fire(self, now: float) -> bool:
        """F key, any mode: if the trigger is locked, release NOW (40 -> 90 in one move). Pan / tilt are not touched and nothing
        reloads: the trigger stays at 90 until R."""
        if not self.locked:
            log.warning("F ignored: trigger not loaded (%s) - press R to reload", self.phase.value)
            return False
        if not self.seq._emit(self.cfg.trigger_rest_deg):
            log.error("F: trigger command refused (link not ready)")
            return False
        self.shots += 1
        self._last_fire = now
        log.warning("SHOT #%d (operator F%s): %.0f -> %.0f deg, pan / tilt untouched - press R to reload", self.shots,
                    ", manual control" if self.manual else "", self.cfg.trigger_lock_deg, self.cfg.trigger_rest_deg)
        self._go(ShotPhase.EMPTY, now)
        return True

    press_f = fire                                           # kept for callers / tests
    reload_and_fire = reload

    def toggle_auto(self, now: float) -> bool:
        """A key: automatic shooting on / off. Off = the trigger stays where it is (locked) and only F / ENTER move it."""
        self.auto = not self.auto
        if not self.auto and self.phase in (ShotPhase.STABILISING, ShotPhase.AIMING):
            self._go(ShotPhase.TRACK, now)
        log.warning("AUTOMATIC SHOOTING %s (operator A)", "ON" if self.auto else "OFF")
        return self.auto

    def set_manual(self, on: bool, now: float) -> None:
        """M key (pipeline): manual control never shoots by itself; a shot in preparation is dropped."""
        self.manual = on
        if on and self.phase in (ShotPhase.STABILISING, ShotPhase.AIMING):
            self._go(ShotPhase.TRACK, now)

    def solution(self, aim_point: Tuple[float, float], cam: Tuple[float, float], frame_center: Tuple[float, float]) -> Solution:
        """Where to point for a hit on a target seen at `aim_point` (px) with the servos at `cam` (X, Y1): target elevation = camera
        pitch (tilt servo) + the target's angle in the image; exact ballistics at the measured range give the impact point; the camera
        must turn by atan((e - d) / f) on each axis so that the target lands on it."""
        c, f = self.cfg, self.aim.f
        pitch_up = -c.servo_y_direction * (cam[1] - c.servo_y1_center)
        elev = pitch_up - math.degrees(math.atan2(aim_point[1] - frame_center[1], f))
        dx, dy, R, drop = self.aim.impact_offset_px(self.length_px, elev, self.width_px)
        turn_x = math.degrees(math.atan2(aim_point[0] - frame_center[0] - dx, f))
        turn_y = math.degrees(math.atan2(aim_point[1] - frame_center[1] - dy, f))
        pose = (cam[0] + c.servo_x_direction * turn_x, cam[1] + c.servo_y_direction * turn_y)
        return Solution(turn_x, turn_y, pose, R, drop, elev, (dx, dy))

    def _go(self, ph: ShotPhase, now: float) -> None:
        if ph is not self.phase:
            log.warning("shot: %s -> %s", self.phase.value, ph.value) if ph in (ShotPhase.AIMING, ShotPhase.FIRING) else \
                log.info("shot: %s -> %s", self.phase.value, ph.value)
        self.phase, self._phase_t = ph, now
        if ph not in (ShotPhase.AIMING, ShotPhase.FIRING):
            self.offset_px = (0.0, 0.0)
            self.fine_x = False
            self.goto_pose = None
        if ph in (ShotPhase.TRACK, ShotPhase.EMPTY, ShotPhase.LOADING):
            self._hist.clear()
            self._settled_since = None
            self.progress = 0.0

    def update(self, obs: TargetObservation, aim_point: Optional[Tuple[float, float]], cam: Tuple[float, float],
               frame_center: Tuple[float, float], now: float) -> None:
        c = self.cfg
        if self.phase is ShotPhase.DISABLED:
            return
        if self._t_start is None:
            self.begin(now)
        if self.phase is ShotPhase.LOADING:
            self.progress = min((now - self._phase_t) / max(c.trigger_startup_hold_s, 1e-6), 1.0)
            if now - self._phase_t >= c.trigger_startup_hold_s:
                self.seq._emit(c.trigger_lock_deg)           # LOCKED: stays here until the shot
                log.warning("trigger locked at %.0f deg - armed", c.trigger_lock_deg)
                self._go(ShotPhase.TRACK, now)
                try:
                    self.on_loaded(now)
                except Exception:
                    log.exception("on_loaded failed")
            return
        if self.phase in (ShotPhase.EMPTY, ShotPhase.FIRING):
            return
        if self.phase is ShotPhase.AIMING:                   # committed shot: open-loop, does not need to see the target
            self._aim_open_loop(obs, cam, now)
            return
        if not self.auto or self.manual:                     # auto fire off / manual control: stay locked, never shoot by itself
            if self.phase is not ShotPhase.TRACK:
                self._go(ShotPhase.TRACK, now)
            return
        ok, why = self._conditions(obs, aim_point)
        self.block_reason = why
        if ok:
            self._last_meas_t = now
        elif (obs.state is TargetState.TRACKING and self._last_meas_t is not None and now - self._last_meas_t <= c.aim_gap_tolerance_s
              and self.phase in (ShotPhase.STABILISING, ShotPhase.AIMING)):
            return                                           # one or two missed detections (blur, conf < 0.80): keep the timers
        if not ok:
            if self.phase is not ShotPhase.TRACK:
                log.info("shot: back to tracking (%s)", why)
            self._go(ShotPhase.TRACK, now)
            return
        assert aim_point is not None
        if self.phase in (ShotPhase.TRACK, ShotPhase.STABILISING):
            self._hist.append((now, aim_point[0], aim_point[1], cam[0], cam[1]))
            while self._hist and now - self._hist[0][0] > c.trigger_stable_s:
                self._hist.popleft()
            pts = np.array([[h[1], h[2]] for h in self._hist])
            cams = np.array([[h[3], h[4]] for h in self._hist])
            still = bool(len(pts)) and float(np.max(np.hypot(*(pts - pts.mean(axis=0)).T))) <= c.trigger_stable_radius_px \
                and float(np.max(np.ptp(cams, axis=0))) <= c.trigger_stable_cam_deg
            if not still:                                    # moved: restart the 3 s clock from now
                self._hist.clear()
                self._hist.append((now, aim_point[0], aim_point[1], cam[0], cam[1]))
                self._go(ShotPhase.TRACK, now)
                return
            span = self._hist[-1][0] - self._hist[0][0]
            self.progress = min(span / c.trigger_stable_s, 1.0)
            self._go(ShotPhase.STABILISING, now)
            if span >= c.trigger_stable_s * 0.98:
                # OPEN-LOOP BALLISTIC AIM: the (still) target is at e px from the centre and must appear at the impact point (dx, dy):
                # turn the camera by atan((e - d) / f) on each axis and go straight there - no visual settling, works at any range
                # (close up the impact point can be off-screen; the angle is still exact)
                sol = self.solution(aim_point, cam, frame_center)
                turn_x, turn_y, R, drop = sol.turn_x, sol.turn_y, sol.range_cm, sol.drop_cm
                self.live.update(elevation=sol.elevation_deg)
                self.goto_pose = sol.pose
                self.offset_px, self.last_range_cm = sol.impact_px, R
                self._settled_since, self._last_cam = None, None
                self._go(ShotPhase.AIMING, now)
                log.warning("shot: target still %.1f s -> range %.0f cm, drop %.1f cm -> turn pan %+.2f deg, tilt %+.2f deg and fire",
                            c.trigger_stable_s, R, drop, turn_x, turn_y)
            return

    def _aim_open_loop(self, obs: TargetObservation, cam: Tuple[float, float], now: float) -> None:
        """AIMING: the servos drive to `goto_pose` (pipeline). Fire once they have stopped for AIM_SETTLE_S. Losing sight of the
        target is expected here (the camera turns away from it); only the interlocks / a Friendly abort the shot."""
        c = self.cfg
        if not self.interlock_ok():
            log.info("shot aborted: link / motion interlock")
            self._go(ShotPhase.TRACK, now)
            return
        if c.trigger_inhibit_on_friendly and obs.friendly_present:
            log.info("shot aborted: Friendly in view")
            self._go(ShotPhase.TRACK, now)
            return
        moving = self._last_cam is None or max(abs(cam[0] - self._last_cam[0]), abs(cam[1] - self._last_cam[1])) > 0.02
        self._last_cam = cam
        if moving or now - self._phase_t < 0.15:
            self._settled_since = None
        else:
            self._settled_since = self._settled_since if self._settled_since is not None else now
            if now - self._settled_since >= c.aim_settle_s:
                self._fire(now)
                return
        if now - self._phase_t > c.aim_timeout_s:                   # the servos could not stop (should not happen): shoot anyway
            log.warning("shot: servos still moving after %.1f s - firing at the current angle", c.aim_timeout_s)
            self._fire(now)

    def _conditions(self, obs: TargetObservation, aim_point) -> Tuple[bool, str]:
        c = self.cfg
        if obs.state is not TargetState.TRACKING or not obs.measured or aim_point is None:
            return False, "no fresh measurement of a locked target"
        if obs.conf < c.confidence_threshold:
            return False, "confidence below threshold"
        if c.trigger_inhibit_on_friendly and obs.friendly_present:
            return False, "Friendly in view (inhibit)"
        if not self.interlock_ok():
            return False, "link / motion interlock"
        return True, ""

    def _fire(self, now: float) -> None:
        """Release: trigger straight from the lock (40) to 90 in one move; it stays there (empty) until the operator reloads (F)."""
        if self.seq._emit(self.cfg.trigger_rest_deg):
            self.shots += 1
            self._last_fire = now
            log.warning("TRIGGER FIRED #%d: %.0f -> %.0f deg at range %.0f cm (pose %s) - press R to reload", self.shots,
                        self.cfg.trigger_lock_deg, self.cfg.trigger_rest_deg, self.last_range_cm,
                        "-" if self.goto_pose is None else f"pan {self.goto_pose[0]:.1f} tilt {self.goto_pose[1]:.1f}")
            self._go(ShotPhase.EMPTY, now)

    def abort(self, reason: str) -> None:
        if self.phase in (ShotPhase.AIMING, ShotPhase.STABILISING):
            log.info("shot aborted: %s", reason)
        if self.seq is not None and self.seq.busy:
            self.seq.abort()


# ----------------------------------------------------------------------------------------------- crosshair overlay
def draw_crosshair(frame: np.ndarray, shot: Optional[ShotController], body: Optional[Body], alpha: float = 0.45,
                   show_phase: bool = True) -> None:
    """Thin, semi-transparent reticle: gapped centre cross + ring; the predicted point of impact as a small diamond; the target body's
    centroid and long axis; a ring that fills while the target is held still; the shot phase as small text."""
    import cv2
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    phase = shot.phase if shot is not None else ShotPhase.DISABLED
    # warm cockpit palette (BGR): off-white idle, sand while the target is held still, amber aiming, coral firing
    col = {ShotPhase.AIMING: (61, 179, 242), ShotPhase.FIRING: (77, 96, 229), ShotPhase.STABILISING: (163, 201, 217)}.get(phase, (218, 230, 236))
    ov = frame.copy()
    r, gap, arm = 26, 9, 34
    for (x0, y0, x1, y1) in ((cx - arm - gap, cy, cx - gap, cy), (cx + gap, cy, cx + arm + gap, cy),
                             (cx, cy - arm - gap, cx, cy - gap), (cx, cy + gap, cx, cy + arm + gap)):
        cv2.line(ov, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), r, col, 1, cv2.LINE_AA)
    for k in range(4):                                       # four short ticks on the ring
        a = math.pi / 4 + k * math.pi / 2
        cv2.line(ov, (int(cx + (r - 4) * math.cos(a)), int(cy + (r - 4) * math.sin(a))),
                 (int(cx + (r + 4) * math.cos(a)), int(cy + (r + 4) * math.sin(a))), col, 1, cv2.LINE_AA)
    cv2.circle(ov, (cx, cy), 1, col, -1, cv2.LINE_AA)
    if shot is not None and phase is ShotPhase.STABILISING and shot.progress > 0:
        cv2.ellipse(ov, (cx, cy), (r + 9, r + 9), -90, 0, int(360 * shot.progress), (61, 179, 242), 2, cv2.LINE_AA)
    if shot is not None and phase is not ShotPhase.DISABLED:
        ox, oy = shot.offset_px if shot.aiming else shot.aim.impact_offset_px()[:2]
        px, py = int(cx + ox), int(cy + oy)
        d = 6
        cv2.polylines(ov, [np.array([[px, py - d], [px + d, py], [px, py + d], [px - d, py]], np.int32)], True,
                      (61, 179, 242) if shot.aiming else (128, 141, 150), 1, cv2.LINE_AA)
    if body is not None:
        bx, by = int(body.center[0]), int(body.center[1])
        cv2.circle(ov, (bx, by), 3, (127, 191, 143), -1, cv2.LINE_AA)
        if body.from_mask and body.elongation > 1.3:
            a = math.radians(body.angle_deg)
            L = 22
            cv2.line(ov, (int(bx - L * math.cos(a)), int(by + L * math.sin(a))), (int(bx + L * math.cos(a)), int(by - L * math.sin(a))),
                     (127, 191, 143), 1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, frame, 1.0 - alpha, 0, dst=frame)
    if shot is not None:                                         # target distance, bold, top-right corner
        rng = shot.aim.range_cm(body.length_px) if (body is not None and body.length_px > 6) else None
        dtxt = f"{rng:.0f} cm" if rng is not None else "-- cm"
        font, scale, th = cv2.FONT_HERSHEY_DUPLEX, 1.3, 3
        (tw, tht), _ = cv2.getTextSize(dtxt, font, scale, th)
        org = (w - tw - 18, tht + 18)
        cv2.putText(frame, dtxt, org, font, scale, (0, 0, 0), th + 5, cv2.LINE_AA)
        cv2.putText(frame, dtxt, org, font, scale, (218, 230, 236) if rng is not None else (128, 141, 150), th, cv2.LINE_AA)
    if shot is not None and phase is ShotPhase.LOADING:          # big bold countdown in the centre while loading
        left = max(shot.cfg.trigger_startup_hold_s * (1.0 - shot.progress), 0.0)
        n = str(max(int(math.ceil(left - 1e-6)), 1)) if left > 0 else "0"
        font, scale, th = cv2.FONT_HERSHEY_DUPLEX, 4.0, 10
        (tw, tht), _ = cv2.getTextSize(n, font, scale, th)
        org = (cx - tw // 2, cy + tht // 2)
        cv2.putText(frame, n, org, font, scale, (0, 0, 0), th + 8, cv2.LINE_AA)
        cv2.putText(frame, n, org, font, scale, (218, 230, 236), th, cv2.LINE_AA)
        lab = "LOADING"
        (lw, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
        cv2.putText(frame, lab, (cx - lw // 2, cy + tht // 2 + 46), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(frame, lab, (cx - lw // 2, cy + tht // 2 + 46), cv2.FONT_HERSHEY_DUPLEX, 0.9, (61, 179, 242), 2, cv2.LINE_AA)
    if shot is not None and show_phase:
        txt = phase.value + ("  [MANUAL CONTROL - M]" if shot.manual else ("" if shot.auto else "  [AUTO FIRE OFF - A]")) + (f"  {shot.shots} shot{'s' if shot.shots != 1 else ''}" if shot.shots else "")
        cv2.putText(frame, txt, (cx + r + 14, cy + r + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, txt, (cx + r + 14, cy + r + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
