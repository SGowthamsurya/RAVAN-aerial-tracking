"""Target controller: pixel error -> smooth, limited servo angles.

Replaces the original ``angle -= error/200`` (per-FRAME gain tuned at ~5 FPS, hard 35 px threshold, wrong Y centre).

Pipeline (time-based, so behaviour does not depend on the frame rate):

  bbox centre (px) --pinhole--> angle in the camera frame
        + camera pose at capture time (we know our own commanded angles) --> target in WORLD angles
  --> constant-velocity Kalman filter (position + velocity, outlier-gated)
  --> predict forward over (frame age + servo delay + lead)
  --> error vs. the angle we last commanded --> soft deadband
  --> desired velocity = Kp * error + feedforward_gain * target velocity
  --> speed limit --> acceleration limit --> integrate --> clamp to mechanical limits --> ServoAngles

Why world angles: with the camera mounted on the gimbal, the image position of a target mixes the target's own motion with
our own motion. Filtering in the world frame separates them, which gives (a) zero steady-state lag on a constant-velocity
target through the feed-forward (a plain P law lags by v/Kp), (b) a meaningful prediction when detections drop out, and
(c) immunity to our own motion corrupting the velocity estimate.

The servo angle is the integral of the limited velocity, so the commanded angle is always continuous: a bad detection can
change the velocity by at most ``max_acceleration * dt`` per update.

Conventions (taken from the original code, see docs/AUDIT.md):
    error_x = cx - W/2   (>0: target right of centre)   servo X changes by  direction_x * velocity
    error_y = cy - H/2   (>0: target below centre)      servo Y1 changes by direction_y * velocity
    Y2 follows Y1 through VerticalMechanism (original: Y2 = 180 - Y1).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from config import Config


class ControlError(RuntimeError):
    """A non-finite or otherwise impossible value reached the controller. Treated as a fault by the pipeline."""


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class CameraGeometry:
    width: int
    height: int
    hfov_deg: float

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def center(self) -> Tuple[float, float]:
        return self.width / 2.0, self.height / 2.0

    def pixel_error(self, cx: float, cy: float) -> Tuple[float, float]:
        """error = bounding-box centre - frame centre (the original Y error used (ymin + ymax/2): a precedence bug)."""
        return cx - self.width / 2.0, cy - self.height / 2.0

    def normalized_error(self, cx: float, cy: float) -> Tuple[float, float]:
        ex, ey = self.pixel_error(cx, cy)
        return ex / (self.width / 2.0), ey / (self.height / 2.0)

    def px_to_deg(self, d_px: float) -> float:
        return math.degrees(math.atan2(d_px, self.focal_px))


def box_center(xmin: float, ymin: float, xmax: float, ymax: float) -> Tuple[float, float]:
    return (xmin + xmax) / 2.0, (ymin + ymax) / 2.0


# --------------------------------------------------------------------------- vertical mechanism
@dataclass(frozen=True)
class ServoAngles:
    x: float
    y1: float
    y2: float


class VerticalMechanism:
    """Relationship between the two vertical servos.

    The tilt coordinate is the Y1 angle. ``Y2 = y2_center + s * (Y1 - y1_center) + offset`` with ``s = -1`` for the
    mirrored mechanism of the original code (``angley2 = 180 - angley`` with centres 80/100). Tilt is limited to the
    range in which BOTH servos stay inside their own limits, so one servo can never keep pushing against the other.
    """

    def __init__(self, cfg: Config) -> None:
        self.y1_min, self.y1_max, self.y1_center = cfg.servo_y1_min, cfg.servo_y1_max, cfg.servo_y1_center
        self.y2_min, self.y2_max, self.y2_center = cfg.servo_y2_min, cfg.servo_y2_max, cfg.servo_y2_center
        self.sign = -1.0 if cfg.servo_y2_invert else 1.0
        self.offset = cfg.servo_y2_offset_deg
        a = self.sign
        b = self.y2_center - self.sign * self.y1_center + self.offset          # y2 = a*t + b
        t1, t2 = (self.y2_min - b) / a, (self.y2_max - b) / a
        lo, hi = max(self.y1_min, min(t1, t2)), min(self.y1_max, max(t1, t2))
        if lo > hi:
            raise ValueError("Y1 and Y2 limits leave no common tilt range; check SERVO_Y*_MIN/MAX/CENTER/INVERT/OFFSET")
        self.tilt_min, self.tilt_max = lo, hi
        if not (lo <= self.y1_center <= hi):
            raise ValueError(f"neutral pose (Y1={self.y1_center}) is outside the common tilt range {lo:.1f}..{hi:.1f}")

    def y2_for(self, y1: float) -> float:
        return self.y2_center + self.sign * (y1 - self.y1_center) + self.offset

    def clamp_tilt(self, tilt: float) -> float:
        return min(max(tilt, self.tilt_min), self.tilt_max)

    def angles_for_tilt(self, tilt: float) -> Tuple[float, float]:
        t = self.clamp_tilt(tilt)
        y2 = min(max(self.y2_for(t), self.y2_min), self.y2_max)    # numerical guard only; t is already inside the range
        return t, y2


# --------------------------------------------------------------------------- filters / helpers
class CVKalman1D:
    """Constant-velocity Kalman filter for one axis (state: position, velocity). Pure floats, ~1 us per call.

    ``accel_noise`` is the standard deviation of the unmodelled target acceleration, ``meas_noise`` the measurement
    standard deviation, both in the units of the quantity being filtered.
    """

    def __init__(self, accel_noise: float, meas_noise: float) -> None:
        self.q = accel_noise ** 2
        self.r = meas_noise ** 2
        self.p = 0.0
        self.v = 0.0
        self._P = [[1e6, 0.0], [0.0, 1e6]]
        self.initialised = False

    def reset(self, pos: float, vel_std: float = 30.0) -> None:
        self.p, self.v = pos, 0.0
        self._P = [[self.r, 0.0], [0.0, vel_std ** 2]]
        self.initialised = True

    def predict(self, dt: float) -> None:
        if not self.initialised or dt <= 0:
            return
        P = self._P
        dt2 = dt * dt
        self.p += self.v * dt
        p00 = P[0][0] + dt * (P[0][1] + P[1][0]) + dt2 * P[1][1] + self.q * dt2 * dt2 / 4.0
        p01 = P[0][1] + dt * P[1][1] + self.q * dt2 * dt / 2.0
        p11 = P[1][1] + self.q * dt2
        self._P = [[p00, p01], [p01, p11]]

    def innovation_std(self) -> float:
        return math.sqrt(self._P[0][0] + self.r)

    def vel_std(self) -> float:
        """Standard deviation of the velocity estimate (large right after a (re)start, then settles)."""
        return math.sqrt(max(self._P[1][1], 0.0))

    def update(self, z: float) -> None:
        if not self.initialised:
            self.reset(z)
            return
        P = self._P
        s = P[0][0] + self.r
        k0, k1 = P[0][0] / s, P[0][1] / s
        y = z - self.p
        self.p += k0 * y
        self.v += k1 * y
        p00 = (1 - k0) * P[0][0]
        p01 = (1 - k0) * P[0][1]
        p11 = P[1][1] - k1 * P[0][1]
        self._P = [[p00, p01], [p01, p11]]


def soft_deadband(e: float, db: float) -> float:
    """0 inside the band, then continuous (no jump at the edge): sign(e) * max(0, |e| - db)."""
    if e > db:
        return e - db
    if e < -db:
        return e + db
    return 0.0


def limit_velocity(v: float, v_des: float, a_max: float, dt: float) -> float:
    dv = v_des - v
    step = a_max * dt
    return v + (step if dv > step else (-step if dv < -step else dv))


class _Axis:
    """One servo axis integrator: velocity-limited, acceleration-limited, clamped, with anti-windup."""

    def __init__(self, angle: float, lo: float, hi: float) -> None:
        self.angle = angle
        self.lo, self.hi = lo, hi
        self.vel = 0.0

    def step(self, v_des: float, v_max: float, a_max: float, dt: float) -> bool:
        """Advance one step. Returns True if the mechanical limit clipped the motion."""
        v_des = min(max(v_des, -v_max), v_max)
        self.vel = limit_velocity(self.vel, v_des, a_max, dt)
        new = self.angle + self.vel * dt
        clipped = False
        if new > self.hi:
            new, self.vel, clipped = self.hi, 0.0, True            # anti-windup: kill velocity at the stop
        elif new < self.lo:
            new, self.vel, clipped = self.lo, 0.0, True
        self.angle = new
        return clipped


@dataclass
class ControlOutput:
    angles: ServoAngles
    err_px: Tuple[float, float]               # raw bbox-centre minus frame-centre (display / debug)
    err_deg: Tuple[float, float]              # predicted world error after deadband handling (what the P term sees)
    velocity_deg_s: Tuple[float, float]       # servo velocities actually applied
    target_vel_deg_s: Tuple[float, float]     # filtered target angular velocity (world frame, right/down positive)
    in_deadband: bool
    saturated: bool
    holding: Tuple[bool, bool] = (False, False)   # stationary hold active (x, y)


class TargetController:
    """Turns target measurements into servo angles. One instance per rig; not thread-safe (vision thread only)."""

    PARK_SPEED_FRACTION = 0.5
    VELOCITY_DEADBAND_DEG_S = 1.5
    GATE_DEG = 8.0                 # innovation larger than this is an outlier (~25 frames of motion at 30 deg/s)
    GATE_MAX_CONSECUTIVE = 3       # ... unless it persists: then the target really jumped, accept it
    MIN_UPDATES_FOR_FEEDFORWARD = 5
    VELOCITY_SIGMAS = 1.5          # feed a velocity forward only beyond this many sigma of its own uncertainty
    HOLD_MAX_NET_DEG = 1.0         # stationary hold: the axis must not have travelled more than this over the entry window

    def __init__(self, cfg: Config, geometry: CameraGeometry) -> None:
        self.cfg = cfg
        self.geo = geometry
        self.mech = VerticalMechanism(cfg)
        self._x = _Axis(cfg.servo_x_center, cfg.servo_x_min, cfg.servo_x_max)
        self._y = _Axis(cfg.servo_y1_center, self.mech.tilt_min, self.mech.tilt_max)
        meas_deg = abs(self.geo.px_to_deg(cfg.kalman_measurement_noise_px))
        self._kx = self._make_filter(cfg, meas_deg)
        self._ky = self._make_filter(cfg, meas_deg)
        self._last_cap: Optional[float] = None
        self._last_age = 0.05
        self._last_now: Optional[float] = None
        self._outliers = 0
        self._n_updates = 0                     # measurements absorbed since the filter was (re)started
        self._hold = [False, False]             # stationary hold per axis (x, y)
        self._hold_win: Tuple[Deque[Tuple[float, float]], Deque[Tuple[float, float]]] = (deque(), deque())   # (error px, axis angle)
        self._hold_out = [0, 0]
        self._last_meas_px = (0.0, 0.0)         # pixel error of the last MEASURED frame (exit-path pursuit decides from it)
        self._was_lost = False                  # the next measurement is a RE-ACQUISITION (rebase the filter instead of gating it)
        self._last_meas_now: Optional[float] = None
        self._aim_off_px = (0.0, 0.0)          # where the target should sit relative to the image centre (shot aiming), px
        self._fine_x = False                   # shot aiming: pan fine-centres (hold off) until the target is close, then holds again
        self._meas_hist: Deque[Tuple[float, float, float]] = deque(maxlen=40)   # (t_capture, world x, world y) of recent measurements
        self._search_start: Optional[Tuple[float, float]] = None
        self._phase = ""
        self._pursuit: Optional[Tuple[float, Tuple[float, float], Tuple[float, float], Tuple[bool, bool]]] = None   # (t0, p0, v0, axes)
        self._hist: Deque[Tuple[float, float, float]] = deque(maxlen=512)   # (t_now, cam_right_deg, cam_down_deg)
        self._push_pose(0.0)

    # ------------------------------------------------------------------ pose bookkeeping
    def _cam_pose(self) -> Tuple[float, float]:
        """Camera pointing (right, down) in degrees relative to the neutral pose, from the last commanded angles."""
        c = self.cfg
        return (c.servo_x_direction * (self._x.angle - c.servo_x_center),
                c.servo_y_direction * (self._y.angle - c.servo_y1_center))

    def _push_pose(self, t: float) -> None:
        self._hist.append((t, *self._cam_pose()))

    def _pose_at(self, t: float) -> Tuple[float, float]:
        h = self._hist
        if t <= h[0][0]:
            return h[0][1], h[0][2]
        for i in range(len(h) - 1, 0, -1):
            t1, a1, b1 = h[i]
            if t1 <= t:
                return a1, b1
            t0, a0, b0 = h[i - 1]
            if t0 <= t:
                w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                return a0 + w * (a1 - a0), b0 + w * (b1 - b0)
        return h[-1][1], h[-1][2]

    # ------------------------------------------------------------------ state
    @property
    def angles(self) -> ServoAngles:
        y1, y2 = self.mech.angles_for_tilt(self._y.angle)
        return self._checked(ServoAngles(self._x.angle, y1, y2))

    def sync_to(self, x: float, y1: float) -> None:
        """Adopt the physical servo position (e.g. from Arduino telemetry after a (re)connect)."""
        self._x.angle = min(max(x, self._x.lo), self._x.hi)
        self._y.angle = self.mech.clamp_tilt(y1)
        self._x.vel = self._y.vel = 0.0
        self._hist.clear()
        self._push_pose(self._last_now if self._last_now is not None else 0.0)
        self.reset_target()

    def reset_target(self) -> None:
        """Forget the measurement filter (new target / target lost). Servo angles are kept; velocity decays."""
        self._kx.initialised = self._ky.initialised = False
        self._last_cap = None
        self._outliers = 0
        self._n_updates = 0
        self._hold = [False, False]
        for w in self._hold_win:
            w.clear()
        self._hold_out = [0, 0]

    @staticmethod
    def _make_filter(cfg: Config, meas_deg: float):
        """PREDICTOR: 'cv' = the prototype's constant-velocity Kalman filter; 'imm' = Interacting Multiple Model filter (STILL + CV),
        chosen on 28k real recorded frames (scripts/eval_predictors.py): forecast error 0.23 s ahead 5.39 -> 4.81 deg RMS."""
        if cfg.predictor == "imm":
            from predictors import IMM1D
            return IMM1D(meas_deg, q_cv=cfg.imm_q_cv, models="still,cv", p_stay=cfg.imm_p_stay, damp_tau=cfg.predict_damp_tau_s)
        return CVKalman1D(cfg.kalman_accel_noise, meas_deg)

    def _forecast(self, k, h: float) -> float:
        """Where the target will be h seconds from its filtered position. The velocity is assumed to DECAY with PREDICT_DAMP_TAU_S
        (hand-moved rockets stop and reverse; a straight-line forecast overshoots them), 0 = straight line."""
        if hasattr(k, "predict_ahead"):
            return k.predict_ahead(h)
        tau = self.cfg.predict_damp_tau_s
        return k.p + (k.v * tau * (1.0 - math.exp(-h / tau)) if tau > 0 else k.v * h)

    def _hold_axis(self, i: int, e_px: float, v_target: float, measured: bool) -> bool:
        """Stationary hold with hysteresis.

        LOCK when, over the last HOLD_ENTER_FRAMES measured frames, the AVERAGE error is inside HOLD_ENTER_PX and the axis made no net
        progress (< HOLD_MAX_NET_DEG): the target is centred and still. Averaging is what catches the small delay-induced wobble around a
        still target (it averages to ~0 and goes nowhere) that an instantaneous |error| test never sees; a genuinely moving target makes the
        axis travel, so it is not locked. UNLOCK only when the target leaves HOLD_EXIT_PX or its filtered speed (measured with the camera
        still, so it is the target's own) exceeds HOLD_MAX_TARGET_SPEED_DEG_S, for HOLD_EXIT_FRAMES in a row. Coasting never changes it."""
        c = self.cfg
        if not c.hold_enabled:
            return False
        if measured:
            ax = self._x if i == 0 else self._y
            win = self._hold_win[i]
            if self._hold[i]:
                moving = abs(e_px) > c.hold_exit_px or abs(v_target) > c.hold_max_target_speed_deg_s
                self._hold_out[i] = self._hold_out[i] + 1 if moving else 0
                if self._hold_out[i] >= c.hold_exit_frames:
                    self._hold[i] = False
                    win.clear()
            else:
                win.append((e_px, ax.angle))
                while len(win) > c.hold_enter_frames:
                    win.popleft()
                if len(win) == c.hold_enter_frames:
                    mean_e = sum(e for e, _ in win) / len(win)
                    if abs(mean_e) < c.hold_enter_px and abs(win[-1][1] - win[0][1]) < self.HOLD_MAX_NET_DEG:
                        self._hold[i], self._hold_out[i] = True, 0
                        win.clear()
        return self._hold[i]

    def _dt_now(self, t_now: float) -> float:
        dt = 1.0 / 30.0 if self._last_now is None else t_now - self._last_now
        self._last_now = t_now
        if not math.isfinite(dt):
            raise ControlError(f"non-finite dt {dt}")
        return min(max(dt, 1e-3), self.cfg.control_max_dt_s)

    def _checked(self, a: ServoAngles) -> ServoAngles:
        for name, v in (("x", a.x), ("y1", a.y1), ("y2", a.y2)):
            if not math.isfinite(v):
                raise ControlError(f"non-finite servo angle {name}={v}")
        c = self.cfg
        if not (c.servo_x_min <= a.x <= c.servo_x_max and c.servo_y1_min <= a.y1 <= c.servo_y1_max
                and c.servo_y2_min <= a.y2 <= c.servo_y2_max):
            raise ControlError(f"servo angle outside configured limits: {a}")      # cannot happen unless a bug exists
        return a

    # ------------------------------------------------------------------ control
    def update(self, cx: float, cy: float, t_capture: float, t_now: Optional[float] = None) -> ControlOutput:
        """New measurement: bounding-box centre in camera pixels, frame captured at ``t_capture``, processed at ``t_now``."""
        t_now = t_capture if t_now is None else t_now
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(t_capture) and math.isfinite(t_now)):
            raise ControlError(f"non-finite measurement ({cx}, {cy}, {t_capture}, {t_now})")
        cfg = self.cfg
        ex_px, ey_px = self.geo.pixel_error(cx, cy)
        pose_x, pose_y = self._pose_at(t_capture - cfg.servo_delay_s)        # where the camera really pointed
        meas_x = pose_x + self.geo.px_to_deg(ex_px)
        meas_y = pose_y + self.geo.px_to_deg(ey_px)

        dt_cap = 0.0 if self._last_cap is None else max(t_capture - self._last_cap, 0.0)
        self._last_cap = max(t_capture, self._last_cap) if self._last_cap is not None else t_capture
        self._last_age = max(t_now - t_capture, 0.0)
        self._last_meas_now = t_now
        self._meas_hist.append((t_capture, meas_x, meas_y))
        self._last_meas_px = (ex_px, ey_px)
        self._pursuit = None
        for k in (self._kx, self._ky):
            k.predict(dt_cap)
        # outlier gate (one wild detection must not drag the filter); a persistent jump is accepted as real
        gate = max(self.GATE_DEG, 5.0 * self._kx.innovation_std())
        if self._was_lost and not self.cfg.keep_filter_when_lost and not (self._pursuit is not None and self._phase == "pursue"):
            # re-acquired after STOPPING: restart the motion filter (its velocity is stale). Re-acquired while following the predicted
            # path: keep it - it was right (restarting it there cost ~1 deg of tracking error in simulation)
            self._kx.initialised = self._ky.initialised = False
            self._n_updates = 0
        elif self._was_lost and self._kx.initialised and (abs(meas_x - self._kx.p) > gate or abs(meas_y - self._ky.p) > gate):
            # re-acquired somewhere else (after a pursuit / search): move the filter there but KEEP its velocity and motion mode
            for k, z in ((self._kx, meas_x), (self._ky, meas_y)):
                if hasattr(k, "rebase"):
                    k.rebase(z)
                else:
                    k.p = z
        self._was_lost = False
        if self._kx.initialised and (abs(meas_x - self._kx.p) > gate or abs(meas_y - self._ky.p) > gate) \
                and self._outliers < self.GATE_MAX_CONSECUTIVE:
            self._outliers += 1
        else:
            if self._outliers >= self.GATE_MAX_CONSECUTIVE:
                self._kx.initialised = self._ky.initialised = False
                self._n_updates = 0
            self._outliers = 0
            self._kx.update(meas_x)
            self._ky.update(meas_y)
            self._n_updates += 1
        return self._drive(t_now, ex_px, ey_px, t_now - t_capture, measured=True)

    def coast(self, t_now: float) -> ControlOutput:
        """No measurement this frame: keep following the filter's prediction (the caller limits how long).

        The filter lives on the capture timeline, so coasting advances it to a *virtual* capture time
        (now - last observed frame age); the next real measurement then continues seamlessly.
        """
        if self._last_meas_now is not None and t_now - self._last_meas_now > self.cfg.control_coast_s:
            # the TRACKER still holds the lock (COAST_TIME_S), but driving on the raw prediction for that long overshoots a target that
            # stopped or reversed: switch to the decaying predicted-path pursuit (moving target) or stop (still target)
            out = self.lost(t_now)
            return out if out is not None else ControlOutput(self.angles, (0.0, 0.0), (0.0, 0.0), (self._x.vel, self._y.vel),
                                                             (0.0, 0.0), True, False)
        if self._last_cap is not None:
            virtual_cap = t_now - self._last_age
            dt_cap = max(virtual_cap - self._last_cap, 0.0)
            self._last_cap = max(virtual_cap, self._last_cap)
            for k in (self._kx, self._ky):
                k.predict(dt_cap)
        return self._drive(t_now, 0.0, 0.0, self._last_age)

    def _drive(self, t_now: float, ex_px: float, ey_px: float, frame_age: float, measured: bool = False) -> ControlOutput:
        cfg = self.cfg
        dt = self._dt_now(t_now)
        if not self._kx.initialised:
            return self._bleed(dt, t_now)
        horizon = max(frame_age, 0.0) + cfg.servo_delay_s + cfg.prediction_lead_s
        ax, ay = self._cam_pose()
        px = self._kx.p + _clamp(self._forecast(self._kx, horizon) - self._kx.p, cfg.max_prediction_deg)
        py = self._ky.p + _clamp(self._forecast(self._ky, horizon) - self._ky.p, cfg.max_prediction_deg)
        ox, oy = self.geo.px_to_deg(self._aim_off_px[0]), self.geo.px_to_deg(self._aim_off_px[1])
        err_x, err_y = px - ax - ox, py - ay - oy                             # world error vs the angle we last commanded (minus aim offset)
        # shot aiming: ONLY an axis that actually has an impact-point offset fine-centres (small deadband, no hold); an axis with no
        # offset (the pan, normally) keeps its deadband and stationary hold - releasing it made the pan hunt at long range
        aim_x, aim_y = self._aim_off_px[0] != 0.0 or self._fine_x, self._aim_off_px[1] != 0.0
        db_x = self.geo.px_to_deg(cfg.deadband_x)                         # pan never uses the tight deadband (it made it hunt)
        db_y = self.geo.px_to_deg(cfg.aim_deadband_px if aim_y else cfg.deadband_y)
        ex, ey = soft_deadband(err_x, db_x), soft_deadband(err_y, db_y)
        # a velocity is only fed forward when it is statistically significant: |v| must exceed its own uncertainty
        # (right after a track starts sigma_v is 3-8 deg/s, so noise cannot twitch the servo; it settles to ~2.8 deg/s)
        # ... and not at all until the filter has seen a few measurements (velocity is meaningless after 1-4 updates)
        if self._n_updates >= self.MIN_UPDATES_FOR_FEEDFORWARD:
            vtx = soft_deadband(self._kx.v, max(self.VELOCITY_DEADBAND_DEG_S, self.VELOCITY_SIGMAS * self._kx.vel_std()))
            vty = soft_deadband(self._ky.v, max(self.VELOCITY_DEADBAND_DEG_S, self.VELOCITY_SIGMAS * self._ky.vel_std()))
        else:
            vtx = vty = 0.0
        cam_vx = self._fast_law(cfg.kp_x * (cfg.aim_fine_kp_scale if aim_x else 1.0), ex, vtx)   # desired camera velocity (right +)
        cam_vy = self._fast_law(cfg.kp_y, ey, vty)                           # (down +)
        hold_x = False if aim_x else self._hold_axis(0, ex_px, self._kx.v, measured)
        hold_y = False if aim_y else self._hold_axis(1, ey_px, self._ky.v, measured)
        if hold_x or not cfg.servo_x_enabled:                                # tilt-only: X holds still (it parks at SERVO_X_CENTER)
            cam_vx = 0.0
        if hold_y:
            cam_vy = 0.0
        sat_x = self._x.step(cfg.servo_x_direction * cam_vx, cfg.max_servo_speed, cfg.max_servo_acceleration, dt)
        sat_y = self._y.step(cfg.servo_y_direction * cam_vy, cfg.max_servo_speed, cfg.max_servo_acceleration, dt)
        self._push_pose(t_now)
        return ControlOutput(
            angles=self.angles, err_px=(ex_px, ey_px), err_deg=(ex, ey),
            velocity_deg_s=(self._x.vel, self._y.vel), target_vel_deg_s=(self._kx.v, self._ky.v),
            in_deadband=(ex == 0.0 and ey == 0.0 and vtx == 0.0 and vty == 0.0), saturated=sat_x or sat_y, holding=(hold_x, hold_y))

    def _fast_law(self, kp: float, e: float, v: float) -> float:
        """kp*e + ff(|v|)*v + boost for large errors.

        ff rises from FEEDFORWARD_GAIN to FEEDFORWARD_GAIN_FAST as the target's speed goes from FAST_SPEED_LO to FAST_SPEED_HI deg/s, so a
        slow / still target keeps the calm gain (a high constant ff made the loop hunt through the 0.2 s camera delay) while a fast one is
        chased hard. KP_BOOST adds gain only on the part of the error beyond BOOST_ERROR_DEG (target near the frame edge)."""
        c = self.cfg
        span = max(c.fast_speed_hi_deg_s - c.fast_speed_lo_deg_s, 1e-6)
        w = min(max((abs(v) - c.fast_speed_lo_deg_s) / span, 0.0), 1.0)
        ff = c.feedforward_gain + w * (c.feedforward_gain_fast - c.feedforward_gain)
        boost = c.kp_boost * math.copysign(max(abs(e) - c.boost_error_deg, 0.0), e)
        return kp * e + ff * v + boost

    def _bleed(self, dt: float, t_now: float) -> ControlOutput:
        cfg = self.cfg
        self._x.step(0.0, cfg.max_servo_speed, cfg.max_servo_acceleration, dt)
        self._y.step(0.0, cfg.max_servo_speed, cfg.max_servo_acceleration, dt)
        self._push_pose(t_now)
        return ControlOutput(self.angles, (0.0, 0.0), (0.0, 0.0), (self._x.vel, self._y.vel), (0.0, 0.0), True, False)

    def lost(self, t_now: float) -> Optional[ControlOutput]:
        """Target lost (tracker TARGET_LOST / REACQUIRING). PATH PREDICTION behaviour, in phases:

        1. PURSUE  - if the target was MOVING (filtered speed > PURSUIT_MIN_SPEED_DEG_S on an axis) when it vanished - at the frame edge
                     going outward, or mid-frame (PURSUIT_MID_FRAME: usually motion blur) - follow its PREDICTED PATH: the filtered position
                     extrapolated with a velocity decaying with PURSUIT_TAU_S, at most PURSUIT_MAX_DEG, for PURSUIT_TIME_S.
        2. SEARCH  - not found yet: keep sweeping in the DIRECTION IT WENT at SEARCH_SPEED_DEG_S for SEARCH_TIME_S / SEARCH_MAX_DEG (or to
                     the mechanical limit).
        3. STOP    - hold position. The motion filter is NOT reset while the tracker is still re-acquiring, so a re-acquired target
                     continues on its predicted path instead of restarting from "still" (that reset made the first live test lose the
                     rocket 64 times). While pursuing / searching the tracker accepts the target anywhere in the frame (`pursuing`).
        A target that was still / slow when it vanished just stops (no wandering). Returns None when stopped."""
        c = self.cfg
        self._was_lost = True
        if self._pursuit is None:
            if not c.pursuit_enabled or not self._kx.initialised:
                return self._stop(t_now)
            half = (self.geo.width / 2.0, self.geo.height / 2.0)
            vs = (self._kx.v, self._ky.v)
            axes = []
            for i in range(2):
                e = self._last_meas_px[i]
                enabled = i == 1 or c.servo_x_enabled
                moving = abs(vs[i]) > c.pursuit_min_speed_deg_s
                # where the target should be in the image NOW (+ PURSUIT_LOOKAHEAD_S) if it kept its velocity. Re-evaluated every lost
                # frame: a fast flight lost to motion blur mid-frame soon projects out of the frame -> pursue; a target that stopped
                # mid-frame is re-detected before that happens (re-acquisition cancels all of this)
                since = max(t_now - self._last_meas_now, 0.0) if (self._last_meas_now is not None and c.pursuit_redecide) else 0.0
                e_pred = e + vs[i] * (since + c.pursuit_lookahead_s) * self.geo.focal_px * math.pi / 180.0
                at_edge = abs(e) > c.pursuit_edge_fraction * half[i] and e * vs[i] > 0          # last seen near the edge, going out
                # lost mid-frame (motion blur): pursue only a SUSTAINED motion (a flight) that by now has left the frame - a hand
                # reversal changes velocity sharply and is NOT followed (that made hand-moved tracking worse in simulation)
                flying = self._sustained(i + 1, vs[i]) and abs(e_pred) > c.pursuit_edge_fraction * half[i] and e_pred * vs[i] > 0
                outward_at_edge = at_edge or flying
                axes.append(enabled and moving and (outward_at_edge or c.pursuit_mid_frame))
            if not any(axes):
                return self._stop(t_now)
            age = max(t_now - (self._last_cap if self._last_cap is not None else t_now), 0.0)
            p0 = (self._kx.p + self._kx.v * age, self._ky.p + self._ky.v * age)
            self._pursuit = (t_now, p0, vs, (axes[0], axes[1]))
            self._search_start = None
        t0, p0, v0, axes = self._pursuit
        dt_p = t_now - t0
        if dt_p > c.pursuit_time_s + (c.search_time_s if c.search_enabled else 0.0):
            self._phase = "stopped"
            return self._stop(t_now)
        dt = self._dt_now(t_now)
        ax, ay = self._cam_pose()
        cam_v = [0.0, 0.0]
        if dt_p <= c.pursuit_time_s:                                   # 1. follow the predicted path
            self._phase = "pursue"
            tau = c.pursuit_tau_s
            decay = math.exp(-dt_p / tau)
            for i, (p_start, v_start, cur) in enumerate(((p0[0], v0[0], ax), (p0[1], v0[1], ay))):
                if not axes[i]:
                    continue
                raw = v_start * tau * (1.0 - decay)
                p = p_start + _clamp(raw, c.pursuit_max_deg)
                v = v_start * decay if abs(raw) < c.pursuit_max_deg else 0.0
                cam_v[i] = (c.kp_x if i == 0 else c.kp_y) * (p - cur) + v
        else:                                                          # 2. sweep onward in the direction it went
            self._phase = "search"
            if self._search_start is None:
                self._search_start = (ax, ay)
            if math.hypot(ax - self._search_start[0], ay - self._search_start[1]) < c.search_max_deg:
                n = math.hypot(v0[0] if axes[0] else 0.0, v0[1] if axes[1] else 0.0) or 1.0
                speed = min(max(c.search_speed_deg_s, n), c.max_servo_speed)       # at least SEARCH_SPEED, as fast as the target went
                cam_v = [speed * v0[i] / n if axes[i] else 0.0 for i in range(2)]
        self._x.step(c.servo_x_direction * cam_v[0], c.max_servo_speed, c.max_servo_acceleration, dt)
        self._y.step(c.servo_y_direction * cam_v[1], c.max_servo_speed, c.max_servo_acceleration, dt)
        self._push_pose(t_now)
        return ControlOutput(self.angles, (0.0, 0.0), (0.0, 0.0), (self._x.vel, self._y.vel), v0, False, False)

    def _sustained(self, col: int, v_now: float) -> bool:
        """Was the motion on this axis steady over the last SUSTAINED_WINDOW_S (same direction, similar speed in both halves)?"""
        h = list(self._meas_hist)
        if len(h) < 6:
            return False
        t_end = h[-1][0]
        w = [r for r in h if r[0] >= t_end - self.cfg.sustained_window_s]
        if len(w) < 6:
            return False
        mid = len(w) // 2
        def slope(seg):
            dt = seg[-1][0] - seg[0][0]
            return (seg[-1][col] - seg[0][col]) / dt if dt > 1e-3 else 0.0
        v1, v2 = slope(w[:mid + 1]), slope(w[mid:])
        if v1 * v2 <= 0 or v2 * v_now <= 0:
            return False
        return min(abs(v1), abs(v2)) / max(abs(v1), abs(v2)) >= self.cfg.sustained_ratio

    def _stop(self, t_now: float) -> None:
        """Decelerate to a stop WITHOUT forgetting the motion filter: the pursue decision is re-evaluated every lost frame from it.
        (Resetting here made a blur-lost fast flight unrecoverable: no velocity was left to predict where it went.)"""
        if self.cfg.reset_filter_on_stop:
            self.reset_target()
        self._bleed(self._dt_now(t_now), t_now)
        return None

    def set_fine_x(self, on: bool) -> None:
        """Shot aiming: let the pan fine-centre (hold off, small deadband) - switched with hysteresis by the shot controller."""
        if on != self._fine_x:
            self._fine_x = on
            self._hold_win[0].clear()
            self._hold[0] = False

    def set_aim_offset_px(self, dx: float, dy: float) -> None:
        """Hold the target at (centre + dx, centre + dy) instead of the image centre (shot aiming: the predicted point of impact)."""
        if (dx, dy) != self._aim_off_px:
            for i, (new, old) in enumerate(((dx, self._aim_off_px[0]), (dy, self._aim_off_px[1]))):
                if new != old:                           # only an axis whose set-point moved must re-qualify its hold
                    self._hold_win[i].clear()
                    self._hold[i] = False
            self._aim_off_px = (dx, dy)

    @property
    def pursuing(self) -> bool:
        """True while the lost target's predicted path is followed / searched (the tracker then re-acquires anywhere in the frame)."""
        return self._pursuit is not None

    @property
    def lost_phase(self) -> str:
        return self._phase if self._pursuit is not None else ""

    def hold(self, t_now: float) -> ServoAngles:
        """Stop smoothly where we are and forget the target filter."""
        self.reset_target()
        self._pursuit = None
        self._was_lost = False
        self._bleed(self._dt_now(t_now), t_now)
        return self.angles

    def goto(self, x: float, y1: float, t_now: float, speed_deg_s: Optional[float] = None) -> Tuple[ServoAngles, bool]:
        """Drive straight to absolute servo angles (open-loop shot aim), fast but acceleration-limited; clamped to the limits."""
        cfg = self.cfg
        self.reset_target()
        dt = self._dt_now(t_now)
        vmax = min(speed_deg_s, cfg.max_servo_speed) if speed_deg_s else cfg.max_servo_speed * 0.6
        arrived = True
        for axis, target in ((self._x, min(max(x, cfg.servo_x_min), cfg.servo_x_max)), (self._y, self.mech.clamp_tilt(y1))):
            err = target - axis.angle
            if abs(err) < 0.1:
                axis.angle, axis.vel = target, 0.0
                continue
            arrived = False
            v_stop = math.sqrt(2.0 * cfg.max_servo_acceleration * abs(err)) * 0.7
            axis.step(math.copysign(min(vmax, v_stop, 6.0 * abs(err) + 1.0), err), vmax, cfg.max_servo_acceleration, dt)
        self._push_pose(t_now)
        return self.angles, arrived

    def servo_pose_at_capture(self, t_capture: float) -> Tuple[float, float]:
        """(X, Y1) servo angles the camera really had when a frame was captured (command history, SERVO_DELAY_S behind)."""
        c = self.cfg
        right, down = self._pose_at(t_capture - c.servo_delay_s)
        return c.servo_x_center + c.servo_x_direction * right, c.servo_y1_center + c.servo_y_direction * down

    def clamp_pose(self, x: float, y1: float) -> Tuple[float, float]:
        """The nearest reachable (X, Y1) servo pose."""
        return min(max(x, self.cfg.servo_x_min), self.cfg.servo_x_max), self.mech.clamp_tilt(y1)

    def move_toward_center(self, t_now: float) -> Tuple[ServoAngles, bool]:
        """Smoothly drive to the neutral pose (park / return-to-centre). Returns (angles, arrived)."""
        cfg = self.cfg
        self.reset_target()
        dt = self._dt_now(t_now)
        vmax = cfg.max_servo_speed * self.PARK_SPEED_FRACTION
        arrived = True
        for axis, target in ((self._x, cfg.servo_x_center), (self._y, self.mech.clamp_tilt(cfg.servo_y1_center))):
            err = target - axis.angle
            if abs(err) < 0.25:
                axis.angle, axis.vel = target, 0.0
                continue
            arrived = False
            v_stop = math.sqrt(2.0 * cfg.max_servo_acceleration * abs(err)) * 0.7   # can still stop in the remaining distance
            v_des = math.copysign(min(vmax, v_stop, 4.0 * abs(err) + 1.0), err)
            axis.step(v_des, vmax, cfg.max_servo_acceleration, dt)
        self._push_pose(t_now)
        return self.angles, arrived

    @property
    def velocity_deg_s(self) -> Tuple[float, float]:
        return self._x.vel, self._y.vel

    @property
    def settled(self) -> bool:
        return abs(self._x.vel) < 0.5 and abs(self._y.vel) < 0.5


def _clamp(v: float, limit: float) -> float:
    return min(max(v, -limit), limit)
