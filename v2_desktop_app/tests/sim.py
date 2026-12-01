"""Closed-loop gimbal simulation used by the controller tests and scripts/tune_sim.py.

SIMULATION ONLY: the plant parameters (latency, servo lag, slew) are assumptions, not measurements of the real rig.

Model: camera on the pan/tilt platform (eye-in-hand). The target has world angles (azimuth right, elevation down).
Camera pose follows the *physical* servo angles through the same sign convention the controller uses. Measurements are
delayed (exposure + USB + inference), commands are delayed (serial), the servo is first-order with a slew limit.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from config import Config
from controller import CameraGeometry, TargetController


@dataclass
class Trace:
    t: List[float] = field(default_factory=list)
    err_x: List[float] = field(default_factory=list)       # TRUE angular error, deg (target right of axis > 0)
    err_y: List[float] = field(default_factory=list)       # TRUE angular error, deg (target below axis > 0)
    cmd_x: List[float] = field(default_factory=list)
    cmd_y1: List[float] = field(default_factory=list)
    cmd_y2: List[float] = field(default_factory=list)
    visible: List[bool] = field(default_factory=list)


class GimbalSim:
    def __init__(self, cfg: Config, fps: float = 30.0, meas_latency: float = 0.08, cmd_latency: float = 0.02,
                 servo_tau: float = 0.06, slew_dps: float = 240.0, pixel_noise: float = 0.0, seed: int = 1,
                 geometry: Optional[CameraGeometry] = None) -> None:
        self.cfg = cfg
        self.geo = geometry or CameraGeometry(cfg.camera_width, cfg.camera_height, cfg.camera_hfov_deg)
        self.ctrl = TargetController(cfg, self.geo)
        self.fps, self.meas_latency, self.cmd_latency = fps, meas_latency, cmd_latency
        self.servo_tau, self.slew = servo_tau, slew_dps
        self.noise = pixel_noise
        self.rng = random.Random(seed)
        self.theta_x = cfg.servo_x_center
        self.theta_y = cfg.servo_y1_center
        self._cmd_x, self._cmd_y = self.theta_x, self.theta_y
        self._cmd_queue: List[Tuple[float, float, float]] = []
        self._pose_hist: List[Tuple[float, float, float]] = []      # (t, camera_az, camera_el)

    def cam_pose(self) -> Tuple[float, float]:
        c = self.cfg
        return (c.servo_x_direction * (self.theta_x - c.servo_x_center),
                c.servo_y_direction * (self.theta_y - c.servo_y1_center))

    def _pose_at(self, t: float) -> Tuple[float, float]:
        for ts, az, el in reversed(self._pose_hist):
            if ts <= t:
                return az, el
        return self._pose_hist[0][1], self._pose_hist[0][2]

    def run(self, target: Callable[[float], Tuple[float, float]], duration: float,
            drop: Optional[Callable[[float], bool]] = None, outlier: Optional[Callable[[float], Optional[Tuple[float, float]]]] = None,
            ) -> Trace:
        """target(t) -> (azimuth_deg_right, elevation_deg_down) in the world frame."""
        dt = 0.001
        tr = Trace()
        n = int(duration / dt)
        next_frame = 0.0
        frame_dt = 1.0 / self.fps
        half_w = self.cfg.camera_hfov_deg / 2.0
        for i in range(n):
            t = i * dt
            self._pose_hist.append((t, *self.cam_pose()))
            if t >= next_frame:
                next_frame += frame_dt
                t_cap = t - self.meas_latency
                az_cam, el_cam = self._pose_at(t_cap)
                ta, te = target(t_cap)
                ex, ey = ta - az_cam, te - el_cam
                visible = abs(ex) < half_w * 0.98 and abs(ey) < (half_w * self.geo.height / self.geo.width) * 0.98
                if drop is not None and drop(t):
                    visible = False
                if visible:
                    cx = self.geo.width / 2 + self.geo.focal_px * math.tan(math.radians(ex)) + self.rng.gauss(0, self.noise)
                    cy = self.geo.height / 2 + self.geo.focal_px * math.tan(math.radians(ey)) + self.rng.gauss(0, self.noise)
                    if outlier is not None:
                        o = outlier(t)
                        if o is not None:
                            cx, cy = o
                    out = self.ctrl.update(cx, cy, t_cap, t)
                else:
                    out = self.ctrl.coast(t)
                a = out.angles
                self._cmd_queue.append((t + self.cmd_latency, a.x, a.y1))
            while self._cmd_queue and self._cmd_queue[0][0] <= t:
                _, self._cmd_x, self._cmd_y = self._cmd_queue.pop(0)
            for attr, cmd in (("theta_x", self._cmd_x), ("theta_y", self._cmd_y)):
                cur = getattr(self, attr)
                step = (cmd - cur) * (1.0 - math.exp(-dt / self.servo_tau))
                lim = self.slew * dt
                setattr(self, attr, cur + max(-lim, min(lim, step)))
            if i % 10 == 0:
                az, el = self.cam_pose()
                ta, te = target(t)
                tr.t.append(t)
                tr.err_x.append(ta - az)
                tr.err_y.append(te - el)
                tr.cmd_x.append(self._cmd_x)
                tr.cmd_y1.append(self._cmd_y)
                tr.cmd_y2.append(self.ctrl.angles.y2)
                tr.visible.append(True)
        return tr


def settle_time(tr: Trace, tol_deg: float, t_from: float = 0.0) -> Optional[float]:
    """First time after which both true errors stay inside tol_deg for the rest of the trace."""
    last_bad = None
    for t, ex, ey in zip(tr.t, tr.err_x, tr.err_y):
        if t >= t_from and (abs(ex) > tol_deg or abs(ey) > tol_deg):
            last_bad = t
    if last_bad is None:
        return t_from
    return None if last_bad >= tr.t[-1] - 0.05 else last_bad


def overshoot_fraction(errs: List[float], initial: float) -> float:
    """Largest excursion to the OTHER side of zero, as a fraction of the initial error."""
    if initial == 0:
        return 0.0
    sign = 1.0 if initial > 0 else -1.0
    worst = max((-sign * e for e in errs), default=0.0)
    return max(0.0, worst) / abs(initial)
