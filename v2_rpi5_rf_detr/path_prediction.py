"""Image-space path prediction for the detection-only view: where the detected rocket is going in the next fractions of a second.

Takes the standard ``Detection`` list of either model (class_id, class_name, confidence, x1..y2, center_x, center_y) plus a timestamp and returns a
``PathPrediction``: filtered centre, velocity (px/s), and predicted centres with an uncertainty radius at a few horizons (default 0.1 / 0.2 / 0.3 s).
Pure numpy Kalman filter (constant-velocity or constant-acceleration), one target, gated association, coasting through short detection dropouts.

Detection-only by design: this module draws and reports image positions. It imports nothing from the servo / serial / trigger / tracking-to-servo
pipeline and produces no aim, lead-angle or actuation output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PathPrediction:
    status: str                                   # "idle" (nothing tracked) | "tracking" (matched this frame) | "coasting" (predicted only)
    class_name: str = ""
    confidence: float = 0.0
    position: Tuple[float, float] = (0.0, 0.0)    # filtered centre, px
    velocity: Tuple[float, float] = (0.0, 0.0)    # px / s
    future: List[Tuple[float, float, float, float]] = field(default_factory=list)   # (horizon_s, x, y, sigma_px)
    age_frames: int = 0
    coast_s: float = 0.0
    speed_kmh: Optional[float] = None             # real-world lateral speed; None until the scale (rocket length in px) and velocity are known
    cm_per_px: Optional[float] = None

    @property
    def speed_px_s(self) -> float:
        return math.hypot(*self.velocity)


class PathPredictor:
    """``model`` 'cv' (constant velocity, state x y vx vy) or 'ca' (constant acceleration, + ax ay).
    ``accel_noise`` / ``jerk_noise``: std of the unmodelled acceleration (cv) or jerk (ca), px/s^2 or px/s^3. ``meas_frac``: measurement std as a fraction
    of the box diagonal (a motion-blurred box has an uncertain centre), floored at ``meas_min`` px."""

    def __init__(self, model: str = "cv", horizons_s: Sequence[float] = (0.1, 0.2, 0.3), acquire_conf: float = 0.7, retain_conf: float = 0.4,
                 gate_sigma: float = 5.0, max_coast_s: float = 0.35, accel_noise: float = 4000.0, jerk_noise: float = 60000.0,
                 meas_frac: float = 0.04, meas_min: float = 3.0, rocket_cm: Optional[float] = None, scale_window_s: float = 1.5,
                 min_speed_age: int = 3, fast_reacquire: bool = False) -> None:
        if model not in ("cv", "ca"):
            raise ValueError("model must be 'cv' or 'ca'")
        self.model, self.horizons = model, tuple(float(h) for h in horizons_s)
        self.acquire_conf, self.retain_conf, self.gate = acquire_conf, retain_conf, gate_sigma
        self.max_coast_s, self.q_acc, self.q_jerk = max_coast_s, accel_noise, jerk_noise
        self.meas_frac, self.meas_min = meas_frac, meas_min
        self.rocket_cm, self.scale_window_s, self.min_speed_age = rocket_cm, scale_window_s, min_speed_age
        # fast_reacquire (single-target scenes): a CONFIDENT detection outside the gate means the rocket moved further than the motion model allowed (a
        # fast swing seen at ~10 new images/s), not a second object: the track continues there, with its velocity re-estimated from the jump.
        self.fast_reacquire = fast_reacquire
        self.n = 4 if model == "cv" else 6
        self.H = np.zeros((2, self.n))
        self.H[0, 0] = self.H[1, 1] = 1.0
        self.reset()

    # ------------------------------------------------------------------ Kalman pieces
    def reset(self) -> None:
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t_last: Optional[float] = None
        self.t_meas: Optional[float] = None
        self.age = 0
        self.cls, self.conf = "", 0.0
        self._sizes: List[Tuple[float, float]] = []          # (time, long side of the matched box in px) for the speed scale
        self._last_meas: Optional[Tuple[float, float]] = None

    def _F(self, dt: float) -> np.ndarray:
        F = np.eye(self.n)
        F[0, 2] = F[1, 3] = dt
        if self.model == "ca":
            F[0, 4] = F[1, 5] = 0.5 * dt * dt
            F[2, 4] = F[3, 5] = dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        if self.model == "cv":                       # white-noise acceleration
            q = self.q_acc ** 2
            b = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
            idx = [(0, 2), (1, 3)]
        else:                                        # white-noise jerk
            q = self.q_jerk ** 2
            b = np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2], [dt ** 3 / 6, dt ** 2 / 2, dt]]) * q
            idx = [(0, 2, 4), (1, 3, 5)]
        Q = np.zeros((self.n, self.n))
        for ax in idx:
            for i, a in enumerate(ax):
                for j, c in enumerate(ax):
                    Q[a, c] = b[i, j]
        return Q

    def _predict_state(self, dt: float):
        F = self._F(dt)
        return F @ self.x, F @ self.P @ F.T + self._Q(dt)

    def _start(self, cx: float, cy: float, r: float, t: float) -> None:
        self.x = np.zeros(self.n)
        self.x[0], self.x[1] = cx, cy
        self.P = np.diag([r * r, r * r] + [800.0 ** 2] * 2 + ([3000.0 ** 2] * 2 if self.model == "ca" else []))
        self.t_last = self.t_meas = t
        self.age = 1

    # ------------------------------------------------------------------ public API
    def update(self, detections: Sequence, t: float) -> PathPrediction:
        """``detections``: Detection objects (any model); ``t``: capture time in seconds (monotonic)."""
        cands = [d for d in detections if d.confidence >= self.retain_conf]
        if self.x is None:
            strong = [d for d in cands if d.confidence >= self.acquire_conf]
            if not strong:
                return PathPrediction("idle")
            d = max(strong, key=lambda d: d.confidence)
            self._start(d.center_x, d.center_y, self._meas_std(d), t)
            self.cls, self.conf = d.class_name, d.confidence
            self._last_meas = (d.center_x, d.center_y)
            self._note_size(d, t)
            return self._report(t, matched=True)
        dt = max(t - self.t_last, 1e-4)
        xp, Pp = self._predict_state(dt)
        S = self.H @ Pp @ self.H.T
        best, best_m = None, None
        for d in cands:
            r = self._meas_std(d)
            Sd = S + np.eye(2) * r * r
            v = np.array([d.center_x, d.center_y]) - self.H @ xp
            m = float(v @ np.linalg.solve(Sd, v))
            if m <= self.gate ** 2 and (best_m is None or m < best_m):
                best, best_m = d, m
        self.x, self.P, self.t_last = xp, Pp, t
        if best is None and self.fast_reacquire:
            strong = [d for d in cands if d.confidence >= self.acquire_conf]
            if strong and self.t_meas is not None and t - self.t_meas <= self.max_coast_s:
                d = max(strong, key=lambda d: d.confidence)
                dt_m = max(t - self.t_meas, 1e-3)
                last = self._last_meas
                r = self._meas_std(d)
                age, sizes = self.age, self._sizes
                self._start(d.center_x, d.center_y, r, t)
                if last is not None:
                    self.x[2], self.x[3] = (d.center_x - last[0]) / dt_m, (d.center_y - last[1]) / dt_m
                    self.P[2, 2] = self.P[3, 3] = (2.0 * r / dt_m) ** 2 + 200.0 ** 2
                self.age, self._sizes = age + 1, sizes
                self.cls, self.conf = d.class_name, d.confidence
                self._last_meas = (d.center_x, d.center_y)
                self._note_size(d, t)
                return self._report(t, matched=True)
        if best is None:
            if t - self.t_meas > self.max_coast_s:
                self.reset()
                return self.update(detections, t) if any(d.confidence >= self.acquire_conf for d in cands) else PathPrediction("idle")
            return self._report(t, matched=False)
        r = self._meas_std(best)
        R = np.eye(2) * r * r
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.array([best.center_x, best.center_y]) - self.H @ self.x)
        self.P = (np.eye(self.n) - K @ self.H) @ self.P
        self.t_meas = t
        self.age += 1
        self.cls, self.conf = best.class_name, best.confidence
        self._last_meas = (best.center_x, best.center_y)
        self._note_size(best, t)
        return self._report(t, matched=True)

    def predict_at(self, horizon_s: float) -> Tuple[float, float, float]:
        """Predicted centre and 1-sigma radius ``horizon_s`` after the last update (requires an active track)."""
        x, P = self._predict_state(max(horizon_s, 0.0))
        return float(x[0]), float(x[1]), float(math.sqrt(max(P[0, 0] + P[1, 1], 0.0) / 2.0))

    def _note_size(self, d, t: float) -> None:
        self._sizes.append((t, max(d.x2 - d.x1, d.y2 - d.y1)))
        self._sizes = [(ts, L) for ts, L in self._sizes if t - ts <= self.scale_window_s]

    def cm_per_px(self) -> Optional[float]:
        """Scale from the rocket's real length: its long side in px is taken as a LOW percentile of recent boxes, because motion blur only ever makes a box
        LONGER than the rocket (the least-blurred recent view is the best length estimate). None until 3 boxes were seen."""
        if not self.rocket_cm or len(self._sizes) < 3:
            return None
        L = float(np.percentile([L for _, L in self._sizes], 20))
        return self.rocket_cm / L if L >= 8 else None

    def _meas_std(self, d) -> float:
        return max(self.meas_min, self.meas_frac * math.hypot(d.x2 - d.x1, d.y2 - d.y1))

    def _report(self, t: float, matched: bool) -> PathPrediction:
        fut = [(h, *self.predict_at(h)) for h in self.horizons]
        sc = self.cm_per_px()
        v = math.hypot(float(self.x[2]), float(self.x[3]))
        kmh = v * sc / 100.0 * 3.6 if (sc is not None and self.age >= self.min_speed_age) else None
        return PathPrediction("tracking" if matched else "coasting", self.cls, self.conf, (float(self.x[0]), float(self.x[1])),
                              (float(self.x[2]), float(self.x[3])), fut, self.age, max(0.0, t - self.t_meas), kmh, sc)


def draw_path(frame: np.ndarray, p: PathPrediction, color=(0, 255, 255)) -> None:
    """Overlay: filtered centre, velocity arrow (to the first horizon), predicted centres with 1-sigma circles. Draws nothing when idle."""
    import cv2
    if p.status == "idle":
        return
    col = color if p.status == "tracking" else (0, 165, 255)
    x0, y0 = int(round(p.position[0])), int(round(p.position[1]))
    cv2.circle(frame, (x0, y0), 5, col, -1, cv2.LINE_AA)
    prev = (x0, y0)
    for h, x, y, s in p.future:
        pt = (int(round(x)), int(round(y)))
        cv2.line(frame, prev, pt, col, 2, cv2.LINE_AA)
        cv2.circle(frame, pt, max(3, int(round(s))), col, 1, cv2.LINE_AA)
        cv2.putText(frame, f"+{int(h * 1000)}ms", (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        prev = pt
    label = f"{p.speed_kmh:.1f} km/h" if p.speed_kmh is not None else f"{p.speed_px_s:.0f} px/s"
    cv2.putText(frame, f"{p.status} {label}", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, f"{p.status} {label}", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


def draw_speed_panel(frame: np.ndarray, p: Optional[PathPrediction], peak_kmh: Optional[float] = None) -> None:
    """Large speed read-out in the top-right corner (always drawn, so the operator sees '--' when nothing is tracked)."""
    import cv2
    H, W = frame.shape[:2]
    if p is not None and p.status != "idle" and p.speed_kmh is not None:
        txt, col = f"{p.speed_kmh:5.1f} km/h", ((0, 255, 255) if p.status == "tracking" else (0, 165, 255))
    else:
        txt, col = "  --  km/h", (180, 180, 180)
    x0, y0 = W - 300, 12
    cv2.rectangle(frame, (x0, y0), (W - 12, y0 + (78 if peak_kmh is not None else 52)), (0, 0, 0), -1)
    cv2.putText(frame, "SPEED " + txt, (x0 + 10, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
    if peak_kmh is not None:
        cv2.putText(frame, f"peak (3 s) {peak_kmh:5.1f} km/h", (x0 + 10, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
