"""Per-axis target motion predictors for the Path Prediction variant.

All filters work on one angular axis (degrees, world frame) and expose the interface the controller uses:
    initialised, p, v, reset(z), predict(dt), update(z), innovation_std(), vel_std(), predict_ahead(h)

* CAKalman1D  - constant-acceleration Kalman filter (state p, v, a; white-jerk process noise).
* IMM1D       - Interacting Multiple Model filter (Blom & Bar-Shalom) over three motion models that share the state [p, v, a]:
                  STILL : position random walk, v and a pulled to 0  -> a held / stationary rocket predicts "stays here" (no jitter)
                  CV    : constant velocity (white-acceleration noise) -> steady sweeps
                  CA    : constant acceleration (white-jerk noise)    -> starts, stops, arcs, ballistic flight
                The mode probabilities follow a Markov chain; each cycle mixes the model states, runs one Kalman step per model and
                re-weights the models by their measurement likelihood. predict_ahead(h) is the probability-weighted mix of each model's
                OWN extrapolation, so the forecast switches from "hold" to "chase" within a few frames of a motion change.
                Literature: IMM improves pan-tilt control accuracy and copes with abrupt motion changes better than a single model
                (e.g. scitepress 2014 PTZ tracking); it is the standard maneuvering-target tracker.

Pure numpy 3x3 algebra: ~30-60 us per axis per frame.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


def _F(dt: float) -> np.ndarray:
    return np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])


def _Q_jerk(dt: float, q: float) -> np.ndarray:
    """White-jerk (Singer-like) process noise for [p, v, a]; q = jerk spectral density."""
    d2, d3, d4, d5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
    return q * np.array([[d5 / 20, d4 / 8, d3 / 6], [d4 / 8, d3 / 3, d2 / 2], [d3 / 6, d2 / 2, dt]])


def _Q_acc(dt: float, q: float) -> np.ndarray:
    """White-acceleration process noise for a CV model embedded in [p, v, a] (a is kept at 0)."""
    d2, d3, d4 = dt ** 2, dt ** 3, dt ** 4
    return q * np.array([[d4 / 4, d3 / 2, 0.0], [d3 / 2, d2, 0.0], [0.0, 0.0, 0.0]])


H = np.array([[1.0, 0.0, 0.0]])


class _Model:
    def __init__(self, kind: str, q: float) -> None:
        self.kind, self.q = kind, q
        self.x = np.zeros(3)
        self.P = np.diag([1.0, 900.0, 900.0])
        self.damp_tau = 0.0                            # >0: the forecast assumes the velocity decays with this time constant

    def FQ(self, dt: float):
        if self.kind == "still":                       # position random walk; velocity / acceleration decay to zero fast
            F = np.array([[1.0, 0.0, 0.0], [0.0, math.exp(-dt / 0.03), 0.0], [0.0, 0.0, 0.0]])
            Q = np.diag([self.q * dt, 1e-3, 1e-3])
        elif self.kind == "cv":
            F = _F(dt)
            F[0, 2] = F[1, 2] = 0.0
            F[2, 2] = 0.0
            Q = _Q_acc(dt, self.q)
        else:
            F, Q = _F(dt), _Q_jerk(dt, self.q)
        return F, Q

    def ahead(self, h: float) -> float:
        p, v, a = self.x
        if self.kind == "still":
            return float(p)
        if self.kind == "cv":
            if self.damp_tau > 0:
                return float(p + v * self.damp_tau * (1.0 - math.exp(-h / self.damp_tau)))
            return float(p + v * h)
        return float(p + v * h + 0.5 * a * h * h)


class CAKalman1D:
    def __init__(self, jerk_noise: float, meas_noise: float) -> None:
        self.m = _Model("ca", jerk_noise ** 2)
        self.r = meas_noise ** 2
        self.initialised = False

    @property
    def p(self) -> float:
        return float(self.m.x[0])

    @property
    def v(self) -> float:
        return float(self.m.x[1])

    def reset(self, z: float, vel_std: float = 30.0) -> None:
        self.m.x = np.array([z, 0.0, 0.0])
        self.m.P = np.diag([self.r, vel_std ** 2, 300.0 ** 2])
        self.initialised = True

    def predict(self, dt: float) -> None:
        if not self.initialised or dt <= 0:
            return
        F, Q = self.m.FQ(dt)
        self.m.x = F @ self.m.x
        self.m.P = F @ self.m.P @ F.T + Q

    def update(self, z: float) -> None:
        if not self.initialised:
            self.reset(z)
            return
        S = float(self.m.P[0, 0] + self.r)
        K = self.m.P[:, 0] / S
        self.m.x = self.m.x + K * (z - self.m.x[0])
        self.m.P = self.m.P - np.outer(K, self.m.P[0, :])

    def innovation_std(self) -> float:
        return math.sqrt(float(self.m.P[0, 0]) + self.r)

    def vel_std(self) -> float:
        return math.sqrt(max(float(self.m.P[1, 1]), 0.0))

    def predict_ahead(self, h: float) -> float:
        return self.m.ahead(h)


class IMM1D:
    """Interacting Multiple Model filter: STILL / CV / CA sharing [p, v, a]."""

    def __init__(self, meas_noise: float, q_still: float = 0.5, q_cv: float = 150.0, q_ca: float = 4000.0,
                 p_stay: float = 0.97, models: str = "still,cv,ca", damp_tau: float = 0.0) -> None:
        kinds = [k.strip() for k in models.split(",")]
        qs = {"still": q_still, "cv": q_cv ** 2, "ca": q_ca ** 2}
        self.models: List[_Model] = [_Model(k, qs[k]) for k in kinds]
        for m in self.models:
            m.damp_tau = damp_tau
        n = len(self.models)
        self.TPM = np.full((n, n), (1.0 - p_stay) / (n - 1))
        np.fill_diagonal(self.TPM, p_stay)
        self._mu0 = np.array([{"still": 0.6, "cv": 0.3, "ca": 0.1}[k] for k in kinds])
        self._mu0 /= self._mu0.sum()
        self.mu = self._mu0.copy()
        self.r = meas_noise ** 2
        self.initialised = False
        self._x = np.zeros(3)
        self._P = np.eye(3)

    # -------------------------------------------------- combined estimate
    @property
    def p(self) -> float:
        return float(self._x[0])

    @property
    def v(self) -> float:
        return float(self._x[1])

    @property
    def v_moving(self) -> float:
        """Velocity of the MOVING (CV / CA) models only: used to follow a lost target's path (the blended v is pulled toward 0 by STILL)."""
        mv = [(m, mod.x[1]) for m, mod in zip(self.mu, self.models) if mod.kind != "still"]
        w = sum(m for m, _ in mv)
        return float(sum(m * v for m, v in mv) / w) if w > 0 else self.v

    @property
    def mode_probabilities(self) -> np.ndarray:
        return self.mu.copy()

    def _combine(self) -> None:
        self._x = sum(m * mod.x for m, mod in zip(self.mu, self.models))
        P = np.zeros((3, 3))
        for m, mod in zip(self.mu, self.models):
            d = mod.x - self._x
            P += m * (mod.P + np.outer(d, d))
        self._P = P

    def reset(self, z: float, vel_std: float = 30.0) -> None:
        for mod in self.models:
            mod.x = np.array([z, 0.0, 0.0])
            mod.P = np.diag([self.r, vel_std ** 2, 300.0 ** 2])
        self.mu = self._mu0.copy()
        self.initialised = True
        self._combine()

    def predict(self, dt: float) -> None:
        if not self.initialised or dt <= 0:
            return
        # 1) mixing
        c = self.TPM.T @ self.mu                                   # predicted mode probabilities
        mix = (self.TPM * self.mu[:, None]) / np.maximum(c[None, :], 1e-12)   # mix[i, j] = P(was i | now j)
        n = len(self.models)
        xs = [sum(mix[i, j] * self.models[i].x for i in range(n)) for j in range(n)]
        Ps = []
        for j in range(n):
            P = np.zeros((3, 3))
            for i in range(n):
                d = self.models[i].x - xs[j]
                P += mix[i, j] * (self.models[i].P + np.outer(d, d))
            Ps.append(P)
        # 2) model-matched prediction
        for j, mod in enumerate(self.models):
            F, Q = mod.FQ(dt)
            mod.x = F @ xs[j]
            mod.P = F @ Ps[j] @ F.T + Q
        self.mu = c
        self._combine()

    def update(self, z: float) -> None:
        if not self.initialised:
            self.reset(z)
            return
        lik = np.zeros(len(self.models))
        for j, mod in enumerate(self.models):
            S = float(mod.P[0, 0] + self.r)
            y = z - float(mod.x[0])
            K = mod.P[:, 0] / S
            mod.x = mod.x + K * y
            mod.P = mod.P - np.outer(K, mod.P[0, :])
            lik[j] = math.exp(-0.5 * y * y / S) / math.sqrt(2 * math.pi * S)
        mu = self.mu * np.maximum(lik, 1e-300)
        s = mu.sum()
        self.mu = mu / s if s > 0 and np.isfinite(s) else np.full(len(self.models), 1.0 / len(self.models))
        self.mu = np.maximum(self.mu, 1e-4)
        self.mu /= self.mu.sum()
        self._combine()

    def rebase(self, z: float) -> None:
        """Move every model's position to z, keeping velocities, accelerations and mode probabilities (re-acquired elsewhere)."""
        d = z - self.p
        for mod in self.models:
            mod.x = mod.x + np.array([d, 0.0, 0.0])
        self._combine()

    def innovation_std(self) -> float:
        return math.sqrt(float(self._P[0, 0]) + self.r)

    def vel_std(self) -> float:
        return math.sqrt(max(float(self._P[1, 1]), 0.0))

    def predict_ahead(self, h: float) -> float:
        return float(sum(m * mod.ahead(h) for m, mod in zip(self.mu, self.models)))


def make_predictor(kind: str, accel_noise: float, meas_noise: float, **kw):
    """'cv' (the controller's CVKalman1D) | 'ca' | 'imm'."""
    if kind == "imm":
        return IMM1D(meas_noise, **kw)
    if kind == "ca":
        return CAKalman1D(kw.get("jerk_noise", 4000.0), meas_noise)
    from controller import CVKalman1D
    return CVKalman1D(accel_noise, meas_noise)
