"""Which predictor forecasts the rocket best, H seconds ahead? Evaluated on REAL recorded rocket paths (world angles reconstructed from
the commanded pose 0.2 s earlier + the image error), both axes, all recorded runs. Measurement = the per-frame world angle (what the
controller sees); truth = the same signal H seconds later (5-frame smoothed). Reports error overall, while the rocket is still, and while fast.
"""
from __future__ import annotations
import glob, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_run import load
from controller import CVKalman1D
from predictors import CAKalman1D, IMM1D

PPD = 16.5
def tracks():
    out = []
    files = sorted(glob.glob(r"E:\RAVAN\RAVAN_PC\output\trace_202610*.csv")) + sorted(glob.glob(r"E:\RAVAN\Working_1st_Prototype\output\trace_*.csv"))
    for f in files:
        c = load(f)
        if "motion" not in c or len(c["t_capture"]) < 300:
            continue
        t = c["t_capture"]; trk = c["state"] == "TRACKING"
        axes = [("cy", "ang_y1", 360, 1)]
        if "ang_x" in c and np.ptp(c["ang_x"]) > 1.0:
            axes.append(("cx", "ang_x", 640, -1))
        for col, ang, half, sgn in axes:
            w = sgn * (np.interp(t - 0.2, t, c[ang]) - 90.0) + (c[col] - half) / PPD
            ok = trk & np.isfinite(w)
            # split into continuous tracked segments
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            breaks = np.nonzero(np.diff(t[idx]) > 0.1)[0]
            for seg in np.split(idx, breaks + 1):
                if len(seg) > 45:
                    out.append((os.path.basename(f), t[seg], w[seg]))
    return out

def run(make, H, segs):
    errs, speed, still = [], [], []
    for _, t, w in segs:
        f = make(); last = None
        truth = np.convolve(w, np.ones(5) / 5, mode="same")
        for i in range(len(t)):
            if last is not None:
                f.predict(t[i] - last)
            f.update(w[i]); last = t[i]
            if i < 10:
                continue
            j = np.searchsorted(t, t[i] + H)
            if j >= len(t) - 2:
                break
            pred = f.predict_ahead(H) if hasattr(f, "predict_ahead") else f.p + f.v * H
            errs.append(pred - truth[j])
            v = abs(truth[min(i + 3, len(t) - 1)] - truth[max(i - 3, 0)]) / max(t[min(i + 3, len(t) - 1)] - t[max(i - 3, 0)], 1e-3)
            speed.append(v)
    e, s = np.abs(np.array(errs)), np.array(speed)
    return {"rms": float(np.sqrt(np.mean(e ** 2))), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "still(<5dps) median": float(np.median(e[s < 5])) if (s < 5).any() else float("nan"),
            "fast(>40dps) rms": float(np.sqrt(np.mean(e[s > 40] ** 2))) if (s > 40).any() else float("nan"), "n": len(e)}

if __name__ == "__main__":
    segs = tracks()
    print(f"{len(segs)} tracked segments, {sum(len(s[1]) for s in segs)} frames")
    meas = 4.0 / PPD
    def damped_cv(q, tau):
        f = CVKalman1D(q, meas)
        f.predict_ahead = lambda h, f=f: f.p + f.v * tau * (1 - np.exp(-h / tau))
        return f
    cands = {
        "CV q150 (current)": lambda: CVKalman1D(150.0, meas),
        "CV q150 damped .3": lambda: damped_cv(150.0, 0.3), "CV q150 damped .2": lambda: damped_cv(150.0, 0.2),
        "CV q250 damped .3": lambda: damped_cv(250.0, 0.3),
        "IMM still+cv q150": lambda: IMM1D(meas, q_cv=150.0, models="still,cv"),
        "IMM still+cv q250": lambda: IMM1D(meas, q_cv=250.0, models="still,cv"),
        "IMM still+cv q150 damped .3": lambda: IMM1D(meas, q_cv=150.0, models="still,cv", damp_tau=0.3),
        "IMM still+cv q250 damped .3": lambda: IMM1D(meas, q_cv=250.0, models="still,cv", damp_tau=0.3),
        "IMM still+cv q250 damped .3 pstay .9": lambda: IMM1D(meas, q_cv=250.0, models="still,cv", damp_tau=0.3, p_stay=0.9),
    }
    for H in (0.23,):
        print(f"\nforecast horizon {H} s (degrees of error):")
        for name, mk in cands.items():
            r = run(mk, H, segs)
            print(f"  {name:28s} rms {r['rms']:5.2f}  median {r['median']:5.2f}  p90 {r['p90']:5.2f}  still-median {r['still(<5dps) median']:5.2f}  fast-rms {r['fast(>40dps) rms']:5.2f}  (n={r['n']})", flush=True)
