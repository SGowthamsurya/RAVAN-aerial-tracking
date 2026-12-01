"""Small statistics helpers shared by the detection-only test and the two-model benchmark. No serial / Arduino / servo imports."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def stats(a: Sequence[float]) -> Dict[str, float]:
    if not len(a):
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "p50": float("nan"), "p99": float("nan")}
    x = np.asarray(a, dtype=np.float64)
    return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99))}


def fps_from_intervals(done_times: List[float]) -> Dict[str, float]:
    """Average FPS and '1% low' FPS from the completion timestamps of consecutive frames."""
    if len(done_times) < 3:
        return {"avg": 0.0, "low1": 0.0, "min": 0.0}
    iv = np.diff(np.asarray(done_times))
    s = np.sort(iv)
    n = max(1, int(np.ceil(len(s) * 0.01)))
    return {"avg": float(len(iv) / iv.sum()), "low1": float(n / s[-n:].sum()), "min": float(1.0 / s[-1])}
