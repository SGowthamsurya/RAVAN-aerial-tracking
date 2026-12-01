"""Distinct-image structure of a recorded take.

MEASURED (2026-10-03, scripts in this folder): the integrated webcam, opened at 30 FPS through MSMF, delivers each real image THREE times in normal room light
(~10 new images per second) and up to ~200 times during dim-light stalls. The repeats are byte-identical. Anything that uses time between frames (speed,
path prediction) must therefore work on DISTINCT images with their real time gaps, never on raw frame indices.

run_ids(video) -> one run id per frame (frames of one run are identical copies); runs(video) -> list of (first_frame, last_frame). Cached next to the labels.
"""
from __future__ import annotations

import json
import os
from typing import List, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "datasets", "ravan_video")


def _compute(video: str) -> List[int]:
    cap = cv2.VideoCapture(video)
    ids, prev, rid = [], None, -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
        if prev is None or not np.array_equal(g, prev):
            rid += 1
        ids.append(rid)
        prev = g
    cap.release()
    return ids


def run_ids(session: str, take: str) -> List[int]:
    cache = os.path.join(VID, "labels", session, "frame_runs.json")
    d = json.load(open(cache, encoding="utf-8")) if os.path.isfile(cache) else {}
    if take not in d:
        d[take] = _compute(os.path.join(VID, "raw", session, take))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(d, open(cache, "w", encoding="utf-8"))
    return d[take]


def runs(session: str, take: str) -> List[Tuple[int, int]]:
    ids = run_ids(session, take)
    out: List[Tuple[int, int]] = []
    for t, r in enumerate(ids):
        if r == len(out):
            out.append((t, t))
        else:
            out[r] = (out[r][0], t)
    return out
