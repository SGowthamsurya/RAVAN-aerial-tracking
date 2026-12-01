"""Plain-numpy containers shared by inference, tracking and display (no torch / ultralytics import here)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Detections:
    """Detections in CAMERA-frame pixel coordinates (already un-letterboxed), on the CPU."""
    xyxy: np.ndarray            # (N, 4) float32
    conf: np.ndarray            # (N,)   float32
    cls: np.ndarray             # (N,)   int32

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32))

    @staticmethod
    def from_rows(rows: np.ndarray) -> "Detections":
        """rows: (N, 6) = x1, y1, x2, y2, conf, cls"""
        if rows is None or len(rows) == 0:
            return Detections.empty()
        rows = np.asarray(rows, dtype=np.float32)
        return Detections(rows[:, :4].copy(), rows[:, 4].copy(), rows[:, 5].astype(np.int32))

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def select(self, mask: np.ndarray) -> "Detections":
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])

    # --- the small surface the Ultralytics trackers use on their ``results`` argument ---------------------------
    @property
    def xywh(self) -> np.ndarray:
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1) \
            if len(b) else np.zeros((0, 4), np.float32)

    def __getitem__(self, idx) -> "Detections":
        return Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    def centers(self) -> np.ndarray:
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0], axis=1) if len(b) else np.zeros((0, 2), np.float32)


@dataclass
class Track:
    id: int                     # -1 when no tracker is used
    xyxy: np.ndarray            # (4,)
    conf: float
    cls: int

    @property
    def center(self) -> Tuple[float, float]:
        return float((self.xyxy[0] + self.xyxy[2]) / 2.0), float((self.xyxy[1] + self.xyxy[3]) / 2.0)

    @property
    def size(self) -> Tuple[float, float]:
        return float(self.xyxy[2] - self.xyxy[0]), float(self.xyxy[3] - self.xyxy[1])

    @property
    def area(self) -> float:
        w, h = self.size
        return max(w, 0.0) * max(h, 0.0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0
