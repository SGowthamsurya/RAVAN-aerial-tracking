# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""The few Ultralytics helpers the OC-SORT tracker uses, copied from ultralytics 8.4.171 (utils/ops.py, utils/metrics.py) in their numpy form.

RAVAN Pi: Ultralytics itself imports PyTorch, which the Pi build does not install. The tracker code in this package is the unchanged
Ultralytics 8.4.171 OC-SORT (same file names; only the import lines differ), so tracking behaves exactly as on the PC.
"""
from __future__ import annotations

import logging

import numpy as np

LOGGER = logging.getLogger("ravan.ocsort")


def xywh2ltwh(x):
    """Convert bounding box format from [x, y, w, h] to [x1, y1, w, h] where x1, y1 are top-left coordinates."""
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    return y


def xyxy2ltwh(x):
    """Convert bounding boxes from [x1, y1, x2, y2] to [x1, y1, w, h] format."""
    y = np.copy(x)
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y


def bbox_ioa(box1: np.ndarray, box2: np.ndarray, iou: bool = False, eps: float = 1e-7) -> np.ndarray:
    """Calculate the intersection over box2 area given box1 and box2 (or the IoU if iou=True)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.T
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.T

    inter_area = (np.minimum(b1_x2[:, None], b2_x2) - np.maximum(b1_x1[:, None], b2_x1)).clip(0) * (
        np.minimum(b1_y2[:, None], b2_y2) - np.maximum(b1_y1[:, None], b2_y1)
    ).clip(0)

    area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    if iou:
        box1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        area = area + box1_area[:, None] - inter_area

    return inter_area / (area + eps)


def batch_probiou(*args, **kwargs):
    """Rotated-box IoU (oriented detection models only). RAVAN boxes are axis-aligned, so this is never reached."""
    raise NotImplementedError("rotated boxes are not used by RAVAN")
