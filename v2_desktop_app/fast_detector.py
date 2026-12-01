"""MODEL B engine: the same CUDA pipeline as ``GPUInference`` (pinned upload, GPU letterbox, FP16, CUDA graph, one D2H copy) for a SEPARATE detector
that is NOT required to know the RAVAN classes.

Differences from Model A's engine (which is left exactly as it is):
  * the checkpoint is not required to contain 'Foe' (``REQUIRE_TARGET = False``): a generic COCO detector loads, and is reported as generic;
  * two output layouts are understood, detected from the warm-up output:
        'yolo' : (1, 4+nc, anchors)   YOLOv8 / YOLO11 style, boxes xywh + class scores   -> GPU top-K + CPU NMS (identical to Model A)
        'e2e'  : (1, N, 6)            YOLOv10 / YOLO26 style end-to-end head, boxes xyxy, conf, class, NMS already built in -> no NMS
  * weights are loaded from ``cfg.fast_model_path`` by the caller; nothing here can touch Model A's file.

No serial / Arduino / servo imports (used by the detection-only test).
"""
from __future__ import annotations

from typing import Any, Dict

from inference import GPUInference, InferenceError
from detections import Detections


class FastDetectorInference(GPUInference):
    REQUIRE_TARGET = False

    def __init__(self, cfg: Any, model_path: str, end2end: bool = False) -> None:
        """end2end=True switches a YOLO26-style head to its one-to-one (NMS-free) branch. Ultralytics loads such heads in the classic
        one-to-many mode by default; YOLOv10-style heads are always end-to-end."""
        self.layout = ""
        self._want_e2e = end2end
        self.e2e_enabled = False
        super().__init__(cfg, model_path=model_path)

    def _before_fuse(self, net: Any) -> None:
        """Must happen BEFORE ``fuse()``: fusing deletes the head branch that is inactive at that moment (one-to-one when end2end is off)."""
        if not self._want_e2e:
            return
        head = net.model[-1]
        if getattr(head, "one2one_cv2", None) is None and not getattr(head, "end2end", False):
            raise InferenceError(f"{self.model_path} has no end-to-end (one-to-one) head; use it without ':e2e'")
        head.end2end = True
        self.e2e_enabled = bool(head.end2end)
        if not self.e2e_enabled:
            raise InferenceError(f"could not enable the end-to-end head of {self.model_path}")

    def _validate_output(self, out: Any) -> None:
        if out is not None and out.ndim == 3 and out.shape[1] == 4 + len(self.names):
            self.layout = "yolo"
        elif out is not None and out.ndim == 3 and out.shape[2] == 6:
            self.layout = "e2e"
        else:
            raise InferenceError(f"unsupported network output shape {tuple(out.shape) if out is not None else None} for "
                                 f"{len(self.names)} classes (expected (1, {4 + len(self.names)}, anchors) or an end-to-end (1, N, 6))")

    def _candidates(self, out: Any) -> Any:
        if self.layout != "e2e":
            return super()._candidates(out)
        torch = self.torch
        pred = out[0]                                                      # (N, 6) x1, y1, x2, y2, conf, cls   in network-input pixels
        k = min(self.TOPK, int(pred.shape[0]))
        conf_k, idx = pred[:, 4].topk(k)
        b = pred[idx, :4].float()
        r, _, _, left, top = self._lb
        assert self._frame_shape is not None
        h, w = self._frame_shape
        x1, x2 = ((b[:, 0] - left) / r).clamp_(0, w), ((b[:, 2] - left) / r).clamp_(0, w)
        y1, y2 = ((b[:, 1] - top) / r).clamp_(0, h), ((b[:, 3] - top) / r).clamp_(0, h)
        return torch.stack([x1, y1, x2, y2, conf_k.float(), pred[idx, 5].float()], dim=1)

    def _nms(self, rows: Any) -> Detections:
        if self.layout != "e2e":
            return super()._nms(rows)
        rows = rows[rows[:, 4] > self.cfg.nms_confidence_floor]           # the end-to-end head already removed duplicates
        return Detections.from_rows(rows[: self.cfg.max_detections]) if rows.shape[0] else Detections.empty()

    def info(self) -> Dict[str, Any]:
        d = super().info()
        d["head_layout"] = {"yolo": "YOLOv8/11-style (xywh + class scores) + CPU NMS",
                            "e2e": "end-to-end (xyxy, conf, cls), NMS-free"}.get(self.layout, "?")
        return d
