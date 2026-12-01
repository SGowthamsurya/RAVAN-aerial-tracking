"""RF-DETR detection engine for the Raspberry Pi 5 (ONNX Runtime, CPU / ARM64) behind the SAME interface as the PC's CUDA engine, so tracking /
display never need to know what produced a detection:

    engine.infer(frame_bgr_uint8) -> (Detections, InferenceTiming)      Detections = xyxy in CAMERA-frame pixels, conf, cls   (detections.py)
    engine.names, engine.foe_id, engine.friendly_ids, engine.in_w / in_h, engine.warmup(), engine.reset_state(), engine.info(), engine.close()

Port of the PC's detr_inference.RFDETREngine. Same model (the same checkpoint exported to ONNX by tools/export_onnx.py), same pre-processing
(BGR->RGB, /255, bilinear resize of the whole frame to the model's square input, ImageNet mean/std) and the same post-processing as
rfdetr's PostProcess (sigmoid, top-300 over query x class, cxcywh -> xyxy scaled to the frame, clamped), then the same confidence floor and the
same colour-resolved Foe/Friendly step. What changed and why:
    CUDA / FP16 / CUDA graph / pinned memory  ->  ONNX Runtime CPU execution provider in FP32 (the Pi has no NVIDIA GPU)
    torch pre/post-processing on the GPU      ->  OpenCV + numpy on the CPU (no PyTorch on the Pi: ~1 GB less to install, ~300 MB less RAM)
No NMS: DETR heads are set predictors.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from detections import Detections

log = logging.getLogger("ravan.detr")
RAVAN_NAMES = {0: "Foe", 1: "Friendly"}


class InferenceError(RuntimeError):
    pass


@dataclass
class InferenceTiming:
    preprocess_ms: float = 0.0  # resize + normalise + HWC->CHW (CPU)
    infer_ms: float = 0.0       # ONNX Runtime forward
    postprocess_ms: float = 0.0  # top-k + box scaling + colour-resolved class
    total_ms: float = 0.0       # whole infer() call, wall clock


def colour_resolve(frame: np.ndarray, det: Detections, centre: float = 0.5, merge_iou: float = 0.5) -> Detections:
    """Class-agnostic suppression (the most confident box of ANY class wins among boxes with IoU >= merge_iou), then Foe (0) vs Friendly (1) by COLOUR in the centre
    `centre` of each box: green pixels > red/pink pixels -> Friendly.  Valid only while the RAVAN classes are colour-defined (red/pink = Foe, green = Friendly);
    measured against the 365 labelled boxes: 0/302 Foe called Friendly, 3/63 Friendly called Foe (green rockets in front of a red wall).
    (Unchanged copy of the PC function.)"""
    if not len(det):
        return det
    b = det.xyxy
    order = np.argsort(-det.conf)
    keep: List[int] = []
    for i in order:
        ok = True
        for j in keep:
            iw, ih = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]), min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            inter = max(iw, 0.0) * max(ih, 0.0)
            union = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]) + (b[j, 2] - b[j, 0]) * (b[j, 3] - b[j, 1]) - inter
            if union > 0 and inter / union >= merge_iou:
                ok = False
                break
        if ok:
            keep.append(int(i))
    H, W = frame.shape[:2]
    rows = []
    for i in keep:
        x1, y1, x2, y2 = b[i]
        w, h = x2 - x1, y2 - y1
        c = frame[max(int(y1 + h * (1 - centre) / 2), 0):min(int(y2 - h * (1 - centre) / 2), H), max(int(x1 + w * (1 - centre) / 2), 0):min(int(x2 - w * (1 - centre) / 2), W)]
        green = False
        if c.size:
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            hh, ss, vv = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
            red = float((((hh <= 10) | (hh >= 160)) & (ss > 110) & (vv > 70)).mean())
            grn = float(((hh >= 35) & (hh <= 90) & (ss > 70) & (vv > 50)).mean())
            green = grn > red
        rows.append([x1, y1, x2, y2, det.conf[i], 1.0 if green else 0.0])
    return Detections.from_rows(np.array(rows, np.float32))


class RFDETROnnxEngine:
    """RAVAN Model B (fine-tuned RF-DETR Small) from the ONNX export + its metadata JSON (same base name)."""
    ARCH = "RF-DETR (DINOv2 windowed backbone + deformable decoder)"
    CONF_FLOOR = 0.02            # keep low-score rows unless the app sets its own floor (it does: MODEL_B_CONF_FLOOR)

    def __init__(self, model_path: str, conf_floor: Optional[float] = None, color_resolve: bool = False, threads: int = 0,
                 exact_resize: bool = True) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise InferenceError(f"onnxruntime is not installed ({exc}): run ./setup.sh") from exc
        if not os.path.isfile(model_path):
            raise InferenceError(f"model not found: {model_path}")
        meta_path = os.path.splitext(model_path)[0] + ".json"
        if not os.path.isfile(meta_path):
            raise InferenceError(f"model metadata not found: {meta_path}")
        with open(meta_path, encoding="utf-8") as fh:
            self.meta: Dict[str, Any] = json.load(fh)
        self.model_path = model_path
        self.conf_floor = self.CONF_FLOOR if conf_floor is None else conf_floor
        self.color_resolve = color_resolve                 # decide Foe vs Friendly by colour after detection (see colour_resolve)
        self.exact_resize = exact_resize                   # True: resize in float like the GPU path; False: resize the uint8 frame (slightly cheaper)
        self.res = int(self.meta["resolution"])
        self.trained_imgsz = int(self.meta.get("trained_resolution", self.res))
        self.names: Dict[int, str] = {int(k): str(v) for k, v in self.meta.get("classes", RAVAN_NAMES).items()}
        low = {v.lower(): k for k, v in self.names.items()}
        self.foe_id = low.get("foe", 0)
        self.friendly_ids = [low[n] for n in ("friendly", "friend") if n in low]
        self._nc = len(self.names)
        self.num_select = int(self.meta.get("num_select", 300))
        mean = np.asarray(self.meta["means"], np.float32)
        std = np.asarray(self.meta["stds"], np.float32)
        # x_norm = (rgb/255 - mean) / std = rgb * scale + bias   (one fused multiply-add per pixel)
        self._scale = (1.0 / (255.0 * std)).reshape(1, 1, 3).astype(np.float32)
        self._bias = (-mean / std).reshape(1, 1, 3).astype(np.float32)
        self.threads = int(threads) if threads and threads > 0 else (os.cpu_count() or 4)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL          # batch 1, one graph: parallelism inside the operators
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        t0 = time.perf_counter()
        try:
            self.session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise InferenceError(f"cannot load {model_path}: {exc}") from exc
        self.load_s = time.perf_counter() - t0
        self._in_name = self.session.get_inputs()[0].name
        shp = self.session.get_inputs()[0].shape
        if list(shp[-2:]) != [self.res, self.res]:
            raise InferenceError(f"model input {shp} does not match the metadata resolution {self.res}")
        outs = [o.name for o in self.session.get_outputs()]
        self._out_boxes, self._out_logits = ("dets", "labels") if {"dets", "labels"} <= set(outs) else (outs[0], outs[1])
        self._inp = np.zeros((1, 3, self.res, self.res), np.float32)
        self._hwc = np.empty((self.res, self.res, 3), np.float32)
        self.ort_version = ort.__version__
        self.frames = 0
        self.frames_since_reset = 0

    # ------------------------------------------------------------------ interface shared with the PC engine
    @property
    def in_h(self) -> int:
        return self.res

    @property
    def in_w(self) -> int:
        return self.res

    def _preprocess(self, frame: np.ndarray) -> None:
        r = self.res
        if self.exact_resize:                     # GPU path order: to float, then bilinear (half-pixel centres, no antialias) -> bit-for-bit close
            small = cv2.resize(frame.astype(np.float32), (r, r), interpolation=cv2.INTER_LINEAR)
        else:
            small = cv2.resize(frame, (r, r), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        rgb = small[:, :, ::-1]                    # BGR -> RGB (view)
        np.multiply(rgb, self._scale, out=self._hwc)
        self._hwc += self._bias
        self._inp[0] = self._hwc.transpose(2, 0, 1)                  # HWC -> CHW into the persistent input buffer

    def _decode(self, boxes: np.ndarray, logits: np.ndarray, frame_hw: Tuple[int, int]) -> np.ndarray:
        """rfdetr PostProcess in numpy: sigmoid, top-num_select over (query, class) with the same tie rule (descending score, then ascending
        flat index), cxcywh -> xyxy, scale to the frame, clamp, then the confidence floor and drop the no-object column."""
        h, w = frame_hw
        q, c = logits.shape[1], logits.shape[2]
        prob = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float32)))
        flat = prob.reshape(-1)
        order = np.argsort(-flat, kind="stable")[: min(self.num_select, flat.size)]
        scores = flat[order]
        qi, labels = order // c, order % c
        b = boxes[0, qi].astype(np.float32)
        cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1) * np.array([w, h, w, h], np.float32)
        xyxy = np.clip(xyxy, 0.0, np.array([w, h, w, h], np.float32))
        keep = (scores >= self.conf_floor) & (labels < self._nc)
        return np.concatenate([xyxy[keep], scores[keep, None], labels[keep, None].astype(np.float32)], axis=1)

    def infer(self, frame: np.ndarray) -> Tuple[Detections, InferenceTiming]:
        t0 = time.perf_counter()
        tm = InferenceTiming()
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise InferenceError(f"expected HxWx3 uint8 BGR frame, got {frame.dtype} {frame.shape}")
        try:
            self._preprocess(frame)
            t1 = time.perf_counter()
            boxes, logits = self.session.run([self._out_boxes, self._out_logits], {self._in_name: self._inp})
            t2 = time.perf_counter()
            rows = self._decode(boxes, logits, frame.shape[:2])
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"inference failed: {exc}") from exc
        det = Detections.from_rows(rows)
        if self.color_resolve:
            det = colour_resolve(frame, det)
        t3 = time.perf_counter()
        tm.preprocess_ms, tm.infer_ms, tm.postprocess_ms, tm.total_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3
        self.frames += 1
        self.frames_since_reset += 1
        return det, tm

    def warmup(self, frame_shape: Tuple[int, int], iterations: Optional[int] = None) -> None:
        """A few runs before anything is measured: ORT allocates its arena and the CPU caches the weights on the first passes."""
        h, w = frame_shape
        dummy = np.random.default_rng(0).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        for _ in range(max(int(iterations or 3), 1)):
            self.infer(dummy)
        self.frames = 0

    def reset_state(self) -> None:
        self.frames_since_reset = 0                 # stateless detector: nothing else to reset

    def info(self) -> Dict[str, Any]:
        return {"model": self.model_path, "classes": self.names, "target_class": f"{self.names.get(self.foe_id, '?')} (id {self.foe_id})",
                "friendly_ids": self.friendly_ids, "precision": self.meta.get("precision", "fp32"),
                "network_input": f"{self.res}x{self.res} (squashed, as trained)", "trained_imgsz": self.trained_imgsz,
                "head": "set predictor (no NMS)" + (" + colour-resolved Foe/Friendly" if self.color_resolve else ""),
                "backend": f"ONNX Runtime {self.ort_version} CPUExecutionProvider, {self.threads} threads",
                "source_sha256": self.meta.get("source_sha256", "?")}

    def close(self) -> None:
        self.session = None
