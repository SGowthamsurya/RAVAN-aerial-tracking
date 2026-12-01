"""DETR-family detection engines (RF-DETR, D-FINE) behind the SAME interface as inference.GPUInference, so tracking / display / the ENTER model switch
never need to know which architecture produced a detection:

    engine.infer(frame_bgr_uint8) -> (Detections, InferenceTiming)      Detections = xyxy in CAMERA-frame pixels, conf, cls   (detections.py)
    engine.names, engine.net, engine.dtype, engine.using_graph, engine.warmup(), engine.reset_state(), engine.info(), engine.close()

Pipeline (all on the GPU except one small device->host copy per frame):
    pinned uint8 copy -> BGR->RGB -> /255 -> bilinear resize to the model's square input (the way the model was trained) -> normalise -> FP16
    -> CUDA-graph replay of the static forward -> sigmoid / top-k / box scaling -> a handful of rows to the CPU.
No NMS: DETR heads are set predictors, so post-processing time is constant (a point of this architecture family for stable latency).

Imports of rfdetr / the D-FINE repo are lazy: only environments that have them (the isolated .venv_train, or a deployment environment) can build these engines.
No serial / Arduino / servo imports (used by the detection-only test).
"""
from __future__ import annotations

import copy
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from detections import Detections
from inference import InferenceError, InferenceTiming, probe_cuda

log = logging.getLogger("ravan.detr")
RAVAN_NAMES = {0: "Foe", 1: "Friendly"}


def colour_resolve(frame: np.ndarray, det: Detections, centre: float = 0.5, merge_iou: float = 0.5) -> Detections:
    """Class-agnostic suppression (the most confident box of ANY class wins among boxes with IoU >= merge_iou), then Foe (0) vs Friendly (1) by COLOUR in the centre
    `centre` of each box: green pixels > red/pink pixels -> Friendly.  Valid only while the RAVAN classes are colour-defined (red/pink = Foe, green = Friendly);
    measured against the 365 labelled boxes: 0/302 Foe called Friendly, 3/63 Friendly called Foe (green rockets in front of a red wall)."""
    import cv2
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


class _DetrBase:
    """Shared GPU preprocessing, CUDA-graph capture, timing and bookkeeping. Subclasses provide _load(), _normalise() and _decode()."""

    ARCH = "detr"
    AUTOCAST = False             # True when the weights stay FP32 and FP16 is applied by autocast (D-FINE)
    CONF_FLOOR = 0.02            # keep low-score rows so AP/ROC can be computed; the app applies its own confidence threshold

    def __init__(self, checkpoint: str, conf_floor: Optional[float] = None, cuda_graph: bool = True, device: str = "cuda", color_resolve: bool = False) -> None:
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        if not torch.cuda.is_available():
            raise InferenceError("CUDA is not available")
        self.device = torch.device(device)
        self.on_cuda = True
        self.dtype = torch.float16
        self.checkpoint = checkpoint
        self.model_path = checkpoint
        self.conf_floor = self.CONF_FLOOR if conf_floor is None else conf_floor
        self.want_graph = cuda_graph
        self.color_resolve = color_resolve                 # decide Foe vs Friendly by colour after detection (see colour_resolve); off by default
        self.using_graph = False
        self.frames = 0
        self.frames_since_reset = 0
        self.names: Dict[int, str] = dict(RAVAN_NAMES)
        self.foe_id, self.friendly_ids = 0, [1]
        self.res = 0
        self.n_params = 0
        self.stride = 32
        self.trained_imgsz: Optional[int] = None
        self._pinned: Optional[Any] = None
        self._frame_shape: Optional[Tuple[int, int]] = None
        self._graph: Optional[Any] = None
        self._static_out: Optional[Any] = None
        self._ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        self.net: Any = None
        self._load()
        self._inp = torch.zeros((1, 3, self.res, self.res), dtype=self.dtype, device=self.device)
        self.report = probe_cuda(device)                   # same CudaReport as GPUInference (startup report / debug overlay)

    @property
    def in_h(self) -> int:                                 # network input size, as GPUInference exposes it
        return self.res

    @property
    def in_w(self) -> int:
        return self.res

    # ------------------------------------------------------------------ to be provided
    def _load(self) -> None:
        raise NotImplementedError

    def _normalise(self, x):                       # x: (1,3,res,res) float32 in [0,1], RGB
        raise NotImplementedError

    def _forward(self) -> Any:
        raise NotImplementedError

    def _decode(self, out: Any, frame_hw: Tuple[int, int]):   # -> (n,6) tensor on the GPU: x1,y1,x2,y2,conf,cls (already scaled to the frame)
        raise NotImplementedError

    # ------------------------------------------------------------------ common machinery
    def _prepare(self, h: int, w: int) -> None:
        torch = self.torch
        cache = self.__dict__.setdefault("_pinned_cache", {})            # one page-locked buffer per frame shape (tiles and full frames alternate)
        if (h, w) not in cache:
            cache[(h, w)] = torch.empty((h, w, 3), dtype=torch.uint8).pin_memory()
        self._pinned = cache[(h, w)]
        self._frame_shape = (h, w)

    def _preprocess(self, frame: np.ndarray) -> None:
        F = self.F
        h, w = frame.shape[:2]
        if self._frame_shape != (h, w) or self._pinned is None:
            self._prepare(h, w)
        pinned = self._pinned
        pinned.numpy()[...] = frame
        gpu = pinned.to(self.device, non_blocking=True)
        x = gpu.permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255.0)                 # RGB, [0,1]
        x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=False)
        self._inp.copy_(self._normalise(x))

    def _capture(self) -> None:
        torch = self.torch
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    self._forward()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(g):
                self._static_out = self._forward()
            self._graph = g
            self.using_graph = True
        except Exception as exc:
            log.warning("CUDA graph capture failed (%s); eager execution", str(exc)[:120])
            self._graph, self._static_out, self.using_graph = None, None, False

    def warmup(self, frame_shape: Tuple[int, int], iterations: Optional[int] = None) -> None:
        torch = self.torch
        h, w = frame_shape
        n = max(int(iterations or 30), 3)
        dummy = np.random.default_rng(0).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        with torch.inference_mode():
            self._graph, self.using_graph = None, False
            for _ in range(n):
                self._preprocess(dummy)
                self._forward()
            torch.cuda.synchronize()
            if self.want_graph:
                self._capture()
            for _ in range(n):
                self.infer(dummy)
        self.frames = 0

    def reset_state(self) -> None:
        self.frames_since_reset = 0                 # stateless detector: nothing else to reset

    def infer(self, frame: np.ndarray) -> Tuple[Detections, InferenceTiming]:
        torch = self.torch
        t0 = time.perf_counter()
        tm = InferenceTiming()
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise InferenceError(f"expected HxWx3 uint8 BGR frame, got {frame.dtype} {frame.shape}")
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        try:
            with torch.inference_mode():
                ev = self._ev
                ev[0].record()
                t_copy = time.perf_counter()
                self._preprocess(frame)
                tm.copy_ms = (time.perf_counter() - t_copy) * 1000.0
                ev[1].record()
                if self._graph is not None:
                    self._graph.replay()
                    out = self._static_out
                else:
                    out = self._forward()
                ev[2].record()
                rows_t = self._decode(out, frame.shape[:2])
                ev[3].record()
                t_sync = time.perf_counter()
                rows = rows_t.cpu().numpy()
                ev[3].synchronize()               # an EMPTY result (no detection in the frame) copies nothing and would not synchronise the stream
                tm.sync_ms = (time.perf_counter() - t_sync) * 1000.0
                tm.gpu_pre_ms = ev[0].elapsed_time(ev[1])
                tm.gpu_infer_ms = ev[1].elapsed_time(ev[2])
                tm.gpu_post_ms = ev[2].elapsed_time(ev[3])
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(f"inference failed: {exc}") from exc
        tm.nms_ms = 0.0                                                 # set predictor: no NMS
        tm.total_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1
        self.frames_since_reset += 1
        det = Detections.from_rows(rows)
        if self.color_resolve:
            det = colour_resolve(frame, det)
        return det, tm

    def info(self) -> Dict[str, Any]:
        t = self.torch
        return {"model": self.model_path, "classes": self.names, "target_class": "Foe (id 0)", "friendly_ids": self.friendly_ids, "device": str(self.device),
                "gpu": self.report.device_name, "dtype": "float16", "model_device": str(next(self.net.parameters()).device),
                "model_dtype": str(next(self.net.parameters()).dtype).replace("torch.", "") + (" weights + FP16 autocast" if self.AUTOCAST else ""), "network_input": f"{self.res}x{self.res} (squashed, as trained)",
                "trained_imgsz": self.trained_imgsz, "parameters": self.n_params, "head": f"{self.ARCH} set predictor (no NMS)" + (" + colour-resolved Foe/Friendly" if self.color_resolve else ""),
                "backend": f"PyTorch {t.__version__} CUDA {t.version.cuda} / {'CUDA-graph replay' if self.using_graph else 'eager'} / FLOAT16"}

    def close(self) -> None:
        self._graph, self._static_out = None, None
        try:
            del self.net
        except AttributeError:
            pass
        self.torch.cuda.empty_cache()


class RFDETREngine(_DetrBase):
    """Fine-tuned RF-DETR (Nano / Small / Medium) from a training checkpoint (`checkpoint_best_total.pth`, `checkpoint_best_ema.pth`, ...)."""
    ARCH = "RF-DETR (DINOv2 windowed backbone + deformable decoder)"

    def _load(self) -> None:
        torch = self.torch
        from rfdetr import RFDETR
        from rfdetr.models.postprocess import PostProcess
        m = RFDETR.from_checkpoint(self.checkpoint)
        self.res = int(m.model.resolution)
        self.trained_imgsz = self.res
        names = list(getattr(m, "class_names", None) or ["Foe", "Friendly"])
        self.names = {i: str(n) for i, n in enumerate(names)}
        low = {v.lower(): k for k, v in self.names.items()}
        self.foe_id = low.get("foe", 0)
        self.friendly_ids = [low[n] for n in ("friendly", "friend") if n in low]
        net = copy.deepcopy(m.model.model).eval()
        net.export()                                                                  # static, capture-safe forward
        net = net.to(self.device).half()
        tr = getattr(net, "transformer", None)
        if tr is not None and hasattr(tr, "enable_cuda_graph_capture"):
            tr.enable_cuda_graph_capture()                                            # cache constant spatial-shape tensors for graph replay
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.n_params = sum(p.numel() for p in net.parameters())
        self._mean = torch.tensor(m.means, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(m.stds, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._post = PostProcess(num_select=int(getattr(m.model_config, "num_select", 300)))
        self._nc = len(self.names)
        del m

    def _normalise(self, x):
        return ((x - self._mean) / self._std).to(self.dtype)

    def _forward(self):
        out = self.net(self._inp)
        if isinstance(out, (tuple, list)):
            return {"pred_boxes": out[0], "pred_logits": out[1]}
        return out

    def _decode(self, out, frame_hw):
        torch = self.torch
        sizes = torch.tensor([list(frame_hw)], device=self.device)
        r = self._post({"pred_logits": out["pred_logits"].float(), "pred_boxes": out["pred_boxes"].float()}, sizes)[0]
        keep = (r["scores"] >= self.conf_floor) & (r["labels"] < self._nc)
        return torch.cat([r["boxes"][keep], r["scores"][keep, None], r["labels"][keep, None].float()], dim=1)


class DFINEEngine(_DetrBase):
    """Fine-tuned D-FINE (N / S / M) from the official repo (models/ravan_custom/model_b/architecture/D-FINE).  `checkpoint` = best_stg*.pth / last.pth, `config` = the
    ravan_*.yml written by scripts/model_b/make_dfine_cfg.py.  Resize is bilinear WITH antialiasing and no mean/std (the repo's own eval transforms)."""
    ARCH = "D-FINE (HGNetv2 + hybrid encoder + FDR decoder)"
    AUTOCAST = True

    def __init__(self, checkpoint: str, config: str, **kw) -> None:
        self.config = config
        super().__init__(checkpoint, **kw)

    def _load(self) -> None:
        torch = self.torch
        repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ravan_custom", "model_b", "architecture", "D-FINE")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from src.core import YAMLConfig
        cfg = YAMLConfig(self.config, resume=None, HGNetv2={"pretrained": False})          # the checkpoint holds every weight: never fetch the ImageNet backbone
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        state = ck["ema"]["module"] if "ema" in ck else ck["model"]
        cfg.model.load_state_dict(state)
        self.net = cfg.model.deploy().to(self.device).eval()                     # FP32 weights + FP16 autocast: D-FINE's nn.MultiheadAttention rejects a blanket .half()
        for p in self.net.parameters():
            p.requires_grad_(False)
        for m in self.net.modules():                                   # D-FINE keeps constants (positional embeddings, projection tables) as PLAIN CPU tensor attributes and
            for k, v in list(vars(m).items()):                         # copies them to the GPU on EVERY forward - slow, and it blocks CUDA-graph capture: move them once
                if isinstance(v, torch.Tensor) and v.device.type == "cpu" and k not in ("_parameters", "_buffers"):
                    setattr(m, k, v.to(self.device))
        self._post = cfg.postprocessor.deploy().to(self.device)
        self.res = int(getattr(cfg, "yaml_cfg", {}).get("eval_spatial_size", [640, 640])[0]) if hasattr(cfg, "yaml_cfg") else 640
        self.trained_imgsz = self.res
        self.names = dict(RAVAN_NAMES)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self._nc = len(self.names)

    def _preprocess(self, frame: np.ndarray) -> None:
        F = self.F
        h, w = frame.shape[:2]
        if self._frame_shape != (h, w) or self._pinned is None:
            self._prepare(h, w)
        self._pinned.numpy()[...] = frame
        gpu = self._pinned.to(self.device, non_blocking=True)
        x = gpu.permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255.0)
        x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False, antialias=True)
        self._inp.copy_(x.to(self.dtype))

    def _normalise(self, x):
        return x.to(self.dtype)

    def _forward(self):
        with self.torch.autocast(device_type="cuda", dtype=self.torch.float16, cache_enabled=False):     # cache off: required inside CUDA-graph capture
            return self.net(self._inp)

    def _decode(self, out, frame_hw):
        torch = self.torch
        h, w = frame_hw
        labels, boxes, scores = self._post({"pred_logits": out["pred_logits"].float(), "pred_boxes": out["pred_boxes"].float()}, torch.tensor([[w, h]], device=self.device))
        labels, boxes, scores = labels[0], boxes[0], scores[0]
        keep = (scores >= self.conf_floor) & (labels < self._nc)
        return torch.cat([boxes[keep], scores[keep, None], labels[keep, None].float()], dim=1)


def make_detr_engine(checkpoint: str, config: Optional[str] = None, **kw) -> _DetrBase:
    """RF-DETR when no D-FINE config is given, D-FINE otherwise."""
    return DFINEEngine(checkpoint, config, **kw) if config else RFDETREngine(checkpoint, **kw)
