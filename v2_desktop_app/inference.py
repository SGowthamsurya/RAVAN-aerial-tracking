"""CUDA YOLO inference for RAVAN.

Pipeline per frame (everything between the two host transfers stays on the GPU):

    frame (numpy BGR uint8) -> pinned staging buffer -> H2D copy
        -> BGR->RGB, FP16, /255, bilinear resize, letterbox into the static input tensor   (GPU)
        -> network forward (optionally replayed from a CUDA graph)                           (GPU)
        -> best-K candidate selection, xywh->xyxy, un-letterbox to CAMERA pixels            (GPU)
        -> ONE D2H copy of a (K, 6) tensor                                                  (the only sync of the frame)
        -> confidence floor + class-aware NMS on <= K boxes                                  (CPU, microseconds)

No per-detection ``.cpu()``/``.item()`` calls (the original code did >= 8 per detection, each a device sync on a GPU).
Stage times come from CUDA events recorded in the stream, so measuring costs no extra synchronisation.

CUDA is mandatory: ``probe_cuda`` launches real kernels (torch.cuda.is_available() alone is not enough - a PyTorch build
without sm_120 kernels reports True on an RTX 50 series card and then fails on the first operation).
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "False")     # never pip-install behind the user's back
os.environ.setdefault("YOLO_VERBOSE", "False")

from config import Config
from detections import Detections

log = logging.getLogger("ravan.inference")


class InferenceError(RuntimeError):
    pass


class CudaUnavailableError(InferenceError):
    pass


# --------------------------------------------------------------------------- CUDA probe
@dataclass
class CudaReport:
    torch_version: str = ""
    torch_cuda: Optional[str] = None
    cudnn: Optional[int] = None
    cuda_available: bool = False
    device_name: str = ""
    capability: Tuple[int, int] = (0, 0)
    vram_gb: float = 0.0
    sm_count: int = 0
    arch_list: List[str] = field(default_factory=list)
    kernel_ok: bool = False
    fp16_ok: bool = False
    error: str = ""
    advice: str = ""

    def ok(self, need_half: bool = False) -> bool:
        return self.cuda_available and self.kernel_ok and (self.fp16_ok or not need_half)

    def lines(self) -> List[str]:
        return [
            f"PyTorch            : {self.torch_version or 'NOT INSTALLED'} (built for CUDA {self.torch_cuda}, cuDNN {self.cudnn})",
            f"CUDA available     : {self.cuda_available}",
            f"GPU                : {self.device_name or '-'}  (compute capability {self.capability[0]}.{self.capability[1]}, "
            f"{self.vram_gb:.1f} GB, {self.sm_count} SMs)",
            f"Kernel arch in build: {' '.join(self.arch_list) or '-'}",
            f"Real kernel launch : {'OK' if self.kernel_ok else 'FAILED'}",
            f"FP16 conv          : {'OK' if self.fp16_ok else 'FAILED'}",
        ] + ([f"PROBLEM            : {self.error}"] if self.error else []) + ([f"FIX                : {self.advice}"] if self.advice else [])


def probe_cuda(device: str = "cuda") -> CudaReport:
    r = CudaReport()
    try:
        import torch
    except Exception as exc:
        r.error = f"PyTorch cannot be imported: {exc}"
        r.advice = "see README: install the CUDA 12.8 build of PyTorch into the project virtual environment"
        return r
    r.torch_version = torch.__version__
    r.torch_cuda = torch.version.cuda
    try:
        r.cudnn = torch.backends.cudnn.version()
    except Exception:
        pass
    if torch.version.cuda is None:
        r.error = "this PyTorch is a CPU-only build"
        r.advice = "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        return r
    r.cuda_available = bool(torch.cuda.is_available())
    if not r.cuda_available:
        r.error = "torch.cuda.is_available() is False (NVIDIA driver missing/old, or no CUDA device visible)"
        r.advice = "update the NVIDIA driver; check `nvidia-smi`"
        return r
    try:
        dev = torch.device(device)
        idx = dev.index or 0
        p = torch.cuda.get_device_properties(idx)
        r.device_name, r.capability = p.name, (p.major, p.minor)
        r.vram_gb, r.sm_count = p.total_memory / 2 ** 30, p.multi_processor_count
        r.arch_list = list(torch.cuda.get_arch_list())
        # a REAL launch: matmul + fp16 convolution, compared against the CPU result
        x = torch.randn(96, 96, device=dev)
        y = (x @ x).sum().item()
        ref = float((x.cpu() @ x.cpu()).sum())
        r.kernel_ok = math.isfinite(y) and abs(y - ref) <= 1e-2 * max(1.0, abs(ref))
        try:
            w = torch.randn(8, 3, 3, 3, device=dev).half()
            i = torch.randn(1, 3, 32, 32, device=dev).half()
            o = torch.nn.functional.conv2d(i, w, padding=1)
            ro = torch.nn.functional.conv2d(i.float().cpu(), w.float().cpu(), padding=1)
            torch.cuda.synchronize(dev)
            r.fp16_ok = bool(torch.isfinite(o).all().item()) and float((o.float().cpu() - ro).abs().max()) < 0.05
        except Exception as exc:
            r.fp16_ok = False
            r.error = r.error or f"FP16 convolution failed: {exc}"
        if not r.kernel_ok:
            r.error = r.error or "kernel result mismatch"
    except Exception as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        r.kernel_ok = False
        r.error = f"CUDA kernel launch failed: {msg}"
        if "no kernel image" in str(exc) or r.capability >= (12, 0):
            r.advice = (f"this PyTorch build has no kernels for {r.device_name} (compute capability "
                        f"{r.capability[0]}.{r.capability[1]}). RTX 50-series (Blackwell) needs a CUDA 12.8+ build: "
                        f"pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    return r


# --------------------------------------------------------------------------- numpy NMS (<= a few hundred boxes)
def nms_numpy(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float, max_det: int) -> np.ndarray:
    """Greedy class-aware NMS. Returns indices into the inputs, highest score first."""
    n = len(scores)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    off = classes.astype(np.float32)[:, None] * 8192.0            # shift boxes of different classes apart (torchvision trick)
    b = boxes + off
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep: List[int] = []
    while order.size and len(keep) < max_det:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def letterbox_params(frame_h: int, frame_w: int, in_h: int, in_w: int) -> Tuple[float, int, int, int, int]:
    """Scale ``r`` and placement of the resized frame inside the (in_h x in_w) network input."""
    r = min(in_h / frame_h, in_w / frame_w)
    new_w, new_h = max(1, int(round(frame_w * r))), max(1, int(round(frame_h * r)))
    left, top = (in_w - new_w) // 2, (in_h - new_h) // 2
    return r, new_w, new_h, left, top


@dataclass
class InferenceTiming:
    copy_ms: float = 0.0        # CPU memcpy into the pinned staging buffer
    gpu_pre_ms: float = 0.0     # H2D + BGR->RGB + FP16 + resize + letterbox (GPU, CUDA events)
    gpu_infer_ms: float = 0.0   # network forward (GPU)
    gpu_post_ms: float = 0.0    # candidate selection + un-letterbox (GPU)
    sync_ms: float = 0.0        # wall time blocked in the D2H copy (includes waiting for the GPU)
    nms_ms: float = 0.0         # CPU NMS
    total_ms: float = 0.0       # whole infer() call, wall clock

    @property
    def preprocess_ms(self) -> float:
        return self.copy_ms + self.gpu_pre_ms

    @property
    def postprocess_ms(self) -> float:
        return self.gpu_post_ms + self.nms_ms


# --------------------------------------------------------------------------- the engine
class GPUInference:
    TOPK = 128
    REQUIRE_TARGET = True        # Model A: the checkpoint MUST contain TARGET_CLASS_NAME. A generic detector (fast_detector.py) turns this off.

    def __init__(self, cfg: Config, model_path: Optional[str] = None) -> None:
        self.cfg = cfg
        self.report = probe_cuda(cfg.device)
        if cfg.device.startswith("cuda") and not self.report.ok(cfg.half):
            raise CudaUnavailableError("CUDA is not usable:\n  " + "\n  ".join(self.report.lines()))
        if not cfg.device.startswith("cuda") and not cfg.allow_cpu:
            raise CudaUnavailableError("CPU inference is disabled (ALLOW_CPU=false)")
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.device = torch.device(cfg.device)
        self.on_cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if (cfg.half and self.on_cuda) else torch.float32
        torch.backends.cudnn.benchmark = bool(cfg.cudnn_benchmark)
        self.model_path = model_path or cfg.resolved_model_path()
        self._load()
        self.in_h, self.in_w = cfg.inference_height, cfg.inference_width
        self._inp = torch.full((1, 3, self.in_h, self.in_w), 114.0 / 255.0, dtype=self.dtype, device=self.device)
        if cfg.channels_last:
            self._inp = self._inp.contiguous(memory_format=torch.channels_last)
        self._pinned: Optional[Any] = None
        self._frame_shape: Optional[Tuple[int, int]] = None
        self._lb: Tuple[float, int, int, int, int] = (1.0, 0, 0, 0, 0)
        self._graph: Optional[Any] = None
        self._static_out: Optional[Any] = None
        self.using_graph = False
        self._ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if self.on_cuda else []
        self.frames = 0
        self.frames_since_reset = 0

    # ------------------------------------------------------------------ model
    def _load(self) -> None:
        torch = self.torch
        from model_discovery import check_configured_model, ModelNotFoundError
        if self.REQUIRE_TARGET:
            try:
                check_configured_model(self.model_path, self.cfg.target_class_name)
            except ModelNotFoundError as exc:
                raise InferenceError(str(exc)) from exc
        try:
            from ultralytics import YOLO
            yolo = YOLO(self.model_path, task="detect")
        except Exception as exc:
            raise InferenceError(f"failed to load model {self.model_path}: {exc} (corrupted file?)") from exc
        names = yolo.names
        self.names: Dict[int, str] = {int(k): str(v) for k, v in dict(names).items()}
        lower = {v.lower(): k for k, v in self.names.items()}
        tgt = self.cfg.target_class_name.lower()
        if tgt not in lower and self.REQUIRE_TARGET:
            raise InferenceError(f"model classes {self.names} do not contain TARGET_CLASS_NAME='{self.cfg.target_class_name}'")
        self.foe_id = lower.get(tgt, -1)                           # -1: a generic model has no Foe class (never guessed)
        self.friendly_ids = [lower[n.lower()] for n in self.cfg.friendly_class_names if n.lower() in lower]
        net: Any = yolo.model
        net = net.to(self.device).eval()
        self._before_fuse(net)
        if hasattr(net, "fuse"):
            try:
                net = net.fuse(verbose=False)
            except TypeError:
                net = net.fuse()
        net = net.half() if self.dtype == torch.float16 else net.float()
        if self.cfg.channels_last:
            net = net.to(memory_format=torch.channels_last)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.stride = int(max(getattr(net, "stride", torch.tensor([32])).max().item(), 32))
        self.trained_imgsz = None
        try:
            self.trained_imgsz = yolo.ckpt.get("train_args", {}).get("imgsz")
        except Exception:
            pass
        self.n_params = sum(p.numel() for p in net.parameters())

    # ------------------------------------------------------------------ frame geometry
    def _prepare_frame_geometry(self, h: int, w: int) -> None:
        torch = self.torch
        self._frame_shape = (h, w)
        self._lb = letterbox_params(h, w, self.in_h, self.in_w)
        self._inp.fill_(114.0 / 255.0)                            # border colour (same as Ultralytics)
        if self.on_cuda:
            self._pinned = torch.empty((h, w, 3), dtype=torch.uint8).pin_memory()
        else:
            self._pinned = torch.empty((h, w, 3), dtype=torch.uint8)
        self._graph = None                                        # a new geometry only changes the pre-processing; graph stays valid

    # ------------------------------------------------------------------ forward
    def _forward(self) -> Any:
        out = self.net(self._inp)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if isinstance(out, dict):                                   # newer end-to-end heads
            raise InferenceError("unsupported model head (dict output); use a YOLO11-style detect model")
        return out

    def _capture_graph(self) -> None:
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
            log.warning("CUDA graph capture failed (%s); using eager execution", exc)
            self._graph, self._static_out, self.using_graph = None, None, False

    def warmup(self, frame_shape: Tuple[int, int], iterations: Optional[int] = None) -> None:
        """Compile/autotune kernels, validate the output layout and (optionally) capture the CUDA graph.

        Must run before real frames; model initialisation must never be counted as pipeline latency."""
        torch = self.torch
        h, w = frame_shape
        self._prepare_frame_geometry(h, w)
        n = self.cfg.warmup_iterations if iterations is None else iterations
        dummy = (np.random.default_rng(0).integers(0, 255, size=(h, w, 3), dtype=np.uint8))
        with torch.inference_mode():
            self._graph = None
            self.using_graph = False
            out = None
            for _ in range(max(n, 3)):
                self._preprocess(dummy)
                out = self._forward()
            if self.on_cuda:
                torch.cuda.synchronize()
            self._validate_output(out)
            if self.on_cuda and self.cfg.cuda_graph:
                self._capture_graph()
            for _ in range(max(n, 3)):                               # also warm the whole infer() path
                self.infer(dummy)
        self.frames = 0

    def _before_fuse(self, net: Any) -> None:
        """Hook for subclasses (Model B's engine selects a detect-head branch here: ``fuse()`` deletes the inactive one). No-op for Model A."""

    def reset_state(self) -> None:
        """Forget what the previous frame left behind (neutral letterbox canvas). Called when this engine becomes the ACTIVE model, so a
        model switch never carries model-specific temporary state over. Weights, CUDA graph and pinned buffers are untouched (no reload)."""
        with self.torch.inference_mode():
            self._inp.fill_(114.0 / 255.0)
        self.frames_since_reset = 0

    def _validate_output(self, out: Any) -> None:
        exp = 4 + len(self.names)
        if out is None or out.ndim != 3 or out.shape[1] != exp:
            raise InferenceError(f"unexpected network output shape {tuple(out.shape) if out is not None else None}, "
                                 f"expected (1, {exp}, anchors): unsupported model type")

    # ------------------------------------------------------------------ per frame
    def _preprocess(self, frame: np.ndarray) -> None:
        F = self.F
        h, w = frame.shape[:2]
        if self._frame_shape != (h, w) or self._pinned is None:
            self._prepare_frame_geometry(h, w)
        pinned = self._pinned
        assert pinned is not None
        pinned.numpy()[...] = frame                                   # contiguous memcpy into page-locked memory
        gpu = pinned.to(self.device, non_blocking=True)
        x = gpu.permute(2, 0, 1).unsqueeze(0).flip(1)                  # (1,3,H,W) RGB
        x = x.to(self.dtype).div_(255.0)
        _, nw, nh, left, top = self._lb
        if (nh, nw) != (h, w):
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        self._inp[:, :, top:top + nh, left:left + nw].copy_(x)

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
                if self.on_cuda:
                    ev[0].record()
                t_copy = time.perf_counter()
                self._preprocess(frame)
                tm.copy_ms = (time.perf_counter() - t_copy) * 1000.0     # includes the cheap enqueue work of the GPU preprocessing
                if self.on_cuda:
                    ev[1].record()
                if self._graph is not None:
                    self._graph.replay()
                    out = self._static_out
                else:
                    out = self._forward()
                if self.on_cuda:
                    ev[2].record()
                cand = self._candidates(out)
                if self.on_cuda:
                    ev[3].record()
                t_sync = time.perf_counter()
                rows = cand.cpu().numpy()                                 # the ONE device->host transfer / sync of the frame
                tm.sync_ms = (time.perf_counter() - t_sync) * 1000.0
                if self.on_cuda:
                    tm.gpu_pre_ms = ev[0].elapsed_time(ev[1])
                    tm.gpu_infer_ms = ev[1].elapsed_time(ev[2])
                    tm.gpu_post_ms = ev[2].elapsed_time(ev[3])
        except InferenceError:
            raise
        except Exception as exc:                                          # CUDA errors surface here
            raise InferenceError(f"inference failed: {exc}") from exc
        t_nms = time.perf_counter()
        dets = self._nms(rows)
        tm.nms_ms = (time.perf_counter() - t_nms) * 1000.0
        tm.total_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1
        self.frames_since_reset += 1
        return dets, tm

    def _candidates(self, out: Any) -> Any:
        """GPU: best-K anchors -> (K,6) [x1,y1,x2,y2,conf,cls] in CAMERA pixel coordinates."""
        torch = self.torch
        pred = out[0]                                                      # (4+nc, A)
        scores = pred[4:]
        conf, cls = scores.max(dim=0)
        k = min(self.TOPK, int(conf.shape[0]))
        conf_k, idx = conf.topk(k)
        b = pred[:4, idx].T.float()                                        # (k,4) xywh in network-input pixels
        r, _, _, left, top = self._lb
        assert self._frame_shape is not None
        h, w = self._frame_shape
        cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        x1 = ((cx - bw / 2) - left) / r
        y1 = ((cy - bh / 2) - top) / r
        x2 = ((cx + bw / 2) - left) / r
        y2 = ((cy + bh / 2) - top) / r
        x1, x2 = x1.clamp_(0, w), x2.clamp_(0, w)
        y1, y2 = y1.clamp_(0, h), y2.clamp_(0, h)
        return torch.stack([x1, y1, x2, y2, conf_k.float(), cls[idx].float()], dim=1)

    def _nms(self, rows: np.ndarray) -> Detections:
        c = self.cfg
        rows = rows[rows[:, 4] > c.nms_confidence_floor]
        if rows.shape[0] == 0:
            return Detections.empty()
        keep = nms_numpy(rows[:, :4], rows[:, 4], rows[:, 5], c.iou_threshold, c.max_detections)
        return Detections.from_rows(rows[keep])

    # ------------------------------------------------------------------ introspection
    def info(self) -> Dict[str, Any]:
        t = self.torch
        return {
            "model": self.model_path,
            "classes": self.names,
            "target_class": (f"{self.cfg.target_class_name} (id {self.foe_id})" if self.foe_id >= 0
                             else f"none: this model has no '{self.cfg.target_class_name}' class"),
            "friendly_ids": self.friendly_ids,
            "device": str(self.device),
            "gpu": self.report.device_name,
            "dtype": str(self.dtype).replace("torch.", ""),
            "model_device": str(next(self.net.parameters()).device),
            "model_dtype": str(next(self.net.parameters()).dtype).replace("torch.", ""),
            "network_input": f"{self.in_w}x{self.in_h} (letterboxed, stride {self.stride})",
            "trained_imgsz": self.trained_imgsz,
            "parameters": self.n_params,
            "backend": (f"PyTorch {t.__version__} CUDA {t.version.cuda} cuDNN {self.report.cudnn} / "
                        f"{'CUDA-graph replay' if self.using_graph else 'eager'} / "
                        f"{'channels_last' if self.cfg.channels_last else 'NCHW'} / {str(self.dtype).replace('torch.', '').upper()}"),
        }

    def close(self) -> None:
        self._graph = None
        self._static_out = None
        try:
            del self.net
        except AttributeError:
            pass
        if self.on_cuda:
            try:
                self.torch.cuda.empty_cache()
            except Exception:
                pass
