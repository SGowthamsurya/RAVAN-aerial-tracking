"""Two detectors behind ONE interface, and the runtime switch between them.

    MODEL A  'RAVAN CUSTOM'   models/ravan_custom/ravan_model.pt  - the existing custom Foe/Friendly detector (authoritative for RAVAN classes)
    MODEL B  'FAST DETECTOR'  models/fast_detector/<weights>      - a separate, faster detector. 'FAST GENERIC DETECTOR' while it does not know
                                                                     the RAVAN classes (e.g. a COCO checkpoint).

Both produce the same ``Detection`` records, so later stages (ByteTrack -> Kalman -> prediction -> servo control) never need to know which model is
active. Both models are loaded and warmed up on the GPU at start-up; switching only changes an index.

Switching (``ModelManager``)
  * ``request_switch()`` may be called from ANY thread (keyboard handler, UI). It only increments a counter: it never blocks, loads or touches the GPU.
  * ``apply_pending()`` is called by the inference loop BETWEEN frames, i.e. after the current inference has finished. It flips the active index,
    calls ``reset_state()`` on the new detector and notifies listeners (a future tracker registers one to drop its tracks). No disk access, no allocation.
  * Because the flip happens on the inference thread at a frame boundary, inference can never be running on a model that is being switched.

If Model B would not fit in GPU memory together with Model A (``VRAM_HEADROOM_MB``), it is NOT preloaded: it is loaded by a background thread while
Model A keeps running, and ENTER becomes effective once it is ready. The loop never stalls on a load.

No serial / Arduino / servo imports.
"""
from __future__ import annotations

import enum
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import model_discovery as md
from config import Config
from detections import Detections
from inference import GPUInference, InferenceTiming

log = logging.getLogger("ravan.detectors")


# --------------------------------------------------------------------------- the standard detection format
@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float

    @staticmethod
    def make(class_id: int, class_name: str, confidence: float, x1: float, y1: float, x2: float, y2: float) -> "Detection":
        return Detection(int(class_id), str(class_name), float(confidence), float(x1), float(y1), float(x2), float(y2),
                         (float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def to_detection_list(raw: Detections, names: Dict[int, str]) -> List[Detection]:
    return [Detection.make(int(raw.cls[i]), names.get(int(raw.cls[i]), str(int(raw.cls[i]))), raw.conf[i], *raw.xyxy[i]) for i in range(len(raw))]


@dataclass
class FrameResult:
    """What a detector returns for one frame: the standard list, the same data as arrays (cheap for drawing/tracking) and honest timings."""
    model_key: str
    model_label: str
    seq: int
    detections: List[Detection]
    raw: Detections
    timing: InferenceTiming
    latency_ms: float                       # detect() wall time: CPU copy + H2D + GPU pre + forward + post + D2H + NMS

    def __len__(self) -> int:
        return len(self.detections)


# --------------------------------------------------------------------------- GPU memory
def vram_snapshot() -> Dict[str, float]:
    """Device-wide used/free (all processes, from the driver) and this process's PyTorch allocator numbers, in MiB."""
    import torch
    free, total = torch.cuda.mem_get_info()
    mib = 2 ** 20
    return {"device_used_mb": (total - free) / mib, "device_free_mb": free / mib, "device_total_mb": total / mib,
            "torch_allocated_mb": torch.cuda.memory_allocated() / mib, "torch_reserved_mb": torch.cuda.memory_reserved() / mib}


# --------------------------------------------------------------------------- one detector
class DetectorState(enum.Enum):
    READY = "ready"
    LOADING = "loading"
    UNAVAILABLE = "unavailable"


class Detector:
    def __init__(self, key: str, label: str, role: str, source_path: str, engine: Optional[GPUInference] = None,
                 loader: Optional[Callable[[], GPUInference]] = None, ravan_compatible: bool = False, unavailable_reason: str = "") -> None:
        self.key, self.label, self.role = key, label, role              # role: 'custom' | 'fast'
        self.source_path = source_path
        self.engine = engine
        self.ravan_compatible = ravan_compatible
        self.unavailable_reason = unavailable_reason
        self._loader = loader
        self._load_thread: Optional[threading.Thread] = None
        self.facts: Dict[str, Any] = {}                                  # filled by load_models: format, sha256, vram, load time ...
        self.load_error = ""

    # ------------------------------------------------------------ state
    @property
    def state(self) -> DetectorState:
        if self.engine is not None:
            return DetectorState.READY
        if self._load_thread is not None and self._load_thread.is_alive():
            return DetectorState.LOADING
        return DetectorState.UNAVAILABLE

    @property
    def names(self) -> Dict[int, str]:
        return self.engine.names if self.engine is not None else {}

    def start_background_load(self) -> bool:
        """Deferred model (VRAM guard): load it in a thread. Returns False when there is nothing to load or it is already running."""
        if self.engine is not None or self._loader is None or self.state == DetectorState.LOADING:
            return False

        def work() -> None:
            try:
                assert self._loader is not None
                self.engine = self._loader()
            except Exception as exc:                                     # report, never crash the running pipeline
                self.load_error = f"{type(exc).__name__}: {exc}"
                log.error("background load of %s failed: %s", self.label, self.load_error)

        self._load_thread = threading.Thread(target=work, name=f"load-{self.key}", daemon=True)
        self._load_thread.start()
        return True

    # ------------------------------------------------------------ inference
    def detect(self, frame: np.ndarray, seq: int = 0) -> FrameResult:
        assert self.engine is not None, f"{self.label} is not loaded"
        raw, tm = self.engine.infer(frame)
        return FrameResult(self.key, self.label, seq, to_detection_list(raw, self.engine.names), raw, tm, tm.total_ms)

    def reset_state(self) -> None:
        if self.engine is not None:
            self.engine.reset_state()

    def describe(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"key": self.key, "label": self.label, "role": self.role, "path": self.source_path, "state": self.state.value,
                             "ravan_compatible": self.ravan_compatible}
        if self.engine is not None:
            d.update(self.engine.info())
        d.update(self.facts)
        if self.unavailable_reason:
            d["unavailable_reason"] = self.unavailable_reason
        return d


# --------------------------------------------------------------------------- the switch
@dataclass
class SwitchEvent:
    from_key: str
    to_key: str
    to_label: str
    message: str
    apply_us: float                         # time spent flipping + resetting state, microseconds
    t: float = field(default_factory=time.perf_counter)
    switched: bool = True


class ModelManager:
    def __init__(self, detectors: Sequence[Detector]) -> None:
        assert detectors, "need at least one detector"
        self._dets: List[Detector] = list(detectors)
        self._active = 0
        self._pending = 0
        self._lock = threading.Lock()
        self._listeners: List[Callable[[Detector, Detector], None]] = []
        self.last_event: Optional[SwitchEvent] = None
        self.switch_count = 0

    # ------------------------------------------------------------ read side (any thread)
    @property
    def active(self) -> Detector:
        return self._dets[self._active]

    @property
    def detectors(self) -> List[Detector]:
        return list(self._dets)

    def by_key(self, key: str) -> Detector:
        return next(d for d in self._dets if d.key == key)

    def add_listener(self, cb: Callable[[Detector, Detector], None]) -> None:
        """cb(old, new) runs on the inference thread at the switch boundary (e.g. a tracker resets its tracks)."""
        self._listeners.append(cb)

    # ------------------------------------------------------------ write side
    def request_switch(self) -> None:
        """Non-blocking and thread-safe: ask for the next model. Takes effect at the next frame boundary."""
        with self._lock:
            self._pending += 1

    def apply_pending(self) -> Optional[SwitchEvent]:
        """Call from the inference loop between frames. Returns the event when something was decided (switched or refused), else None."""
        with self._lock:
            n, self._pending = self._pending, 0
        if n == 0:
            return None
        t0 = time.perf_counter()
        old = self.active
        count = len(self._dets)
        if count == 1:
            return self._refuse(old, t0)
        steps = n % count                                                # n presses = n steps round the ring (2 models: 2 presses cancel out)
        if steps == 0:
            return None
        idx = self._active
        for _ in range(steps):
            for step in range(1, count + 1):                             # next READY detector after idx
                cand = (idx + step) % count
                if self._dets[cand].state == DetectorState.READY:
                    idx = cand
                    break
        if idx == self._active:                                          # nobody else is ready
            return self._refuse(old, t0)
        new = self._dets[idx]
        new.reset_state()
        self._active = idx
        for cb in self._listeners:
            cb(old, new)
        self.switch_count += 1
        ev = SwitchEvent(old.key, new.key, new.label, f"Switched to {new.label}", (time.perf_counter() - t0) * 1e6)
        self.last_event = ev
        log.info("switched %s -> %s in %.0f us", old.label, new.label, ev.apply_us)
        return ev

    def _refuse(self, old: Detector, t0: float) -> SwitchEvent:
        other = next((d for d in self._dets if d is not old), None)
        if other is None:
            msg = "Only one model is available"
        elif other.state == DetectorState.LOADING:
            msg = f"{other.label} is still loading - staying on {old.label}"
        else:
            if other.start_background_load():
                msg = f"{other.label} was not preloaded (GPU memory) - loading in the background, press ENTER again when ready"
            else:
                why = other.unavailable_reason or other.load_error or "not loaded"
                msg = f"{other.label} unavailable ({why}) - staying on {old.label}"
        ev = SwitchEvent(old.key, old.key, old.label, msg, (time.perf_counter() - t0) * 1e6, switched=False)
        self.last_event = ev
        return ev


# --------------------------------------------------------------------------- loading both models
EST_MODEL_VRAM_MB = 512                     # conservative per-model estimate for the VRAM guard (measured nano models need far less)
RAVAN_MODEL_LABEL = "RAVAN CUSTOM"


def is_ravan_compatible(names: Dict[int, str], cfg: Config) -> bool:
    low = {str(v).lower() for v in names.values()}
    return cfg.target_class_name.lower() in low and any(f.lower() in low for f in cfg.friendly_class_names)


def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(folder)]) == os.path.abspath(folder)
    except ValueError:
        return False


@dataclass
class LoadReport:
    cuda_free_before_mb: float = 0.0
    vram: Dict[str, Dict[str, float]] = field(default_factory=dict)       # label -> snapshot after that model was loaded and warmed
    vram_start: Dict[str, float] = field(default_factory=dict)
    load_seconds: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def _load_detr_b(cfg: Config, b_path: str, b_label: Optional[str], frame_shape: Tuple[int, int], iterations: Optional[int], rep: "LoadReport",
                 say: Callable[[str], None], color_resolve: bool = True, conf_floor: Optional[float] = None) -> "Detector":
    """Model B as a DETR-family checkpoint (fine-tuned RF-DETR). Needs the `rfdetr` package, i.e. the isolated .venv_train (imported lazily, so the
    production environment never needs it). Output is the same Detections -> Detection list as every other model."""
    import hashlib
    default_label = "RAVAN DETECTOR (RF-DETR)"
    try:
        from detr_inference import make_detr_engine
        t = time.perf_counter()
        eng = make_detr_engine(b_path, conf_floor=cfg.nms_confidence_floor if conf_floor is None else conf_floor, color_resolve=color_resolve)          # default: same floor as Model A's GPU stage; downstream thresholds (0.5 acquire / 0.3 retain) apply on top
        eng.warmup(frame_shape, iterations=iterations)
    except Exception as exc:                                                       # report, never crash the running pipeline
        return Detector("B", b_label or default_label, "fast", b_path,
                        unavailable_reason=f"DETR engine could not be loaded: {type(exc).__name__}: {exc} (run from .venv_train, which has `rfdetr`)")
    compat = is_ravan_compatible(eng.names, cfg)
    label = (b_label or default_label) if compat else "FAST GENERIC DETECTOR"
    rep.load_seconds[label] = time.perf_counter() - t
    det = Detector("B", label, "fast", b_path, engine=eng, ravan_compatible=compat)
    h = hashlib.sha256()
    with open(b_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    det.facts = {"format": f"{os.path.splitext(b_path)[1]} fine-tuned DETR-family checkpoint ({eng.ARCH})", "sha256": h.hexdigest(),
                 "file_mb": round(os.path.getsize(b_path) / 2 ** 20, 2), "trained_imgsz_meta": eng.trained_imgsz,
                 "identity": "knows the RAVAN classes" if compat else "GENERIC: does not contain the RAVAN classes (Foe / Friendly)"}
    rep.vram[label] = vram_snapshot()
    say(f"  Model B loaded + warmed: {label}  ({rep.load_seconds[label]:.1f} s)")
    return det


def load_models(cfg: Config, frame_shape: Tuple[int, int], iterations: Optional[int] = None,
                say: Callable[[str], None] = print, b_label: Optional[str] = None, b_color_resolve: bool = True,
                b_conf_floor: Optional[float] = None) -> Tuple[ModelManager, LoadReport]:
    """Load + warm up BOTH detectors on the GPU (Model A first). Raises if Model A is missing or is not the recorded RAVAN model.

    ``b_label`` renames Model B on screen (e.g. when it is a RAVAN model that is NOT faster, so "FAST DETECTOR" would be untrue). It is honoured only
    for a checkpoint that really contains the RAVAN classes; a generic model always keeps the 'FAST GENERIC DETECTOR' label.
    ``b_color_resolve`` (DETR-family Model B only): decide Foe vs Friendly by colour after detection (the RAVAN classes are colour-defined; the learned two-class head of
    RF-DETR mislabels green rockets as Foe on held-out photos, see docs/model_b/MODEL_B_REPORT.md). Set False to use the network's own classes.
    ``b_conf_floor`` (DETR-family Model B only): lowest confidence Model B reports. DETR scores are not calibrated like YOLO scores (at 0.25, 20 % of rocket-free photos get a
    false box; at 0.5, 5 %), so it can be set independently of Model A's floor (None = the configured NMS floor, same as Model A)."""
    from fast_detector import FastDetectorInference
    rep = LoadReport()
    rep.vram_start = vram_snapshot()
    rep.cuda_free_before_mb = rep.vram_start["device_free_mb"]

    # ---- MODEL A: verified identity, then loaded exactly as the rest of RAVAN loads it
    a_path = cfg.resolved_model_path()
    cand = md.check_configured_model(a_path, cfg.target_class_name)
    if not cand.is_known_ravan:
        raise md.ModelNotFoundError(f"{a_path} is not the recorded custom RAVAN model (SHA-256 differs from models/ravan_custom/ravan_model.provenance.json)")
    t0 = time.perf_counter()
    eng_a = GPUInference(cfg)
    eng_a.warmup(frame_shape, iterations=iterations)
    rep.load_seconds[RAVAN_MODEL_LABEL] = time.perf_counter() - t0
    det_a = Detector("A", RAVAN_MODEL_LABEL, "custom", a_path, engine=eng_a, ravan_compatible=True)
    det_a.facts = {"format": f".{cand.kind} PyTorch checkpoint (Ultralytics {cand.version or '?'} {cand.task or 'detect'}, base {cand.base_model or '?'})",
                   "sha256": cand.sha256, "identity": "SHA-256 matches the RAVAN provenance record", "trained_imgsz_meta": cand.imgsz,
                   "file_mb": round(cand.size / 2 ** 20, 2)}
    rep.vram[RAVAN_MODEL_LABEL] = vram_snapshot()
    say(f"  Model A loaded + warmed: {RAVAN_MODEL_LABEL}  ({rep.load_seconds[RAVAN_MODEL_LABEL]:.1f} s)")

    # ---- MODEL B
    b_path = cfg.resolved_fast_model_path()
    b_label_generic = "FAST GENERIC DETECTOR"
    det_b: Detector
    if os.path.abspath(b_path) == os.path.abspath(a_path) or _inside(b_path, os.path.dirname(a_path)):
        det_b = Detector("B", "FAST DETECTOR", "fast", b_path, unavailable_reason="FAST_MODEL_PATH points into Model A's folder; refused (models stay separate)")
    elif not os.path.isfile(b_path):
        det_b = Detector("B", "FAST DETECTOR", "fast", b_path, unavailable_reason=f"file not found: {b_path}")
    elif os.path.splitext(b_path)[1].lower() in (".pth", ".ckpt"):
        det_b = _load_detr_b(cfg, b_path, b_label, frame_shape, iterations, rep, say, b_color_resolve, b_conf_floor)
    else:
        bc = md.inspect_model_file(b_path)
        compat = bool(bc.names) and is_ravan_compatible({int(k): str(v) for k, v in (bc.names or {}).items()}, cfg)
        label = ((b_label or "FAST DETECTOR") if compat else b_label_generic)

        def load_b() -> GPUInference:
            t = time.perf_counter()
            eng = FastDetectorInference(cfg, b_path)
            eng.warmup(frame_shape, iterations=iterations)
            rep.load_seconds[label] = time.perf_counter() - t
            return eng

        det_b = Detector("B", label, "fast", b_path, loader=load_b, ravan_compatible=compat)
        det_b.facts = {"format": f".{bc.kind} PyTorch checkpoint (Ultralytics {bc.version or '?'} {bc.task or 'detect'}, base {bc.base_model or '?'})",
                       "sha256": bc.sha256, "file_mb": round(bc.size / 2 ** 20, 2), "trained_imgsz_meta": bc.imgsz,
                       "identity": ("knows the RAVAN classes" if compat else "GENERIC: does not contain the RAVAN classes (Foe / Friendly)")}
        free_mb = vram_snapshot()["device_free_mb"]
        if free_mb - EST_MODEL_VRAM_MB >= cfg.vram_headroom_mb:
            det_b.engine = load_b()                                     # preload: switching later is just an index flip
            rep.vram[label] = vram_snapshot()
            say(f"  Model B loaded + warmed: {label}  ({rep.load_seconds[label]:.1f} s)")
        else:
            rep.notes.append(f"GPU memory is tight ({free_mb:.0f} MiB free, headroom {cfg.vram_headroom_mb} MiB): Model B is NOT preloaded; "
                             f"it loads in the background on the first ENTER.")
            say("  " + rep.notes[-1])
    return ModelManager([det_a, det_b]), rep
