"""RAVAN Pi configuration: one flat, validated settings object loaded from ``config/ravan.toml``.

* Keys in the TOML file are UPPER_CASE (exactly the names used in the documentation); attributes are lower_case.
* Unknown keys are an error (typo protection), values are type-checked, ranges and relations are validated.
* Any key can be overridden on the command line: ``./run.sh --set CAMERA_INDEX=1 --set INFERENCE_THREADS=3``.

Raspberry Pi build of the PC config.py: same loader and validation; the serial / servo / control-law / trigger / aiming / web-HUD / start-up
keys are gone (no hardware here), the CUDA keys are replaced by the ONNX Runtime ones, the camera keys speak Linux (V4L2 / rpicam).
All paths are relative to THIS folder, wherever it was copied to.
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "ravan.toml")

TRACKER_TYPES = ("none", "ocsort")
CAMERA_BACKENDS = ("v4l2", "rpicam", "any")


class ConfigError(ValueError):
    """Raised with a message listing every problem found, so the user can fix them in one go."""


def resolve_path(path: str, base: str = PROJECT_ROOT) -> str:
    """Relative paths are resolved against the project directory (NOT the current working directory)."""
    path = os.path.expandvars(os.path.expanduser(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


@dataclass
class Config:
    # ------------------------------------------------------------------ model / inference (RF-DETR, ONNX Runtime on the CPU)
    model_path: str = "models/ravan_model_b.onnx"   # RAVAN Model B (RF-DETR) exported from models/model_b/ravan_model_b.pth; metadata in the .json beside it
    inference_threads: int = 4                 # ONNX Runtime intra-op threads (Pi 5: 4 cores)
    exact_resize: bool = True                  # resize in float like the PC's GPU path (True) or the uint8 frame (False, slightly cheaper)
    model_conf_floor: float = 0.8              # lowest score the detector reports (PC: MODEL_B_CONF_FLOOR)
    warmup_iterations: int = 3
    confidence_threshold: float = 0.8          # only detections >= 0.80 are tracked (user decision 2026-10-03; PC: MODEL_B_CONFIDENCE_THRESHOLD)
    retain_confidence_threshold: float = 0.8   # only detections >= 0.80 are tracked (user decision 2026-10-03; PC: MODEL_B_RETAIN_CONFIDENCE_THRESHOLD)
    nms_confidence_floor: float = 0.8          # only detections >= 0.80 are tracked (user decision 2026-10-03)
    color_resolve: bool = True                 # Foe / Friendly decided by the colour of the detected box (as the PC app runs Model B)
    path_prediction: bool = True               # image-space path prediction (+100/+200/+300 ms) drawn on the view (path_prediction.py)

    # ------------------------------------------------------------------ camera
    source: str = "camera"                     # "camera" | path to video file | folder of images | single image
    camera_index: int = -1                     # -1 = auto: the single USB (UVC) webcam; refuses to guess when there are several. N = /dev/videoN
    camera_backend: str = "v4l2"               # v4l2 = USB webcam through OpenCV | rpicam = Raspberry Pi camera module (CSI) through rpicam-vid | any
    camera_fourcc: str = "MJPG"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    camera_buffer_size: int = 1
    camera_stall_timeout_s: float = 2.0
    camera_reconnect: bool = True
    camera_exposure: float = -6.0              # fixed exposure in log2 seconds (-6 = 1/64 s, as on the PC); 0 = the camera's AUTO exposure

    # ------------------------------------------------------------------ tracking / target state machine
    tracker_type: str = "ocsort"
    acquire_hits: int = 3                      # N detections ...
    acquire_window: int = 5                    # ... within the last M frames before a target is locked
    coast_time_s: float = 0.5                  # TRACKER keeps the lock through missed detections this long
    reacquire_window_s: float = 3.0            # after TARGET_LOST, look near the last position for this long
    reacquire_hits: int = 2
    gate_size_factor: float = 2.5              # wide gate (acquiring / re-acquiring) = factor * target diagonal ...
    gate_min_px: float = 80.0                  # ... but never smaller than this
    track_gate_factor: float = 1.0             # tight gate while LOCKED = factor * diagonal + 2 * speed * time-since-seen
    relabel_confirm_frames: int = 3            # a track with a DIFFERENT id must be the best match this many frames in a row to take over

    # ------------------------------------------------------------------ lifecycle
    frame_stall_timeout_s: float = 1.0         # (scaled up automatically by the measured inference time, see pipeline._watchdogs)
    max_inference_errors: int = 5

    # ------------------------------------------------------------------ display / debug / logging
    display_enabled: bool = True
    display_style: str = "hud"                 # "hud" (corner brackets, pills, status bar) | "classic"
    display_crosshair: bool = True             # semi-transparent reticle + the target body's centroid
    debug_enabled: bool = False
    display_max_fps: float = 60.0
    display_scale: float = 1.0
    window_name: str = "RAVAN"
    log_level: str = "INFO"
    log_dir: str = "logs"

    # ------------------------------------------------------------------ helpers
    def resolved_model_path(self) -> str:
        return resolve_path(self.model_path)

    def to_dict(self) -> Dict[str, Any]:
        return {k.upper(): v for k, v in dataclasses.asdict(self).items()}


# --------------------------------------------------------------------------- loading
_FIELD_TYPES: Dict[str, Any] = {f.name: f.type for f in dataclasses.fields(Config)}


def _coerce(name: str, value: Any, errors: List[str]) -> Any:
    """Coerce a TOML/CLI value to the declared field type, or record an error."""
    default = getattr(Config(), name)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        errors.append(f"{name.upper()}: expected true/false, got {value!r}")
    elif isinstance(default, int):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        errors.append(f"{name.upper()}: expected an integer, got {value!r}")
    elif isinstance(default, float):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        errors.append(f"{name.upper()}: expected a number, got {value!r}")
    elif isinstance(default, str):
        if isinstance(value, str):
            return value
        errors.append(f"{name.upper()}: expected a string, got {value!r}")
    elif isinstance(default, list):
        if isinstance(value, list):
            return list(value)
        errors.append(f"{name.upper()}: expected a list, got {value!r}")
    return default


def config_from_mapping(raw: Mapping[str, Any]) -> Config:
    """Build and validate a Config from {UPPER_OR_lower_key: value}. Raises ConfigError listing all problems."""
    errors: List[str] = []
    values: Dict[str, Any] = {}
    for key, value in raw.items():
        name = key.lower()
        if name not in _FIELD_TYPES:
            errors.append(f"{key}: unknown setting (typo?)")
            continue
        values[name] = _coerce(name, value, errors)
    if errors:
        raise ConfigError("Invalid configuration:\n  " + "\n  ".join(errors))
    cfg = Config(**values)
    problems = validate(cfg)
    if problems:
        raise ConfigError("Invalid configuration:\n  " + "\n  ".join(problems))
    return cfg


def load_config(path: Optional[str] = None, overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """Load ``path`` (default: config/ravan.toml, optional), apply ``overrides``, validate."""
    raw: Dict[str, Any] = {}
    cfg_path = path or DEFAULT_CONFIG_PATH
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8-sig") as fh:
                raw.update(tomllib.loads(fh.read()))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{cfg_path}: invalid TOML: {exc}") from exc
    elif path is not None:
        raise ConfigError(f"configuration file not found: {cfg_path}")
    if overrides:
        raw.update(overrides)
    return config_from_mapping(raw)


def parse_override(text: str) -> Tuple[str, Any]:
    """Parse ``KEY=VALUE`` from ``--set``. VALUE is TOML (``2.0``, ``true``, ``"v4l2"``) or a bare string."""
    if "=" not in text:
        raise ConfigError(f"--set expects KEY=VALUE, got {text!r}")
    key, _, val = text.partition("=")
    key = key.strip()
    try:
        value = tomllib.loads(f"v = {val.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = val.strip()
    return key, value


# --------------------------------------------------------------------------- validation
def validate(c: Config) -> List[str]:
    p: List[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            p.append(msg)

    chk(bool(c.model_path), "MODEL_PATH must not be empty")
    chk(0 <= c.inference_threads <= 16, "INFERENCE_THREADS must be 0 (all cores) .. 16")
    chk(0.0 < c.model_conf_floor <= c.retain_confidence_threshold <= c.confidence_threshold < 1.0,
        "need 0 < MODEL_CONF_FLOOR <= RETAIN_CONFIDENCE_THRESHOLD <= CONFIDENCE_THRESHOLD < 1")
    chk(0.0 < c.nms_confidence_floor < 1.0, "NMS_CONFIDENCE_FLOOR must be in (0,1)")
    chk(c.nms_confidence_floor <= c.retain_confidence_threshold <= c.confidence_threshold < 1.0,
        "need NMS_CONFIDENCE_FLOOR <= RETAIN_CONFIDENCE_THRESHOLD <= CONFIDENCE_THRESHOLD < 1")
    chk(c.warmup_iterations >= 0, "WARMUP_ITERATIONS must be >= 0")

    chk(-13.0 <= c.camera_exposure <= 0.0, "CAMERA_EXPOSURE must be 0 (auto) or log2 seconds in -13..-1 (-6 = 1/64 s)")
    chk(c.camera_index >= -1, "CAMERA_INDEX must be -1 (auto: the single USB webcam) or a /dev/videoN number >= 0")
    chk(c.camera_backend in CAMERA_BACKENDS, f"CAMERA_BACKEND must be one of {CAMERA_BACKENDS}")
    chk(len(c.camera_fourcc) == 4 or c.camera_fourcc == "", "CAMERA_FOURCC must be 4 characters (e.g. MJPG) or empty")
    chk(160 <= c.camera_width <= 7680 and 120 <= c.camera_height <= 4320, "CAMERA_WIDTH/HEIGHT out of range")
    chk(1 <= c.camera_fps <= 240, "CAMERA_FPS must be 1..240")
    chk(1 <= c.camera_buffer_size <= 10, "CAMERA_BUFFER_SIZE must be 1..10")
    chk(c.camera_stall_timeout_s > 0, "CAMERA_STALL_TIMEOUT_S must be > 0")

    chk(c.tracker_type in TRACKER_TYPES, f"TRACKER_TYPE must be one of {TRACKER_TYPES}")
    chk(1 <= c.acquire_hits <= c.acquire_window <= 30, "need 1 <= ACQUIRE_HITS <= ACQUIRE_WINDOW <= 30")
    chk(c.coast_time_s >= 0 and c.reacquire_window_s >= 0, "COAST_TIME_S / REACQUIRE_WINDOW_S must be >= 0")
    chk(c.reacquire_hits >= 1, "REACQUIRE_HITS must be >= 1")
    chk(1 <= c.relabel_confirm_frames <= 15, "RELABEL_CONFIRM_FRAMES must be 1..15")
    chk(c.gate_size_factor > 0 and c.gate_min_px > 0 and c.track_gate_factor > 0, "GATE_SIZE_FACTOR / GATE_MIN_PX / TRACK_GATE_FACTOR must be > 0")

    chk(c.frame_stall_timeout_s > 0, "FRAME_STALL_TIMEOUT_S must be > 0")
    chk(c.max_inference_errors >= 1, "MAX_INFERENCE_ERRORS must be >= 1")
    chk(c.display_style in ("hud", "classic"), "DISPLAY_STYLE must be 'hud' or 'classic'")
    chk(0 < c.display_max_fps <= 240 and 0.1 <= c.display_scale <= 4.0, "DISPLAY_MAX_FPS / DISPLAY_SCALE out of range")
    chk(c.log_level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR"), "LOG_LEVEL must be DEBUG/INFO/WARNING/ERROR")
    return p
