"""RAVAN configuration: one flat, validated settings object loaded from ``config/ravan.toml``.

* Keys in the TOML file are UPPER_CASE (exactly the names used in the documentation); attributes are lower_case.
* Unknown keys are an error (typo protection), values are type-checked, ranges and relations are validated.
* Any key can be overridden on the command line: ``python main.py --set KP_X=2.0 --set TRACKER_TYPE=botsort``.
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "ravan.toml")

TRACKER_TYPES = ("none", "bytetrack", "botsort", "ocsort", "fasttrack", "tracktrack", "deepocsort")
CAMERA_BACKENDS = ("dshow", "msmf", "any")


class ConfigError(ValueError):
    """Raised with a message listing every problem found, so the user can fix them in one go."""


def resolve_path(path: str, base: str = PROJECT_ROOT) -> str:
    """Relative paths are resolved against the project directory (NOT the current working directory)."""
    path = os.path.expandvars(os.path.expanduser(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


@dataclass
class Config:
    # ------------------------------------------------------------------ model / inference
    model_path: str = "models/ravan_custom/ravan_model.pt"      # MODEL A (custom RAVAN detector, authoritative for Foe/Friendly)
    fast_model_path: str = "models/fast_detector/yolo11n_coco.pt"   # MODEL B (separate fast detector; generic COCO until a RAVAN-trained one exists)
    detector: str = "A"                        # live pipeline detector: "A" = Model A (YOLO, MODEL_PATH) | "B" = Model B (RAVAN RF-DETR, MODEL_B_PATH; needs .venv_train)
    model_b_path: str = "models/model_b/ravan_model_b.pth"
    model_b_conf_floor: float = 0.8            # only detections >= 0.80 are tracked (user decision 2026-10-03)
    model_b_confidence_threshold: float = 0.8  # only detections >= 0.80 are tracked (user decision 2026-10-03)
    model_b_retain_confidence_threshold: float = 0.8# only detections >= 0.80 are tracked (user decision 2026-10-03)
    vram_headroom_mb: int = 1024               # keep this much GPU memory free; if Model B would not fit it is loaded in the background instead
    device: str = "cuda"                       # must be a CUDA device; CPU only if allow_cpu is true
    allow_cpu: bool = False
    half: bool = True                          # FP16
    cuda_graph: bool = True                    # capture the network forward as a CUDA graph (removes launch overhead)
    channels_last: bool = True
    cudnn_benchmark: bool = True
    warmup_iterations: int = 30
    inference_width: int = 640                 # must be a multiple of 32
    inference_height: int = 384                # must be a multiple of 32
    confidence_threshold: float = 0.8          # only detections >= 0.80 are tracked (user decision 2026-10-03)
    retain_confidence_threshold: float = 0.8   # only detections >= 0.80 are tracked (user decision 2026-10-03)
    nms_confidence_floor: float = 0.8          # only detections >= 0.80 are tracked (user decision 2026-10-03)
    iou_threshold: float = 0.7                 # NMS IoU (Ultralytics default, as used by the original code)
    max_detections: int = 30
    target_class_name: str = "Foe"
    friendly_class_names: List[str] = field(default_factory=lambda: ["Friendly", "Friend"])

    # ------------------------------------------------------------------ camera
    source: str = "camera"                     # "camera" | path to video file | folder of images | single image
    camera_index: int = -1                      # -1 = auto: the camera of kind CAMERA_AUTO (identified by name/VID/PID/removal policy, never guessed)
    camera_auto: str = "external"               # what CAMERA_INDEX=-1 picks: "external" (the single USB webcam) | "integrated" (the laptop webcam)
    camera_backend: str = "dshow"               # USB LifeCam: MSMF delivers no frames, DirectShow 25-30 FPS (integrated webcam: MSMF 30.1 vs DirectShow 20-25)
    camera_fourcc: str = "MJPG"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    camera_buffer_size: int = 1
    camera_hfov_deg: float = 65.0              # ASSUMPTION - measure your lens; only scales the loop gain
    camera_stall_timeout_s: float = 2.0
    camera_reconnect: bool = True
    camera_exposure: float = -6.0              # fixed exposure (DirectShow: log2 seconds, -6 = 1/64 s); 0 = leave the driver's AUTO exposure.
                                               # USB LifeCam: auto-exposure drops to 15-17 FPS indoors, -6 gives a steady 30 FPS

    # ------------------------------------------------------------------ serial / Arduino
    serial_port: str = "auto"                  # "auto" = find exactly one Arduino-like port, else e.g. "COM5"
    baud_rate: int = 115200
    serial_handshake_timeout_s: float = 6.0
    serial_reconnect: bool = True
    serial_reconnect_interval_s: float = 2.0
    min_command_interval_s: float = 0.02       # max 50 packets/s (the Servo library refreshes at 50 Hz)
    keepalive_interval_s: float = 0.2
    telemetry_timeout_s: float = 1.5           # no Arduino status line for this long -> link considered unhealthy

    # ------------------------------------------------------------------ servos (degrees)
    servo_x_enabled: bool = True               # false = tilt-only: X is held at SERVO_X_CENTER and never follows the target
    servo_x_min: float = 10.0                  # original code allowed 0..180
    servo_x_max: float = 170.0
    servo_x_center: float = 90.0               # servo mid-travel (firmware neutral)
    servo_x_direction: int = -1                # original: angle DEcreases when the target is right of centre
    servo_y1_min: float = 25.0
    servo_y1_max: float = 155.0
    servo_y1_center: float = 90.0              # level (bench bring-up 2026-10-03; the original start pose was 80/100)
    servo_y_direction: int = 1                 # original: angley INcreases when the target is below centre
    servo_y2_min: float = 25.0
    servo_y2_max: float = 155.0
    servo_y2_center: float = 90.0
    servo_y2_invert: bool = True               # original: angley2 = 180 - angley (mirrored mechanism)
    servo_y2_offset_deg: float = 0.0           # mechanical trim added to Y2

    # ------------------------------------------------------------------ control law
    kp_x: float = 3.0                          # 1/s: fraction of the angular error corrected per second
    kp_y: float = 3.0                          # tuned on the rig (stationary_test.py)
    deadband_x: float = 10.0                   # pixels (camera frame); soft deadband, no jump at the edge
    deadband_y: float = 10.0
    max_servo_speed: float = 200.0             # deg/s (measured servo top speed ~210 down / ~280 up)
    max_servo_acceleration: float = 6000.0     # deg/s^2
    feedforward_gain: float = 0.5              # 0..1: fraction of the target's own angular velocity fed forward (slow / still target)
    feedforward_gain_fast: float = 1.0         # ... rising to this for a FAST target (speed-scheduled between FAST_SPEED_LO/HI)
    fast_speed_lo_deg_s: float = 15.0
    fast_speed_hi_deg_s: float = 45.0
    kp_boost: float = 0.0                      # 1/s: extra gain on the part of the error beyond BOOST_ERROR_DEG (target near the frame edge)
    boost_error_deg: float = 6.0
    servo_delay_s: float = 0.2                 # MEASURED: command -> motion visible in a delivered frame (incl. camera latency)
    prediction_lead_s: float = 0.0             # extra look-ahead on top of (frame age + servo delay)
    kalman_accel_noise: float = 150.0          # deg/s^2: expected target acceleration (process noise, world frame)
    predictor: str = "cv"                      # PATH PREDICTION: 'imm' (STILL + CV interacting multiple models) | 'cv' (prototype filter)
    imm_q_cv: float = 250.0                    # IMM: CV-model acceleration noise (deg/s^2)
    imm_p_stay: float = 0.97                   # IMM: probability a motion mode persists from one frame to the next
    predict_damp_tau_s: float = 0.0            # forecast assumes the target's speed decays with this time constant (0 = straight line)
    max_prediction_deg: float = 12.0           # cap on the target extrapolation (frame age + servo delay + lead)
    kalman_measurement_noise_px: float = 4.0   # detector jitter of the box centre
    control_max_dt_s: float = 0.2
    pursuit_enabled: bool = True               # target flew OUT of the frame: follow its predicted path instead of freezing at the edge
    pursuit_edge_fraction: float = 0.6         # "left the frame" = last seen beyond this fraction of the half-frame, moving outward ...
    pursuit_min_speed_deg_s: float = 20.0      # ... faster than this
    pursuit_tau_s: float = 0.2                 # predicted speed decays with this time constant (a hand-flicked rocket stops; a flying one slows)
    pursuit_max_deg: float = 12.0              # never travel further than this along the predicted path
    pursuit_time_s: float = 0.8                # then search (below) or hold and wait for re-acquisition
    pursuit_lookahead_s: float = 0.3           # pursue when the PREDICTED image position after this long leaves the edge band
    sustained_window_s: float = 0.33           # a mid-frame loss is pursued only if the motion over this window was steady ...
    sustained_ratio: float = 0.6               # ... (both halves same direction, slower/faster speed ratio >= this)
    pursuit_redecide: bool = True              # re-evaluate the pursue decision every lost frame from where the target should be by now
    reset_filter_on_stop: bool = False         # forget the motion filter when a lost target is NOT pursued
    pursuit_mid_frame: bool = False            # also follow the predicted path when a MOVING target vanishes mid-frame (motion blur)
    keep_filter_when_lost: bool = True         # keep the motion filter (velocity) through a loss; re-acquisition continues the path
    search_enabled: bool = True                # after the predicted path: keep sweeping in the direction the target went ...
    search_speed_deg_s: float = 60.0           # ... at this speed ...
    search_time_s: float = 1.5                 # ... for at most this long ...
    search_max_deg: float = 45.0               # ... and this far (or to the mechanical limit), then hold
    hold_enabled: bool = True                  # stationary hold: once centred and still, the axis LOCKS until the target really moves
    hold_enter_px: float = 20.0                # enter when the AVERAGE error over the last HOLD_ENTER_FRAMES measured frames is inside this ...
    hold_enter_frames: int = 24                # ... (0.8 s at 30 FPS: spans a whole delay-induced wobble) and the axis made no net progress
    hold_exit_px: float = 40.0                 # leave when |error| > this (hysteresis: wider than the enter band) ...
    hold_max_target_speed_deg_s: float = 6.0   # ... or the filtered target speed exceeds this ...
    hold_exit_frames: int = 3                  # ... for this many measured frames in a row (one noisy box cannot unlock it)

    # ------------------------------------------------------------------ tracking / target state machine
    tracker_type: str = "ocsort"
    tracker_gmc_method: str = "none"           # BoT-SORT/TrackTrack camera-motion compensation: none|sparseOptFlow|orb|ecc|sift
    acquire_hits: int = 3                     # N detections ...
    acquire_window: int = 5                    # ... within the last M frames before the servos may move
    control_coast_s: float = 0.1               # CONTROLLER drives on the raw prediction this long after the last detection, then pursues / stops
    coast_time_s: float = 0.5                  # TRACKER keeps the lock through missed detections this long (replay: losses 16.7 -> 4.7 /min)
    reacquire_window_s: float = 3.0            # after TARGET_LOST, look near the last position for this long
    reacquire_hits: int = 2
    gate_size_factor: float = 2.5              # wide gate (acquiring / re-acquiring) = factor * target diagonal ...
    gate_min_px: float = 80.0                  # ... but never smaller than this
    track_gate_factor: float = 1.0             # tight gate while LOCKED = factor * diagonal + 2 * speed * time-since-seen
    relabel_confirm_frames: int = 3            # a track with a DIFFERENT id must be the best match this many frames in a row to take over
    return_to_center_when_lost: bool = False   # original behaviour: hold the last angle
    scan_idle_s: float = 5.0                   # trigger locked + no target this long -> base pose, then zig-zag scan (0 = off)
    scan_angles_deg: List[float] = field(default_factory=lambda: [90.0, 120.0, 140.0, 120.0, 90.0, 70.0, 50.0, 70.0])   # TILT rows (Y1), repeated; pan sweeps end to end on each
    scan_speed_deg_s: float = 150.0            # scan speed (servo top speed ~200)

    # ------------------------------------------------------------------ trigger (OFF by default, see docs/TRIGGER.md)
    trigger_enabled: bool = True 
    trigger_mode: str = "auto_aim"             # "auto_aim" (still 3 s -> aim at impact point -> fire) | "manual" (keypress) | "auto" (original)
    trigger_stable_px: float = 5.0
    trigger_stable_s: float = 3.0
    trigger_center_px: float = 15.0
    trigger_sequence_deg: List[float] = field(default_factory=lambda: [40.0])   # shot: straight to 40 deg, then straight back to rest
    trigger_step_s: float = 0.2
    trigger_cooldown_s: float = 5.0 
    trigger_inhibit_on_friendly: bool = True
    trigger_rearm_after_fire: bool = True      # single shot: the operator must re-arm after every firing
    trigger_lock_deg: float = 40.0             # trigger LOCKED (loaded) position; TRIGGER_REST_DEG (90) = load / release (shot)
    trigger_startup_hold_s: float = 6.0        # launch / R (reload): trigger at 90 (load) this long with NO detection, then locks at 40
    reload_return_window_s: float = 3.0        # R: a target measured this recently -> after the reload, go back to where it was tracked
    reload_confirm_when_loaded: bool = True    # R while the trigger is LOCKED (loaded) opens it = releases the round: needs R twice
    reload_confirm_s: float = 2.0              # ... within this many seconds
    manual_jog_speed_deg_s: float = 30.0       # M (manual control): arrow key held -> camera turns this fast ...
    manual_fine_speed_deg_s: float = 6.0       # ... or this fast with SHIFT held
    manual_tap_deg: float = 0.5                # a short arrow tap moves this far (SHIFT: a fifth of it)
    manual_hold_delay_s: float = 0.25          # continuous motion starts after the arrow has been held this long
    manual_key_timeout_s: float = 0.25         # the HUD repeats a held arrow every 60 ms; silence this long = released (lost key-up)
    manual_on_target_deg: float = 0.75         # manual firing solution: within this on both axes = ON TARGET, fire
    trigger_stable_radius_px: float = 12.0     # auto_aim: "stationary" = image position within this radius of its mean ...
    trigger_stable_cam_deg: float = 0.6        # ... and the camera moved less than this, for TRIGGER_STABLE_S
    aim_barrel_up_cm: float = 3.25             # barrel centre ABOVE the camera centre (measured 3-3.5 cm)
    aim_barrel_right_cm: float = 0.0           # barrel centre RIGHT of the camera centre
    aim_range_cm: float = 75.0                 # fallback range when the target's length cannot be measured
    aim_target_length_cm: float = 21.5         # real length of the target (pink foam rocket, nose to base): range = f * L / length_px
    aim_cal_range_cm: float = 75.0             # projectile speed measurement: this distance ...
    aim_cal_flight_time_s: float = 0.15        # ... in this flight time  -> 5.0 m/s
    aim_zero_range_cm: float = 75.0            # range at which shots hit with NO drop correction (they were perfect at 75 cm)
    aim_target_width_cm: float = 3.30          # effective rocket DIAMETER for the width range (calibrated: 55.2 px at a known 60 cm)
    aim_foreshorten_ratio: float = 1.12        # length range > this x width range -> rocket turned toward the camera -> use width
    aim_x_tol_px: float = 22.0                 # pan: sideways tolerance at the shot (rocket half-width ~ 25 px at 1 m)
    aim_fine_kp_scale: float = 0.5             # pan correction during aiming at half gain (no overshoot through the 0.2 s delay)
    web_ui: bool = False                       # RAVAN 1.0 browser HUD (main.py turns it on; --classic-ui for the OpenCV windows)
    web_ui_host: str = "127.0.0.1"
    web_ui_port: int = 8770
    web_ui_open: bool = True                   # open the HUD in the RAVAN desktop shell (Electron; Chrome / Edge --app fallback)
    startup_sequence: bool = True              # app mode: verified ~10 s power-up (link, tilt, pan, trigger, camera, model)
    startup_tilt_test_deg: float = 20.0        # self-test tilt excursion either side of SERVO_Y1_CENTER
    startup_pan_test_deg: float = 25.0         # self-test pan excursion either side of SERVO_X_CENTER
    startup_trigger_test_deg: float = 75.0     # trigger SAFE travel test: rest (90) -> this -> rest. Never reaches the 40 deg lock.
    startup_move_timeout_s: float = 2.0        # no Arduino confirmation within this -> that check FAILS
    startup_optical_check: bool = True         # also measure the camera image shift during tilt / pan moves (when streaming)
    display_style: str = "hud"                 # "hud" (corner brackets, pills, status bar) | "classic"
    telemetry_window: bool = True              # separate "RAVAN Telemetry" dashboard window
    telemetry_fps: float = 8.0
    aim_range_scale: float = 0.7998             # range calibration: rocket at a KNOWN 60 cm (scripts/calibrate_range.py 60)
    aim_exact_ballistics: bool = True          # exact trajectory solve incl. camera pitch (shooting up / down), not the small-angle model
    aim_gravity_comp: bool = True              # ballistic drop 0.5*g*(R/v)^2 with the barrel elevation implied by the zero range
    aim_trim_x_px: float = 0.0                 # empirical trim after calibration shots (+ = target held further right / lower)
    aim_trim_y_px: float = 0.0
    aim_use_body_centroid: bool = True         # aim at the target's colour centroid (orientation-aware), not its box centre
    aim_deadband_px: float = 4.0               # while aiming: deadband around the impact point (the stationary hold is off)
    aim_settle_s: float = 0.3                  # body must sit on the impact point this long before firing ...
    aim_gap_tolerance_s: float = 0.6           # missed detections up to this long do not cancel stillness / aiming
    aim_timeout_s: float = 3.0                 # ... or the shot is abandoned
    display_crosshair: bool = True             # aesthetic, semi-transparent reticle + impact-point marker
    trigger_toggle_enabled: bool = True         # ENTER in the tracking window toggles the trigger servo rest <-> TRIGGER_TOGGLE_DEG
    trigger_toggle_deg: float = 40.0
    trigger_rest_deg: float = 90.0             # trigger servo (D5) rest position (= firmware trig rest)

    # ------------------------------------------------------------------ safety / lifecycle
    motion_enabled_at_start: bool = False      # operator must press 'e' (or set true) before servos move
    park_on_exit: bool = True
    park_on_fault: bool = False
    frame_stall_timeout_s: float = 1.0
    max_inference_errors: int = 5

    # ------------------------------------------------------------------ display / debug / logging
    trace_enabled: bool = False                # write a per-frame CSV to output/ (for tuning on real hardware)
    display_enabled: bool = True
    debug_enabled: bool = False
    display_max_fps: float = 60.0
    display_scale: float = 1.0
    window_name: str = "RAVAN"
    log_level: str = "INFO"
    log_dir: str = "logs"

    # ------------------------------------------------------------------ helpers
    def resolved_model_path(self) -> str:
        return resolve_path(self.model_path)

    def resolved_fast_model_path(self) -> str:
        return resolve_path(self.fast_model_path)

    def resolved_model_b_path(self) -> str:
        return resolve_path(self.model_b_path)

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
            # utf-8-sig: Windows Notepad saves UTF-8 files with a BOM, which tomllib would otherwise reject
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
    """Parse ``KEY=VALUE`` from ``--set``. VALUE is TOML (``2.0``, ``true``, ``"COM5"``) or a bare string."""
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

    chk(c.device.startswith("cuda") or (c.allow_cpu and c.device == "cpu"),
        "DEVICE must be 'cuda' / 'cuda:N' (set ALLOW_CPU=true to permit 'cpu')")
    chk(c.detector in ("A", "B"), "DETECTOR must be \"A\" or \"B\"")
    chk(0.0 < c.model_b_conf_floor <= c.model_b_retain_confidence_threshold <= c.model_b_confidence_threshold < 1.0,
        "need 0 < MODEL_B_CONF_FLOOR <= MODEL_B_RETAIN_CONFIDENCE_THRESHOLD <= MODEL_B_CONFIDENCE_THRESHOLD < 1")
    chk(c.camera_auto in ("external", "integrated"), "CAMERA_AUTO must be \"external\" or \"integrated\"")
    chk(c.inference_width % 32 == 0 and 64 <= c.inference_width <= 2048, "INFERENCE_WIDTH must be a multiple of 32 in 64..2048")
    chk(c.inference_height % 32 == 0 and 64 <= c.inference_height <= 2048, "INFERENCE_HEIGHT must be a multiple of 32 in 64..2048")
    chk(0.0 < c.nms_confidence_floor < 1.0, "NMS_CONFIDENCE_FLOOR must be in (0,1)")
    chk(c.nms_confidence_floor <= c.retain_confidence_threshold <= c.confidence_threshold < 1.0,
        "need NMS_CONFIDENCE_FLOOR <= RETAIN_CONFIDENCE_THRESHOLD <= CONFIDENCE_THRESHOLD < 1")
    chk(0.0 < c.iou_threshold < 1.0, "IOU_THRESHOLD must be in (0,1)")
    chk(1 <= c.max_detections <= 300, "MAX_DETECTIONS must be 1..300")
    chk(c.warmup_iterations >= 0, "WARMUP_ITERATIONS must be >= 0")
    chk(0 <= c.vram_headroom_mb <= 65536, "VRAM_HEADROOM_MB must be 0..65536")
    chk(bool(c.fast_model_path), "FAST_MODEL_PATH must not be empty")
    chk(bool(c.target_class_name), "TARGET_CLASS_NAME must not be empty")

    chk(-13.0 <= c.camera_exposure <= 0.0, "CAMERA_EXPOSURE must be 0 (auto) or a DirectShow exposure in -13..-1")
    chk(0 <= c.hold_enter_px < c.hold_exit_px, "need 0 <= HOLD_ENTER_PX < HOLD_EXIT_PX (the hysteresis band)")
    chk(0.0 < c.pursuit_edge_fraction < 1.0, "PURSUIT_EDGE_FRACTION must be in (0, 1)")
    chk(c.pursuit_min_speed_deg_s >= 0 and c.pursuit_tau_s > 0 and 0 < c.pursuit_max_deg <= 60 and c.pursuit_time_s > 0,
        "PURSUIT_MIN_SPEED_DEG_S >= 0, PURSUIT_TAU_S > 0, PURSUIT_MAX_DEG in (0, 60], PURSUIT_TIME_S > 0")
    chk(0 < c.search_speed_deg_s <= 360 and c.search_time_s >= 0 and c.search_max_deg >= 0,
        "SEARCH_SPEED_DEG_S in (0, 360], SEARCH_TIME_S / SEARCH_MAX_DEG >= 0")
    chk(0.0 <= c.trigger_toggle_deg <= 180.0, "TRIGGER_TOGGLE_DEG must be 0..180")
    chk(c.hold_enter_frames >= 1 and c.hold_exit_frames >= 1, "HOLD_ENTER_FRAMES / HOLD_EXIT_FRAMES must be >= 1")
    chk(c.hold_max_target_speed_deg_s > 0, "HOLD_MAX_TARGET_SPEED_DEG_S must be > 0")
    chk(c.camera_index >= -1, "CAMERA_INDEX must be -1 (auto: see CAMERA_AUTO) or a camera number >= 0")
    chk(c.camera_backend in CAMERA_BACKENDS, f"CAMERA_BACKEND must be one of {CAMERA_BACKENDS}")
    chk(len(c.camera_fourcc) == 4 or c.camera_fourcc == "", "CAMERA_FOURCC must be 4 characters (e.g. MJPG) or empty")
    chk(160 <= c.camera_width <= 7680 and 120 <= c.camera_height <= 4320, "CAMERA_WIDTH/HEIGHT out of range")
    chk(1 <= c.camera_fps <= 240, "CAMERA_FPS must be 1..240")
    chk(1 <= c.camera_buffer_size <= 10, "CAMERA_BUFFER_SIZE must be 1..10")
    chk(10.0 <= c.camera_hfov_deg <= 170.0, "CAMERA_HFOV_DEG must be 10..170")
    chk(c.camera_stall_timeout_s > 0, "CAMERA_STALL_TIMEOUT_S must be > 0")

    chk(c.baud_rate in (9600, 19200, 38400, 57600, 115200, 230400, 250000, 500000, 1000000), "BAUD_RATE is not a standard rate")
    chk(c.min_command_interval_s >= 0.005, "MIN_COMMAND_INTERVAL_S must be >= 0.005 (servos refresh at 50 Hz)")
    chk(0 < c.keepalive_interval_s <= 0.5, "KEEPALIVE_INTERVAL_S must be in (0, 0.5] (the firmware watchdog is 1 s)")
    chk(c.telemetry_timeout_s > 0, "TELEMETRY_TIMEOUT_S must be > 0")

    for axis, lo, ctr, hi in (("X", c.servo_x_min, c.servo_x_center, c.servo_x_max),
                              ("Y1", c.servo_y1_min, c.servo_y1_center, c.servo_y1_max),
                              ("Y2", c.servo_y2_min, c.servo_y2_center, c.servo_y2_max)):
        chk(0.0 <= lo < hi <= 180.0, f"SERVO_{axis}_MIN/MAX must satisfy 0 <= MIN < MAX <= 180")
        chk(lo <= ctr <= hi, f"SERVO_{axis}_CENTER must lie inside SERVO_{axis}_MIN..MAX")
    chk(c.servo_x_direction in (-1, 1), "SERVO_X_DIRECTION must be -1 or 1")
    chk(c.servo_y_direction in (-1, 1), "SERVO_Y_DIRECTION must be -1 or 1")
    chk(abs(c.servo_y2_offset_deg) <= 30.0, "SERVO_Y2_OFFSET_DEG must be within +-30")

    chk(0 < c.kp_x <= 20 and 0 < c.kp_y <= 20, "KP_X/KP_Y must be in (0, 20] (1/s)")
    chk(c.deadband_x >= 0 and c.deadband_y >= 0, "DEADBAND_X/Y must be >= 0")
    chk(0 < c.max_servo_speed <= 360, "MAX_SERVO_SPEED must be in (0, 360] deg/s (the firmware also limits to 240 deg/s)")
    chk(0 < c.max_servo_acceleration <= 10000, "MAX_SERVO_ACCELERATION must be in (0, 10000] deg/s^2")
    chk(0 <= c.prediction_lead_s <= 0.3, "PREDICTION_LEAD_S must be in [0, 0.3]")
    chk(c.predictor in ("cv", "imm"), "PREDICTOR must be 'cv' or 'imm'")
    chk(c.imm_q_cv > 0 and 0.5 <= c.imm_p_stay < 1.0 and c.predict_damp_tau_s >= 0, "IMM_Q_CV > 0, IMM_P_STAY in [0.5, 1), PREDICT_DAMP_TAU_S >= 0")
    chk(0 < c.control_coast_s <= c.coast_time_s, "need 0 < CONTROL_COAST_S <= COAST_TIME_S")
    chk(0 < c.max_prediction_deg <= 30, "MAX_PREDICTION_DEG must be in (0, 30]")
    chk(0 <= c.feedforward_gain <= 1.0 and 0 <= c.feedforward_gain_fast <= 1.0, "FEEDFORWARD_GAIN / FEEDFORWARD_GAIN_FAST must be in [0, 1]")
    chk(0 <= c.fast_speed_lo_deg_s < c.fast_speed_hi_deg_s, "need 0 <= FAST_SPEED_LO_DEG_S < FAST_SPEED_HI_DEG_S")
    chk(0 <= c.kp_boost <= 20 and c.boost_error_deg >= 0, "KP_BOOST must be in [0, 20], BOOST_ERROR_DEG >= 0")
    chk(0 <= c.servo_delay_s <= 0.5, "SERVO_DELAY_S must be in [0, 0.5]")
    chk(c.kalman_accel_noise > 0 and c.kalman_measurement_noise_px > 0, "Kalman noise values must be > 0")
    chk(0 < c.control_max_dt_s <= 1.0, "CONTROL_MAX_DT_S must be in (0, 1]")

    chk(c.tracker_type in TRACKER_TYPES, f"TRACKER_TYPE must be one of {TRACKER_TYPES}")
    chk(c.tracker_gmc_method in ("none", "sparseOptFlow", "orb", "ecc", "sift"), "TRACKER_GMC_METHOD must be none|sparseOptFlow|orb|ecc|sift")
    chk(1 <= c.acquire_hits <= c.acquire_window <= 30, "need 1 <= ACQUIRE_HITS <= ACQUIRE_WINDOW <= 30")
    chk(c.coast_time_s >= 0 and c.reacquire_window_s >= 0, "COAST_TIME_S / REACQUIRE_WINDOW_S must be >= 0")
    chk(c.reacquire_hits >= 1, "REACQUIRE_HITS must be >= 1")
    chk(1 <= c.relabel_confirm_frames <= 15, "RELABEL_CONFIRM_FRAMES must be 1..15")
    chk(c.gate_size_factor > 0 and c.gate_min_px > 0 and c.track_gate_factor > 0, "GATE_SIZE_FACTOR / GATE_MIN_PX / TRACK_GATE_FACTOR must be > 0")

    chk(c.trigger_mode in ("manual", "auto", "auto_aim"), "TRIGGER_MODE must be 'manual', 'auto' or 'auto_aim'")
    chk(c.trigger_startup_hold_s >= 0 and c.trigger_stable_radius_px > 0 and c.trigger_stable_cam_deg > 0,
        "TRIGGER_STARTUP_HOLD_S >= 0, TRIGGER_STABLE_RADIUS_PX > 0, TRIGGER_STABLE_CAM_DEG > 0")
    chk(c.reload_return_window_s >= 0 and c.reload_confirm_s > 0, "RELOAD_RETURN_WINDOW_S >= 0, RELOAD_CONFIRM_S > 0")
    chk(0 < c.manual_fine_speed_deg_s <= c.manual_jog_speed_deg_s <= 120 and 0 <= c.manual_tap_deg <= 5,
        "need 0 < MANUAL_FINE_SPEED_DEG_S <= MANUAL_JOG_SPEED_DEG_S <= 120 and 0 <= MANUAL_TAP_DEG <= 5")
    chk(c.manual_hold_delay_s >= 0 and 0.1 <= c.manual_key_timeout_s <= 1.0 and c.manual_on_target_deg > 0,
        "MANUAL_HOLD_DELAY_S >= 0, MANUAL_KEY_TIMEOUT_S in 0.1..1, MANUAL_ON_TARGET_DEG > 0")
    chk(c.aim_range_cm > 0 and c.aim_target_length_cm >= 0 and c.aim_cal_range_cm > 0 and c.aim_cal_flight_time_s > 0 and c.aim_zero_range_cm > 0,
        "AIM_RANGE_CM, AIM_CAL_RANGE_CM, AIM_CAL_FLIGHT_TIME_S, AIM_ZERO_RANGE_CM must be > 0, AIM_TARGET_LENGTH_CM >= 0")
    chk(c.aim_settle_s >= 0 and c.aim_timeout_s > c.aim_settle_s, "need 0 <= AIM_SETTLE_S < AIM_TIMEOUT_S")
    chk(c.trigger_step_s > 0 and c.trigger_cooldown_s >= 0 and c.trigger_stable_s > 0, "trigger timings must be positive")
    chk(0.0 <= c.trigger_rest_deg <= 180.0, "TRIGGER_REST_DEG must be in 0..180")
    chk(0.0 < c.startup_tilt_test_deg <= 40.0, "STARTUP_TILT_TEST_DEG must be in (0, 40]")
    chk(0.0 < c.startup_pan_test_deg <= 60.0, "STARTUP_PAN_TEST_DEG must be in (0, 60]")
    chk(0.0 <= c.startup_trigger_test_deg <= 180.0, "STARTUP_TRIGGER_TEST_DEG must be in 0..180")
    chk(c.startup_move_timeout_s > 0.0, "STARTUP_MOVE_TIMEOUT_S must be > 0")
    chk(all(0.0 <= a <= 180.0 for a in c.trigger_sequence_deg) and len(c.trigger_sequence_deg) >= 1,
        "TRIGGER_SEQUENCE_DEG must be a non-empty list of angles in 0..180")
    chk(c.scan_idle_s >= 0.0 and c.scan_speed_deg_s > 0.0 and len(c.scan_angles_deg) >= 1
        and all(0.0 <= a <= 180.0 for a in c.scan_angles_deg),
        "SCAN_IDLE_S must be >= 0, SCAN_SPEED_DEG_S > 0, SCAN_ANGLES_DEG a non-empty list of angles in 0..180")

    chk(c.frame_stall_timeout_s > 0, "FRAME_STALL_TIMEOUT_S must be > 0")
    chk(c.max_inference_errors >= 1, "MAX_INFERENCE_ERRORS must be >= 1")
    chk(0 < c.display_max_fps <= 240 and 0.1 <= c.display_scale <= 4.0, "DISPLAY_MAX_FPS / DISPLAY_SCALE out of range")
    chk(c.log_level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR"), "LOG_LEVEL must be DEBUG/INFO/WARNING/ERROR")
    return p
