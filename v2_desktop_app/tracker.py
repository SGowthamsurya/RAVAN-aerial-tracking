"""Target tracking: tracker backend + deterministic target selection + the target state machine.

Why this exists: the original code let EVERY confident Foe box in EVERY frame drive the servos. Here exactly one target is
selected and kept; the servos only ever see that target, and only after temporal confirmation.

States
    SAFE_IDLE    pipeline fault / disabled: detections ignored, nothing is commanded
    SEARCHING    no target
    ACQUIRING    a candidate was seen; servos still do NOT move until it is confirmed (ACQUIRE_HITS of ACQUIRE_WINDOW frames)
    TRACKING     locked target. Detection present -> "move"; briefly absent (<= COAST_TIME_S) -> "coast" (controller predicts)
    TARGET_LOST  target gone for longer than COAST_TIME_S: servos hold; we look near the last position for REACQUIRE_WINDOW_S
    REACQUIRING  something plausible reappeared near the last position; needs REACQUIRE_HITS consecutive frames

Target selection (deterministic, in this order): 1) the existing locked target (by track id, else by spatial continuity),
2) highest-confidence valid Foe, 3) larger box, 4) lower track id / position. No random switching: while the locked target
is still detected nothing else can take over, whatever its confidence.
"""
from __future__ import annotations

import enum
import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from config import Config
from detections import Detections, Track, iou

log = logging.getLogger("ravan.tracker")


class TargetState(enum.Enum):
    SAFE_IDLE = "SAFE_IDLE"
    SEARCHING = "SEARCHING"
    ACQUIRING = "ACQUIRING"
    TRACKING = "TRACKING"
    TARGET_LOST = "TARGET_LOST"
    REACQUIRING = "REACQUIRING"


# --------------------------------------------------------------------------- backends
class TrackerBackend(Protocol):
    name: str
    needs_frame: bool

    def update(self, det: Detections, frame: Optional[np.ndarray]) -> List[Track]: ...
    def reset(self) -> None: ...


class NoTracker:
    """TRACKER_TYPE='none': no IDs, selection relies on spatial continuity only (baseline for comparisons)."""
    name = "none"
    needs_frame = False

    def update(self, det: Detections, frame: Optional[np.ndarray] = None) -> List[Track]:
        return [Track(-1, det.xyxy[i].copy(), float(det.conf[i]), int(det.cls[i])) for i in range(len(det))]

    def reset(self) -> None:
        pass


class UltralyticsBackend:
    """Adapter around the tracker classes shipped with Ultralytics (ByteTrack, BoT-SORT, OC-SORT, FastTracker, ...).

    The classes are used standalone (no ``model.track()``): we already own the detections, and keeping inference outside
    Ultralytics' predictor lets us keep the GPU pipeline free of its per-frame CPU round trips.
    """

    def __init__(self, cfg: Config, kind: str, allow_frame: bool = True) -> None:
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")            # never pip-install anything behind the user's back
        from ultralytics.cfg import IterableSimpleNamespace              # noqa: WPS433 (lazy import: heavy)
        from ultralytics.utils import YAML
        try:
            from ultralytics.trackers.track import TRACKER_MAP
        except ImportError as exc:
            missing = getattr(exc, "name", "") or str(exc)
            hint = " (install it with: pip install lapx)" if "lap" in str(missing) else ""
            raise RuntimeError(f"cannot import the Ultralytics trackers: missing module '{missing}'{hint}") from exc
        yaml_name = {"fasttrack": "fasttrack", "ocsort": "ocsort", "deepocsort": "deepocsort",
                     "tracktrack": "tracktrack", "botsort": "botsort", "bytetrack": "bytetrack"}[kind]
        import ultralytics
        yaml_path = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", f"{yaml_name}.yaml")
        if not os.path.exists(yaml_path):
            raise RuntimeError(f"tracker '{kind}' is not available in the installed ultralytics {ultralytics.__version__} "
                               f"(needs >= 8.4.63 for ocsort/fasttrack/tracktrack/deepocsort)")
        raw = dict(YAML.load(yaml_path))
        ttype = raw.get("tracker_type", kind)
        if ttype not in TRACKER_MAP:
            raise RuntimeError(f"tracker_type '{ttype}' missing from ultralytics TRACKER_MAP {sorted(TRACKER_MAP)}")
        # align the tracker's confidence tiers with ours: high tier = valid Foe, low tier = down to the NMS floor
        for key, val in (("track_high_thresh", cfg.confidence_threshold), ("new_track_thresh", cfg.confidence_threshold),
                         ("track_low_thresh", max(cfg.nms_confidence_floor - 0.01, 0.01))):
            if key in raw:
                raw[key] = val
        if "with_reid" in raw:
            raw["with_reid"] = False                                    # single target, no appearance model needed
        if "use_byte" in raw:
            raw["use_byte"] = True                                      # OC-SORT: let 0.25-0.5 detections keep an existing track alive
        if "gmc_method" in raw:                                         # camera-motion compensation: explicit choice, off by default
            raw["gmc_method"] = cfg.tracker_gmc_method if allow_frame else "none"
        raw.setdefault("device", "cpu")                                 # only read by ReID encoders (disabled)
        self.args = IterableSimpleNamespace(**raw)
        self._cls: Any = TRACKER_MAP[ttype]
        self._tracker: Any
        try:
            self._tracker = self._cls(args=self.args)                   # ultralytics >= 8.4
        except TypeError:
            self._tracker = self._cls(args=self.args, frame_rate=30)  # type: ignore[call-arg]  # ultralytics 8.3.x
        self.name = kind
        self.needs_frame = self.needs_frame_for(raw)

    @staticmethod
    def needs_frame_for(raw: Dict[str, Any]) -> bool:
        return str(raw.get("gmc_method", "none")).lower() not in ("none", "") or bool(raw.get("with_reid", False))

    def reset(self) -> None:
        self._tracker.reset()

    def update(self, det: Detections, frame: Optional[np.ndarray]) -> List[Track]:
        arr = np.asarray(self._tracker.update(det, frame), dtype=np.float32)
        if arr.size == 0:
            return []
        arr = arr.reshape(-1, arr.shape[-1])                  # rows: x1 y1 x2 y2 track_id score cls idx
        return [Track(int(r[4]), r[:4].copy(), float(r[5]), int(r[6])) for r in arr]


def make_backend(cfg: Config) -> TrackerBackend:
    kind = cfg.tracker_type
    return NoTracker() if kind == "none" else UltralyticsBackend(cfg, kind)


# --------------------------------------------------------------------------- observation
@dataclass
class TargetObservation:
    state: TargetState
    action: str = "hold"                          # "move" | "coast" | "hold"
    track_id: int = -1
    box: Optional[np.ndarray] = None              # xyxy of the target in camera px (measured, or last known while coasting)
    center: Optional[Tuple[float, float]] = None
    conf: float = 0.0
    measured: bool = False
    friendly_present: bool = False
    n_foe: int = 0
    reason: str = ""
    time_in_state: float = 0.0
    tracks: List[Track] = field(default_factory=list)       # all Foe tracks this frame (for display)


# --------------------------------------------------------------------------- state machine
class TargetTracker:
    ID_BONUS = 0.4          # a track keeping the locked id is preferred unless another is > 0.4 target-diagonals closer to the prediction
    SAME_OBJECT_IOU = 0.7   # a box overlapping the last known target box this much is the same object, whatever id it carries

    def __init__(self, cfg: Config, backend: TrackerBackend, frame_size: Tuple[int, int], foe_id: int,
                 friendly_ids: Sequence[int]) -> None:
        self.cfg = cfg
        self.backend = backend
        self.frame_w, self.frame_h = frame_size
        self.foe_id = foe_id
        self.friendly_ids = np.asarray(sorted(friendly_ids), dtype=np.int32)
        self.state = TargetState.SEARCHING
        self.transitions: Deque[Tuple[float, TargetState, TargetState, str]] = deque(maxlen=200)
        self._t_state = 0.0
        self._safe = False
        self._locked_id = -1
        self._last_box: Optional[np.ndarray] = None
        self._last_center: Optional[Tuple[float, float]] = None
        self._last_seen_t = 0.0
        self._last_meas_t: Optional[float] = None
        self._vel = (0.0, 0.0)
        self._lost_since = 0.0
        self._cand_id = -1
        self._cand_box: Optional[np.ndarray] = None
        self._hits: Deque[bool] = deque(maxlen=cfg.acquire_window)
        self._reacq_hits = 0
        self._conf = 0.0
        self._pending_id = -2                  # candidate id waiting to take over the lock (see _tracking)
        self._pending_hits = 0

    # ------------------------------------------------------------------ control from the pipeline
    def set_safe_idle(self, safe: bool, reason: str = "", t: float = 0.0) -> None:
        if safe and not self._safe:
            self._safe = True
            self._go(TargetState.SAFE_IDLE, t, reason or "fault")
            self._clear_lock()
            self.backend.reset()
        elif not safe and self._safe:
            self._safe = False
            self._go(TargetState.SEARCHING, t, reason or "cleared")

    wide_reacquire = False          # set by the pipeline while the controller pursues / searches along the predicted path

    def reset(self, t: float = 0.0) -> None:
        self._clear_lock()
        self.backend.reset()
        if not self._safe:
            self._go(TargetState.SEARCHING, t, "reset")

    @property
    def locked(self) -> bool:
        return self.state in (TargetState.TRACKING, TargetState.TARGET_LOST, TargetState.REACQUIRING)

    # ------------------------------------------------------------------ helpers
    def _go(self, new: TargetState, t: float, why: str) -> None:
        if new is self.state:
            return
        log.info("target %s -> %s (%s)", self.state.value, new.value, why)
        self.transitions.append((t, self.state, new, why))
        self.state = new
        self._t_state = t

    def _clear_lock(self) -> None:
        self._locked_id = -1
        self._last_box = self._last_center = None
        self._last_meas_t = None
        self._vel = (0.0, 0.0)
        self._cand_id, self._cand_box = -1, None
        self._hits.clear()
        self._reacq_hits = 0
        self._pending_id, self._pending_hits = -2, 0

    def _gate_px(self, box: Optional[np.ndarray], grow: float = 1.0) -> float:
        """Wide gate used while the target is NOT currently locked (acquiring / re-acquiring)."""
        diag = 0.0 if box is None else math.hypot(float(box[2] - box[0]), float(box[3] - box[1]))
        return max(self.cfg.gate_min_px, self.cfg.gate_size_factor * diag) * grow

    def _track_gate_px(self, box: Optional[np.ndarray], elapsed: float) -> float:
        """Tight, motion-based gate for continuing a LOCKED target: a box-size allowance plus what the target could have moved
        since it was last seen. (A gate of 2.5 diagonals let a second Foe 300 px away take over after ONE missed detection.)"""
        diag = 0.0 if box is None else math.hypot(float(box[2] - box[0]), float(box[3] - box[1]))
        speed = math.hypot(self._vel[0], self._vel[1])
        return max(0.5 * self.cfg.gate_min_px, self.cfg.track_gate_factor * diag) + 2.0 * speed * max(elapsed, 0.0)

    def _predicted_center(self, t: float) -> Optional[Tuple[float, float]]:
        if self._last_center is None:
            return None
        dt = min(max(t - self._last_seen_t, 0.0), 0.5)
        return self._last_center[0] + self._vel[0] * dt, self._last_center[1] + self._vel[1] * dt

    def _rank_key(self, tr: Track) -> Tuple:
        """Deterministic ordering for choosing a NEW target: confidence first, size as a bonus, id/position as tie-breaks."""
        area_frac = min(tr.area / (0.05 * self.frame_w * self.frame_h), 1.0)
        cx, cy = tr.center
        return (-(tr.conf + 0.1 * area_frac), tr.id, round(cx, 1), round(cy, 1))

    def _match_candidate(self, tracks: List[Track], ref_id: int, ref_box: Optional[np.ndarray], ref_center: Optional[Tuple[float, float]],
                         min_conf: float, gate: float) -> Optional[Track]:
        """The track that continues a known target.

        Ranked by distance to the PREDICTED position (in units of the target's size), with a bonus for carrying the same tracker id.
        The id is a hint, not a trump card: when two boxes cross, trackers swap ids, while motion consistency still tells them apart.
        """
        pool = [t for t in tracks if t.conf >= min_conf]
        if ref_center is None:
            for t in pool:                                      # no position reference at all: fall back to the id
                if ref_id >= 0 and t.id == ref_id:
                    return t
            return None
        diag = max(math.hypot(float(ref_box[2] - ref_box[0]), float(ref_box[3] - ref_box[1])) if ref_box is not None else 0.0, 20.0)
        best: Optional[Track] = None
        best_key = None
        for t in pool:
            cx, cy = t.center
            d = math.hypot(cx - ref_center[0], cy - ref_center[1])
            if d > gate:
                continue
            cost = d / diag - (self.ID_BONUS if (ref_id >= 0 and t.id == ref_id) else 0.0)
            ov = iou(ref_box, t.xyxy) if ref_box is not None else 0.0
            key = (cost, -ov, -t.conf, t.id)                   # closest to the prediction, then overlap, then confidence
            if best_key is None or key < best_key:
                best, best_key = t, key
        return best

    def _remember(self, tr: Track, t: float) -> None:
        c = tr.center
        if self._last_center is not None and self._last_meas_t is not None and t > self._last_meas_t:
            dt = t - self._last_meas_t
            vx, vy = (c[0] - self._last_center[0]) / dt, (c[1] - self._last_center[1]) / dt
            lim = 2000.0
            vx, vy = max(-lim, min(lim, vx)), max(-lim, min(lim, vy))
            self._vel = (0.5 * self._vel[0] + 0.5 * vx, 0.5 * self._vel[1] + 0.5 * vy)
        self._last_center, self._last_box = c, tr.xyxy.copy()
        self._last_seen_t = self._last_meas_t = t
        self._conf = tr.conf

    # ------------------------------------------------------------------ main entry
    def update(self, dets: Detections, t: float, frame: Optional[np.ndarray] = None) -> TargetObservation:
        cfg = self.cfg
        if self._safe:
            return TargetObservation(TargetState.SAFE_IDLE, reason="safe idle", time_in_state=t - self._t_state)

        foe_mask = (dets.cls == self.foe_id) & (dets.conf >= cfg.nms_confidence_floor)
        friendly_present = bool(len(self.friendly_ids) and np.any(np.isin(dets.cls, self.friendly_ids) & (dets.conf >= cfg.confidence_threshold)))
        foe = dets.select(foe_mask)
        tracks = self.backend.update(foe, frame if self.backend.needs_frame else None)     # must run every frame (ages tracks)
        obs = TargetObservation(self.state, friendly_present=friendly_present, n_foe=len(tracks), tracks=tracks)

        st = self.state
        if st is TargetState.SEARCHING:
            self._searching(tracks, t, obs)
        elif st is TargetState.ACQUIRING:
            self._acquiring(tracks, t, obs)
        elif st is TargetState.TRACKING:
            self._tracking(tracks, t, obs)
        elif st is TargetState.TARGET_LOST:
            self._lost(tracks, t, obs)
        elif st is TargetState.REACQUIRING:
            self._reacquiring(tracks, t, obs)
        obs.state = self.state
        obs.time_in_state = t - self._t_state
        if self.state is TargetState.TRACKING:
            obs.action = "move" if obs.measured else "coast"
            obs.track_id = self._locked_id
            obs.box = self._last_box
            obs.center = self._last_center
            obs.conf = self._conf
        return obs

    # ------------------------------------------------------------------ per-state logic
    def _valid(self, tracks: List[Track]) -> List[Track]:
        return [tr for tr in tracks if tr.conf >= self.cfg.confidence_threshold]

    def _searching(self, tracks: List[Track], t: float, obs: TargetObservation) -> None:
        valid = sorted(self._valid(tracks), key=self._rank_key)
        if not valid:
            return
        c = valid[0]
        self._cand_id, self._cand_box = c.id, c.xyxy.copy()
        self._last_center, self._last_box, self._last_seen_t = c.center, c.xyxy.copy(), t
        self._hits.clear()
        self._hits.append(True)
        self._go(TargetState.ACQUIRING, t, f"candidate id={c.id} conf={c.conf:.2f}")
        self._maybe_confirm(c, t, obs)

    def _acquiring(self, tracks: List[Track], t: float, obs: TargetObservation) -> None:
        cfg = self.cfg
        ref_center = self._last_center
        c = self._match_candidate(tracks, self._cand_id, self._cand_box, ref_center, cfg.confidence_threshold, self._gate_px(self._cand_box))
        if c is not None:
            self._cand_id, self._cand_box = c.id, c.xyxy.copy()
            self._last_center, self._last_box, self._last_seen_t = c.center, c.xyxy.copy(), t
            self._hits.append(True)
            self._maybe_confirm(c, t, obs)
            return
        valid = sorted(self._valid(tracks), key=self._rank_key)
        if valid and not any(self._hits):                    # old candidate fully gone: switch to the best new one
            c = valid[0]
            self._cand_id, self._cand_box = c.id, c.xyxy.copy()
            self._last_center, self._last_box, self._last_seen_t = c.center, c.xyxy.copy(), t
            self._hits.clear()
            self._hits.append(True)
            return
        self._hits.append(False)
        if len(self._hits) == self._hits.maxlen and not any(self._hits):
            self._clear_lock()
            self._go(TargetState.SEARCHING, t, "candidate vanished before confirmation")

    def _maybe_confirm(self, c: Track, t: float, obs: TargetObservation) -> None:
        if sum(self._hits) >= self.cfg.acquire_hits:
            self._locked_id = c.id
            self._remember(c, t)
            self._go(TargetState.TRACKING, t, f"confirmed id={c.id} ({sum(self._hits)}/{len(self._hits)} frames)")
            obs.measured = True

    def _tracking(self, tracks: List[Track], t: float, obs: TargetObservation) -> None:
        cfg = self.cfg
        pc = self._predicted_center(t)
        m = self._match_candidate(tracks, self._locked_id, self._last_box, pc, cfg.retain_confidence_threshold,
                                  self._track_gate_px(self._last_box, t - self._last_seen_t))
        if m is not None:
            same = (m.id == self._locked_id or m.id < 0 or self._locked_id < 0               # id unknown (no tracker) counts as "same"
                    or (self._last_box is not None and iou(self._last_box, m.xyxy) >= self.SAME_OBJECT_IOU))   # same box, new label
            if not same:
                # a DIFFERENT id at the predicted position: either the tracker re-labelled our target, or another object took its
                # place. Require consecutive confirmation while the controller coasts; the original id coming back cancels it.
                self._pending_hits = self._pending_hits + 1 if m.id == self._pending_id else 1
                self._pending_id = m.id
                if self._pending_hits < cfg.relabel_confirm_frames:
                    obs.measured = False
                    if t - self._last_seen_t > cfg.coast_time_s:
                        self._lost_since = t
                        self._reacq_hits = 0
                        self._cand_id, self._cand_box = -1, None
                        self._go(TargetState.TARGET_LOST, t, f"no confirmed detection for {t - self._last_seen_t:.2f}s")
                    return
                log.info("tracker re-labelled target id %d -> %d (confirmed over %d frames)", self._locked_id, m.id, self._pending_hits)
                self._locked_id = m.id
            self._pending_id, self._pending_hits = -2, 0
            self._remember(m, t)
            obs.measured = True
            return
        self._pending_id, self._pending_hits = -2, 0
        if t - self._last_seen_t <= cfg.coast_time_s:
            obs.measured = False                               # coasting: the controller keeps predicting
            return
        self._lost_since = t
        self._reacq_hits = 0
        self._cand_id, self._cand_box = -1, None
        self._go(TargetState.TARGET_LOST, t, f"no detection for {t - self._last_seen_t:.2f}s")

    def _lost(self, tracks: List[Track], t: float, obs: TargetObservation) -> None:
        cfg = self.cfg
        elapsed = t - self._lost_since
        if elapsed > cfg.reacquire_window_s:
            self._clear_lock()
            self.backend.reset()
            self._go(TargetState.SEARCHING, t, "reacquire window expired")
            return
        grow = 1.0 + 2.0 * min(elapsed / max(cfg.reacquire_window_s, 1e-6), 1.0)      # gate widens from 1x to 3x
        pc = self._predicted_center(t)
        # while the controller follows the predicted path / searches, the camera itself moves: the target can reappear anywhere
        gate = 1e9 if self.wide_reacquire else self._gate_px(self._last_box, grow)
        c = self._match_candidate(tracks, -1, self._last_box, pc, cfg.confidence_threshold, gate)
        if c is None:
            return
        self._cand_id, self._cand_box = c.id, c.xyxy.copy()
        self._reacq_hits = 1
        self._go(TargetState.REACQUIRING, t, f"candidate id={c.id} near last position")
        if self._reacq_hits >= cfg.reacquire_hits:
            self._finish_reacquire(c, t, obs)

    def _reacquiring(self, tracks: List[Track], t: float, obs: TargetObservation) -> None:
        cfg = self.cfg
        c = self._match_candidate(tracks, self._cand_id, self._cand_box,
                                  None if self._cand_box is None else ((self._cand_box[0] + self._cand_box[2]) / 2, (self._cand_box[1] + self._cand_box[3]) / 2),
                                  cfg.confidence_threshold, self._gate_px(self._cand_box))
        if c is None:
            self._reacq_hits = 0
            self._go(TargetState.TARGET_LOST, t, "reacquisition candidate vanished")
            return
        self._cand_id, self._cand_box = c.id, c.xyxy.copy()
        self._reacq_hits += 1
        if self._reacq_hits >= cfg.reacquire_hits:
            self._finish_reacquire(c, t, obs)

    def _finish_reacquire(self, c: Track, t: float, obs: TargetObservation) -> None:
        self._locked_id = c.id
        self._vel = (0.0, 0.0)
        self._last_meas_t = None
        self._remember(c, t)
        self._go(TargetState.TRACKING, t, f"reacquired id={c.id}")
        obs.measured = True
