# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""OC-SORT tracker from ultralytics 8.4.171 (ultralytics/trackers), vendored without PyTorch. See _ops.py.

OCSORT_DEFAULTS = ultralytics/cfg/trackers/ocsort.yaml of the same version (tracker.py overrides the thresholds exactly as on the PC)."""
from .oc_sort import OCSORT

OCSORT_DEFAULTS = {
    "tracker_type": "ocsort",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "fuse_score": True,
    "delta_t": 3,
    "inertia": 0.2,
    "use_byte": False,
}

__all__ = ("OCSORT", "OCSORT_DEFAULTS")
