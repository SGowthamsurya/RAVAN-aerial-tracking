"""detr_inference engine contract, independent of any trained model (uses a tiny stand-in network). Needs CUDA."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

from detr_inference import _DetrBase                                  # noqa: E402
from detections import Detections                                     # noqa: E402


class Stub(_DetrBase):
    """res 64, a conv 'network', and a decoder that returns whatever self.rows says."""
    rows = None

    def _load(self):
        self.res = 64
        self.net = torch.nn.Conv2d(3, 4, 3, padding=1).cuda().half().eval()
        self.n_params = sum(p.numel() for p in self.net.parameters())

    def _normalise(self, x):
        return x.to(self.dtype)

    def _forward(self):
        return self.net(self._inp)

    def _decode(self, out, frame_hw):
        return self.rows if self.rows is not None else torch.zeros((0, 6), device=self.device)


def frame(h=72, w=128):
    return np.random.default_rng(1).integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_empty_result_does_not_break_timing_and_returns_no_detections():
    e = Stub("stub")
    e.warmup((72, 128), iterations=3)
    for _ in range(5):                                                # the intermittent bug needed several frames to show up
        d, tm = e.infer(frame())
        assert isinstance(d, Detections) and len(d) == 0
        assert tm.total_ms > 0 and tm.gpu_infer_ms >= 0 and tm.nms_ms == 0.0


def test_rows_become_standard_detections_in_camera_pixels():
    e = Stub("stub")
    e.warmup((72, 128), iterations=3)
    e.rows = torch.tensor([[10, 20, 50, 60, 0.9, 0], [70, 5, 100, 40, 0.4, 1]], device="cuda")
    d, _ = e.infer(frame())
    assert len(d) == 2 and d.cls.tolist() == [0, 1] and d.xyxy.shape == (2, 4)
    assert d.conf[0] == pytest.approx(0.9, abs=1e-6) and d.xyxy[0].tolist() == [10, 20, 50, 60]


def test_cuda_graph_is_used_and_consistent():
    e = Stub("stub", cuda_graph=True)
    e.warmup((72, 128), iterations=3)
    assert e.using_graph
    e.rows = torch.tensor([[1, 2, 3, 4, 0.5, 0]], device="cuda")
    a, _ = e.infer(frame())
    b, _ = e.infer(frame())
    assert a.xyxy.tolist() == b.xyxy.tolist()


def test_bad_frame_is_rejected_not_silently_processed():
    e = Stub("stub")
    e.warmup((72, 128), iterations=3)
    from inference import InferenceError
    with pytest.raises(InferenceError):
        e.infer(np.zeros((72, 128), np.uint8))


def test_interface_matches_what_the_app_reads():
    e = Stub("stub")
    for attr in ("names", "net", "dtype", "using_graph", "frames", "frames_since_reset", "foe_id", "friendly_ids"):
        assert hasattr(e, attr)
    info = e.info()
    assert info["classes"] == e.names and info["model_dtype"] == "float16"
    e.reset_state()
    assert e.frames_since_reset == 0


# ------------------------------------------------------------------ colour resolution of Foe / Friendly
def _scene():
    f = np.full((200, 300, 3), 120, np.uint8)                      # grey background
    f[40:140, 40:90] = (30, 30, 230)                               # BGR red rocket body
    f[40:140, 180:230] = (40, 200, 40)                             # BGR green rocket body
    return f


def test_colour_resolve_assigns_foe_and_friendly_by_colour_regardless_of_the_network_class():
    from detr_inference import colour_resolve
    d = Detections.from_rows(np.array([[40, 40, 90, 140, 0.9, 1], [180, 40, 230, 140, 0.8, 0]], np.float32))      # network said: red=Friendly, green=Foe (wrong both)
    r = colour_resolve(_scene(), d)
    assert len(r) == 2
    by_x = {int(b[0]): int(c) for b, c in zip(r.xyxy, r.cls)}
    assert by_x[40] == 0 and by_x[180] == 1                           # red -> Foe(0), green -> Friendly(1)


def test_colour_resolve_collapses_the_same_object_reported_under_two_classes():
    from detr_inference import colour_resolve
    d = Detections.from_rows(np.array([[40, 40, 90, 140, 0.9, 0], [41, 41, 91, 141, 0.6, 1]], np.float32))
    r = colour_resolve(_scene(), d)
    assert len(r) == 1 and r.cls[0] == 0 and r.conf[0] == pytest.approx(0.9, abs=1e-6)


def test_colour_resolve_uses_the_centre_so_a_red_background_does_not_flip_a_green_rocket():
    from detr_inference import colour_resolve
    f = np.full((200, 300, 3), (30, 30, 230), np.uint8)             # red wall everywhere
    f[60:140, 130:170] = (40, 200, 40)                               # green rocket in the middle of the box
    d = Detections.from_rows(np.array([[100, 40, 200, 160, 0.9, 0]], np.float32))      # box is mostly red wall
    r = colour_resolve(f, d)
    assert r.cls[0] == 1


def test_colour_resolve_leaves_empty_and_unknown_colour_boxes_sane():
    from detr_inference import colour_resolve
    assert len(colour_resolve(_scene(), Detections.empty())) == 0
    grey = Detections.from_rows(np.array([[130, 150, 170, 190, 0.7, 1]], np.float32))      # a grey patch: neither red nor green -> default Foe (the cautious class)
    assert colour_resolve(_scene(), grey).cls[0] == 0


def test_engine_flag_applies_colour_resolution_in_infer():
    e = Stub("stub", color_resolve=True)
    e.warmup((200, 300), iterations=2)
    e.rows = torch.tensor([[40, 40, 90, 140, 0.9, 1]], device="cuda")           # network says Friendly; the box is red
    d, _ = e.infer(_scene())
    assert d.cls.tolist() == [0]
    assert "colour-resolved" in e.info()["head"]
