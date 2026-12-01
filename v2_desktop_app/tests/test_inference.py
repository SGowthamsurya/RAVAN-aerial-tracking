"""Inference tests. The pure-numpy tests always run; the GPU tests are skipped when CUDA is not actually usable."""
import dataclasses
import glob
import os

import numpy as np
import pytest

import config as C
from detections import Detections
from inference import letterbox_params, nms_numpy, probe_cuda

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = sorted(glob.glob(os.path.join(os.path.dirname(ROOT), "Model", "Yolo", "Imag", "*.jp*g")))


# ------------------------------------------------------------------ letterbox geometry (coordinate correctness)
@pytest.mark.parametrize("fh,fw", [(720, 1280), (480, 640), (1280, 720), (1080, 1920), (600, 600)])
@pytest.mark.parametrize("ih,iw", [(384, 640), (640, 640), (288, 512), (480, 640)])
def test_letterbox_roundtrip_and_fit(fh, fw, ih, iw):
    r, nw, nh, left, top = letterbox_params(fh, fw, ih, iw)
    assert nw <= iw and nh <= ih and left >= 0 and top >= 0
    assert abs(left - (iw - nw) / 2) <= 1 and abs(top - (ih - nh) / 2) <= 1               # centred
    rng = np.random.default_rng(1)
    pts = rng.uniform([0, 0], [fw, fh], size=(50, 2))
    fwd = pts * r + np.array([left, top])                                                    # frame -> network input
    back = (fwd - np.array([left, top])) / r                                                 # exactly what _candidates() does
    assert np.allclose(back, pts, atol=1e-6)
    assert (fwd[:, 0] >= left - 1e-6).all() and (fwd[:, 0] <= left + nw + 1e-6).all()
    centre_in = np.array([fw / 2, fh / 2]) * r + np.array([left, top])
    assert abs(centre_in[0] - iw / 2) <= 1.0 and abs(centre_in[1] - ih / 2) <= 1.0           # frame centre stays at network centre


def test_aspect_ratio_is_preserved_not_stretched():
    r, nw, nh, _, _ = letterbox_params(720, 1280, 384, 640)
    assert (nw, nh) == (640, 360)                                                            # 16:9 preserved (old code stretched)
    assert abs(nw / nh - 1280 / 720) < 0.01


# ------------------------------------------------------------------ NMS
def test_nms_basic_and_class_aware():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300], [0, 0, 100, 100]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    cls = np.array([0, 0, 0, 1], dtype=np.float32)
    keep = nms_numpy(boxes, scores, cls, 0.7, 30)
    assert list(keep) == [0, 2, 3]                       # #1 suppressed by #0 (same class); #3 survives (other class)
    assert list(nms_numpy(boxes, scores, cls, 0.7, 2)) == [0, 2]                              # max_det truncation
    assert len(nms_numpy(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), 0.7, 30)) == 0


def test_nms_matches_torchvision():
    tv = pytest.importorskip("torchvision")
    import torch
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(1, 120))
        xy = rng.uniform(0, 600, (n, 2))
        wh = rng.uniform(10, 200, (n, 2))
        boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
        scores = rng.uniform(0.25, 1.0, n).astype(np.float32)
        cls = rng.integers(0, 2, n).astype(np.float32)
        ref = tv.ops.batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(cls).long(), 0.7).numpy()
        got = nms_numpy(boxes, scores, cls, 0.7, 1000)
        assert sorted(ref.tolist()) == sorted(got.tolist())


def test_detections_container():
    d = Detections.from_rows(np.array([[10, 20, 30, 60, 0.9, 0], [0, 0, 5, 5, 0.3, 1]], np.float32))
    assert len(d) == 2 and d.cls.dtype == np.int32
    assert np.allclose(d.xywh[0], [20, 40, 20, 40])
    assert np.allclose(d.centers()[0], [20, 40])
    assert len(d.select(d.conf > 0.5)) == 1 and len(Detections.empty()) == 0 and Detections.empty().xywh.shape == (0, 4)


# ------------------------------------------------------------------ GPU tests
@pytest.fixture(scope="module")
def cuda():
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable here: " + rep.error)
    return rep


@pytest.fixture(scope="module")
def engine(cuda):
    from inference import GPUInference
    cfg = dataclasses.replace(C.Config(), warmup_iterations=5)
    eng = GPUInference(cfg)
    eng.warmup((720, 1280))
    yield eng
    eng.close()


def _frame(i=0):
    import cv2
    from camera import letterbox_to
    if not IMAGES:
        pytest.skip("workspace images not present")
    return letterbox_to(cv2.imread(IMAGES[i]), 1280, 720)


def test_engine_reports_cuda_fp16_and_classes(engine):
    info = engine.info()
    assert info["model_device"].startswith("cuda") and info["model_dtype"] == "float16"
    assert info["classes"] == {0: "Foe", 1: "Friendly"} and engine.foe_id == 0 and engine.friendly_ids == [1]


def test_matches_ultralytics_reference_predict(engine):
    """My GPU letterbox/NMS pipeline must agree with Ultralytics' own predict() on the same network and image size."""
    from ultralytics import YOLO
    ref = YOLO(engine.model_path, task="detect")
    agree = total = 0
    for i in range(0, min(len(IMAGES), 60), 3):
        fr = _frame(i)
        ours, _ = engine.infer(fr)
        r = ref.predict(fr, imgsz=(engine.in_h, engine.in_w), conf=engine.cfg.nms_confidence_floor, iou=engine.cfg.iou_threshold,
                        half=True, device="cuda", verbose=False)[0].boxes
        rb, rc, rk = r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy()
        total += 1
        if len(ours) == len(rc) and (len(rc) == 0 or (np.abs(np.sort(ours.conf) - np.sort(rc)).max() < 0.02)):
            # boxes matched by best IoU
            ok = True
            for b, k in zip(ours.xyxy, ours.cls):
                ious = [_iou(b, x) for x, kk in zip(rb, rk) if int(kk) == int(k)]
                ok &= bool(ious) and max(ious) > 0.95
            agree += ok
    assert total > 5 and agree / total >= 0.9, f"only {agree}/{total} frames agree with the reference"


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def test_cuda_graph_equals_eager(cuda):
    from inference import GPUInference
    base = dataclasses.replace(C.Config(), warmup_iterations=3)
    g = GPUInference(dataclasses.replace(base, cuda_graph=True))
    g.warmup((720, 1280))
    e = GPUInference(dataclasses.replace(base, cuda_graph=False))
    e.warmup((720, 1280))
    assert g.using_graph and not e.using_graph
    for i in range(0, 20, 4):
        fr = _frame(i)
        a, _ = g.infer(fr)
        b, _ = e.infer(fr)
        assert len(a) == len(b)
        if len(a):
            assert np.allclose(np.sort(a.conf), np.sort(b.conf), atol=2e-3)
    g.close(); e.close()


def test_no_memory_growth_and_timing_fields(engine):
    import torch
    fr = _frame(1)
    for _ in range(10):
        engine.infer(fr)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(200):
        _, tm = engine.infer(fr)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - before < 1_000_000
    assert tm.gpu_infer_ms > 0 and tm.total_ms >= tm.sync_ms and tm.preprocess_ms >= 0


def test_other_frame_sizes_and_bad_input(engine):
    from inference import InferenceError
    import cv2
    fr = _frame(2)
    small = cv2.resize(fr, (640, 480))
    d, _ = engine.infer(small)
    assert (d.xyxy[:, [0, 2]] <= 640 + 1e-3).all() and (d.xyxy[:, [1, 3]] <= 480 + 1e-3).all()   # coordinates in THAT frame
    d2, _ = engine.infer(fr)
    assert (d2.xyxy[:, [0, 2]] <= 1280 + 1e-3).all()
    with pytest.raises(InferenceError):
        engine.infer(np.zeros((10, 10), np.uint8))
    with pytest.raises(InferenceError):
        engine.infer(np.zeros((720, 1280, 3), np.float32))


def test_cpu_is_refused_by_default(cuda):
    from inference import GPUInference, CudaUnavailableError
    cfg = dataclasses.replace(C.Config(), device="cpu", allow_cpu=True)
    object.__setattr__(cfg, "allow_cpu", False)
    with pytest.raises(CudaUnavailableError):
        GPUInference(cfg)
