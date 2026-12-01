"""Two-model system: standard detection format, ENTER hot-key handling, the thread-safe model switch (fake detectors, no GPU), Model A integrity,
and - when CUDA is usable - both real models loaded together on the GPU."""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import os
import threading
import time

import numpy as np
import pytest

import config as C
import detectors as D
import hotkeys as HK
from detections import Detections
from inference import InferenceTiming, probe_cuda

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = sorted(glob.glob(os.path.join(os.path.dirname(ROOT), "Model", "Yolo", "Imag", "*.jp*g")))


# ------------------------------------------------------------------ fakes
class FakeEngine:
    def __init__(self, names, log):
        self.names = names
        self.log = log
        self.resets = 0
        self.in_infer = False

    def reset_state(self):
        assert not self.in_infer                          # a switch must never happen while this engine is inferring
        self.resets += 1

    def infer(self, frame):
        self.in_infer = True
        try:
            self.log.append(("infer", id(self)))
            tm = InferenceTiming(total_ms=1.0)
            return Detections(np.array([[10, 20, 50, 100]], np.float32), np.array([0.9], np.float32), np.array([0], np.int32)), tm
        finally:
            self.in_infer = False


def make_pair(log=None):
    log = [] if log is None else log
    a = D.Detector("A", "RAVAN CUSTOM", "custom", "a.pt", engine=FakeEngine({0: "Foe", 1: "Friendly"}, log), ravan_compatible=True)
    b = D.Detector("B", "FAST GENERIC DETECTOR", "fast", "b.pt", engine=FakeEngine({0: "person"}, log))
    return a, b, log


# ------------------------------------------------------------------ one format for both models
def test_standard_detection_record_and_frame_result():
    a, b, _ = make_pair()
    ra, rb = a.detect(np.zeros((8, 8, 3), np.uint8), 7), b.detect(np.zeros((8, 8, 3), np.uint8), 8)
    for r, (cid, cname) in ((ra, (0, "Foe")), (rb, (0, "person"))):
        d = r.detections[0]
        assert (d.class_id, d.class_name) == (cid, cname)
        assert d.confidence == pytest.approx(0.9)
        assert (d.x1, d.y1, d.x2, d.y2) == (10, 20, 50, 100)
        assert (d.center_x, d.center_y) == (30.0, 60.0)
    assert [f.name for f in dataclasses.fields(D.Detection)] == ["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "center_x", "center_y"]
    assert ra.model_key == "A" and rb.model_label == "FAST GENERIC DETECTOR" and ra.seq == 7 and ra.latency_ms == 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        ra.detections[0].x1 = 0                           # records are immutable: a tracker cannot corrupt what the detector said


# ------------------------------------------------------------------ keys
def test_hotkey_mapping_and_debounce():
    assert HK.from_cv_key(13) == "switch" and HK.from_cv_key(10) == "switch"
    assert HK.from_cv_key(ord("q")) == "quit" and HK.from_cv_key(27) == "quit" and HK.from_cv_key(ord("x")) is None
    assert HK.from_cv_key(-1) is None                                   # waitKey -> -1 when no key: must not look like ENTER
    hk = HK.HotKeys(debounce_s=0.25, use_console=False)
    assert hk.poll(13, now=10.0) == ["switch"]
    assert hk.poll(13, now=10.1) == []                                  # key auto-repeat inside the debounce window counts once
    assert hk.poll(13, now=10.4) == ["switch"]
    assert hk.poll(ord("q"), now=10.5) == ["quit"]
    assert hk.poll(-1, now=11.0) == []


def test_console_polling_never_blocks():
    hk = HK.HotKeys(use_console=True)
    t0 = time.perf_counter()
    for _ in range(200):
        hk.poll(-1)
    assert time.perf_counter() - t0 < 0.5                               # 200 polls with no key pressed: returns immediately


# ------------------------------------------------------------------ the switch
def test_switch_happens_only_at_the_boundary_and_resets_state_without_loading():
    a, b, log = make_pair()
    m = D.ModelManager([a, b])
    heard = []
    m.add_listener(lambda old, new: heard.append((old.key, new.key)))
    assert m.active is a
    m.request_switch()
    assert m.active is a                                                # requesting changes nothing by itself
    ev = m.apply_pending()
    assert ev and ev.switched and ev.message == "Switched to FAST GENERIC DETECTOR" and m.active is b
    assert b.engine.resets == 1 and a.engine.resets == 0               # model-specific state of the NEW model was reset
    assert heard == [("A", "B")]                                        # tracker/Kalman hook point
    assert ev.apply_us < 5000                                           # an index flip + reset, microseconds, not a model load
    m.request_switch()
    ev = m.apply_pending()
    assert ev and ev.message == "Switched to RAVAN CUSTOM" and m.active is a and m.switch_count == 2
    assert m.apply_pending() is None                                    # nothing pending: no-op


def test_presses_are_counted_not_lost():
    a, b, _ = make_pair()
    m = D.ModelManager([a, b])
    m.request_switch()
    m.request_switch()
    assert m.apply_pending() is None and m.active is a                  # two presses before the next boundary cancel out
    for _ in range(3):
        m.request_switch()
    assert m.apply_pending().switched and m.active is b                 # three presses = one net switch


def test_switch_refused_when_model_b_is_missing():
    a = D.Detector("A", "RAVAN CUSTOM", "custom", "a.pt", engine=FakeEngine({0: "Foe"}, []), ravan_compatible=True)
    b = D.Detector("B", "FAST DETECTOR", "fast", "b.pt", unavailable_reason="file not found: b.pt")
    m = D.ModelManager([a, b])
    m.request_switch()
    ev = m.apply_pending()
    assert ev and not ev.switched and "unavailable" in ev.message and "file not found" in ev.message and m.active is a
    solo = D.ModelManager([a])
    solo.request_switch()
    assert "Only one model" in solo.apply_pending().message


def test_deferred_model_loads_in_background_never_inside_the_switch():
    log = []
    a = D.Detector("A", "RAVAN CUSTOM", "custom", "a.pt", engine=FakeEngine({0: "Foe"}, log), ravan_compatible=True)
    release = threading.Event()
    where = []

    def slow_loader():
        where.append(threading.current_thread().name)
        release.wait(5)
        return FakeEngine({0: "person"}, log)

    b = D.Detector("B", "FAST GENERIC DETECTOR", "fast", "b.pt", loader=slow_loader)
    m = D.ModelManager([a, b])
    m.request_switch()
    t0 = time.perf_counter()
    ev = m.apply_pending()
    assert time.perf_counter() - t0 < 0.5                               # the loop is not held up by the load
    assert not ev.switched and "loading in the background" in ev.message and m.active is a
    m.request_switch()
    ev = m.apply_pending()
    assert not ev.switched and "still loading" in ev.message
    release.set()
    b._load_thread.join(5)
    assert where == ["load-B"]                                          # loaded off the inference thread
    m.request_switch()
    assert m.apply_pending().switched and m.active is b


def test_requests_from_other_threads_never_overlap_an_inference():
    """Hammer request_switch() from several threads while the loop runs: the active model is always one of the two, resets never happen
    during an inference (FakeEngine asserts that), and the final state equals the parity of the number of requests."""
    a, b, log = make_pair()
    m = D.ModelManager([a, b])
    total = [0]
    lock = threading.Lock()
    stop = threading.Event()

    def presser():
        for _ in range(250):
            m.request_switch()
            with lock:
                total[0] += 1
            time.sleep(0.0002)

    threads = [threading.Thread(target=presser) for _ in range(4)]
    for t in threads:
        t.start()
    frame = np.zeros((4, 4, 3), np.uint8)
    while any(t.is_alive() for t in threads) or not stop.is_set():
        m.apply_pending()
        r = m.active.detect(frame)
        assert r.model_key in ("A", "B")
        if not any(t.is_alive() for t in threads):
            stop.set()
    m.apply_pending()
    assert total[0] == 1000
    assert m.active is (a, b)[total[0] % 2]


# ------------------------------------------------------------------ Model A is untouched, Model B cannot be Model A
def test_model_a_file_is_the_recorded_original():
    path = os.path.join(ROOT, "models", "ravan_custom", "ravan_model.pt")
    prov = json.load(open(os.path.join(ROOT, "models", "ravan_custom", "ravan_model.provenance.json"), encoding="utf-8-sig"))
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == prov["sha256"]
    orig = os.path.join(os.path.dirname(ROOT), "yolo", "my_model4.pt")
    if os.path.exists(orig):
        assert hashlib.sha256(open(orig, "rb").read()).hexdigest() == prov["sha256"]      # the original source file is unchanged too


def test_model_b_must_live_outside_model_a_folder():
    a_dir = os.path.join(ROOT, "models", "ravan_custom")
    assert D._inside(os.path.join(a_dir, "x.pt"), a_dir)
    assert not D._inside(os.path.join(ROOT, "models", "fast_detector", "x.pt"), a_dir)
    cfg = C.Config()
    assert os.path.dirname(cfg.resolved_fast_model_path()) != os.path.dirname(cfg.resolved_model_path())


def test_class_compatibility_labelling():
    cfg = C.Config()
    assert D.is_ravan_compatible({0: "Foe", 1: "Friendly"}, cfg)
    assert D.is_ravan_compatible({0: "Foe", 1: "Friend"}, cfg)
    assert not D.is_ravan_compatible({i: n for i, n in enumerate(["person", "bicycle", "car"])}, cfg)
    assert not D.is_ravan_compatible({0: "Foe"}, cfg)                   # a Foe-only model is not a drop-in for Foe + Friendly


# ------------------------------------------------------------------ real models on the GPU
@pytest.fixture(scope="module")
def both():
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable here: " + rep.error)
    cfg = dataclasses.replace(C.Config(), warmup_iterations=5)
    if not os.path.isfile(cfg.resolved_fast_model_path()):
        pytest.skip("no Model B weights present")
    mgr, lrep = D.load_models(cfg, (720, 1280), iterations=5, say=lambda s: None)
    yield mgr, lrep, cfg
    for d in mgr.detectors:
        if d.engine is not None:
            d.engine.close()


def _frame():
    import cv2
    from camera import letterbox_to
    if not IMAGES:
        pytest.skip("workspace images not present")
    return letterbox_to(cv2.imread(IMAGES[0]), 1280, 720)


def test_both_models_resident_on_cuda_fp16_and_switch_instantly(both):
    mgr, lrep, cfg = both
    a, b = mgr.by_key("A"), mgr.by_key("B")
    for d in (a, b):
        assert d.state == D.DetectorState.READY
        info = d.engine.info()
        assert info["model_device"].startswith("cuda") and info["model_dtype"] == "float16"
    assert a.names == {0: "Foe", 1: "Friendly"} and a.label == "RAVAN CUSTOM"
    assert not b.ravan_compatible and b.label == "FAST GENERIC DETECTOR" and b.engine.foe_id == -1 and len(b.names) >= 1
    assert a.engine.info()["network_input"] == b.engine.info()["network_input"]            # same input resolution for a fair comparison
    ids = (id(a.engine), id(b.engine))
    f = _frame()
    ra = mgr.active.detect(f)
    mgr.request_switch()
    ev = mgr.apply_pending()
    assert ev.switched and mgr.active is b and ev.apply_us < 5000
    rb = mgr.active.detect(f)
    assert ra.model_key == "A" and rb.model_key == "B"
    assert all(d.class_name in b.names.values() for d in rb.detections)                    # B speaks its own vocabulary, never RAVAN's
    assert (id(a.engine), id(b.engine)) == ids                                             # nothing was reloaded
    mgr.request_switch()
    mgr.apply_pending()
    assert mgr.active is a


def test_model_a_engine_is_still_strict_about_foe(both):
    from inference import GPUInference
    assert GPUInference.REQUIRE_TARGET is True
    mgr, _, _ = both
    assert mgr.by_key("A").engine.foe_id == 0 and mgr.by_key("A").engine.friendly_ids == [1]


def test_vram_is_reported_and_small(both):
    _, lrep, _ = both
    snaps = list(lrep.vram.values())
    assert len(snaps) == 2 and snaps[1]["device_used_mb"] >= snaps[0]["device_used_mb"] - 50
    assert snaps[1]["torch_reserved_mb"] < 4096                         # two nano models fit easily next to each other


# ------------------------------------------------------------------ NMS-free (end-to-end) head, real model (needs the approved yolo26n.pt download)
YOLO26 = os.path.join(ROOT, "models", "fast_detector", "yolo26n.pt")


def test_nms_free_head_decodes_like_the_classic_head():
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable here: " + rep.error)
    if not os.path.isfile(YOLO26) or not IMAGES:
        pytest.skip("yolo26n.pt or the project images are not present")
    from fast_detector import FastDetectorInference
    cfg = dataclasses.replace(C.Config(), warmup_iterations=5)
    classic, e2e = FastDetectorInference(cfg, YOLO26), FastDetectorInference(cfg, YOLO26, end2end=True)
    try:
        for e in (classic, e2e):
            e.warmup((720, 1280), iterations=5)
        assert classic.layout == "yolo" and e2e.layout == "e2e" and e2e.e2e_enabled and not classic.e2e_enabled
        hi = matched = 0
        import cv2
        from camera import letterbox_to
        for i in range(min(len(IMAGES), 90)):
            fr = letterbox_to(cv2.imread(IMAGES[i]), 1280, 720)
            a, _ = classic.infer(fr)
            b, _ = e2e.infer(fr)
            for bb, bc, bk in zip(b.xyxy, b.conf, b.cls):
                if bc < 0.5:
                    continue
                hi += 1
                matched += max([_iou(bb, ab) for ab, ak in zip(a.xyxy, a.cls) if ak == bk] or [0.0]) > 0.8
        assert hi >= 5 and matched / hi >= 0.9, f"NMS-free boxes agree with the classic head for only {matched}/{hi} confident detections"
    finally:
        classic.close()
        e2e.close()


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def test_e2e_flag_is_rejected_for_a_model_without_that_head():
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable here: " + rep.error)
    path = os.path.join(ROOT, "models", "fast_detector", "yolov8n_coco.pt")
    if not os.path.isfile(path):
        pytest.skip("no yolov8n_coco.pt")
    from fast_detector import FastDetectorInference
    from inference import InferenceError
    with pytest.raises(InferenceError, match="no end-to-end"):
        FastDetectorInference(dataclasses.replace(C.Config(), warmup_iterations=2), path, end2end=True)


# ------------------------------------------------------------------ on-screen label override for Model B
def _load_with_b(path, label):
    rep = probe_cuda()
    if not rep.ok(True):
        pytest.skip("CUDA not usable here: " + rep.error)
    cfg = dataclasses.replace(C.Config(), warmup_iterations=3, fast_model_path=path)
    mgr, _ = D.load_models(cfg, (720, 1280), iterations=3, say=lambda s: None, b_label=label)
    try:
        b = mgr.by_key("B")
        return b.label, b.ravan_compatible
    finally:
        for d in mgr.detectors:
            if d.engine is not None:
                d.engine.close()


def test_model_b_label_override_applies_to_a_ravan_model_only():
    alt = os.path.join(os.path.dirname(ROOT), "yolo", "my_model2.pt")          # RAVAN-trained YOLO11n, a different training run than Model A
    generic = os.path.join(ROOT, "models", "fast_detector", "yolo11n_coco.pt")
    if not (os.path.isfile(alt) and os.path.isfile(generic)):
        pytest.skip("workspace checkpoints not present")
    assert _load_with_b(alt, "RAVAN ALT (my_model2)") == ("RAVAN ALT (my_model2)", True)
    assert _load_with_b(alt, None) == ("FAST DETECTOR", True)                    # default behaviour unchanged
    assert _load_with_b(generic, "RAVAN ALT (my_model2)") == ("FAST GENERIC DETECTOR", False)   # a generic model can never be renamed into a RAVAN one


# ------------------------------------------------------------------ Model B = a fine-tuned RF-DETR checkpoint (needs `rfdetr`, i.e. .venv_train, and a checkpoint)
def _detr_checkpoint():
    cands = [os.environ.get("RAVAN_MODEL_B_TEST_CKPT", ""), os.path.join(ROOT, "models", "model_b", "ravan_model_b.pth")] + \
        sorted(glob.glob(os.path.join(ROOT, "models", "ravan_custom", "model_b", "training", "rfdetr_s_*", "checkpoint_best_total.pth")))
    return next((c for c in cands if c and os.path.isfile(c)), "")


def test_detr_model_b_has_the_same_standard_output_and_switches_instantly():
    pytest.importorskip("rfdetr")
    ckpt = _detr_checkpoint()
    rep = probe_cuda()
    if not ckpt or not rep.ok(True) or not IMAGES:
        pytest.skip("no RF-DETR checkpoint / CUDA / images here")
    cfg = dataclasses.replace(C.Config(), warmup_iterations=3, fast_model_path=ckpt)
    mgr, lrep = D.load_models(cfg, (720, 1280), iterations=3, say=lambda s: None, b_label="RAVAN DETECTOR (test)")
    try:
        a, b = mgr.by_key("A"), mgr.by_key("B")
        assert a.engine is not None and b.engine is not None, "both detectors must be resident (no reload on switch)"
        assert b.ravan_compatible and b.label == "RAVAN DETECTOR (test)"
        assert b.engine.names == {0: "Foe", 1: "Friendly"}                             # the SAME class ids/names as Model A
        frame = _frame()
        ra, rb = a.detect(frame), b.detect(frame)
        for res in (ra, rb):
            for det in res.detections:
                assert isinstance(det, D.Detection) and det.class_name in ("Foe", "Friendly")
                assert det.center_x == pytest.approx((det.x1 + det.x2) / 2) and 0 <= det.confidence <= 1
        ids = (id(a.engine), id(b.engine))
        for _ in range(6):                                                                # ENTER pressed repeatedly, frames in between
            mgr.request_switch()
            ev = mgr.apply_pending()
            assert ev is not None and ev.switched and ev.apply_us < 5000                  # an index flip, never a reload
            mgr.active.detect(frame)
        assert (id(a.engine), id(b.engine)) == ids                                        # same objects: nothing was reloaded
    finally:
        for d in mgr.detectors:
            if d.engine is not None:
                d.engine.close()
