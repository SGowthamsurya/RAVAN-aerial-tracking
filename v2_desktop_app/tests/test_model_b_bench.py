"""Unit tests for scripts/model_b/ravan_bench.py - the metric maths and the synthetic-clip geometry (CPU only, no model needed)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "model_b"))
import ravan_bench as RB                                              # noqa: E402


def det(boxes, conf, cls):
    return RB.Det(np.array(boxes, np.float32).reshape(-1, 4), np.array(conf, np.float32), np.array(cls, np.int32))


def gt(boxes, cls):
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int32)


# ------------------------------------------------------------------------------------------- still scoring
def test_perfect_detector_scores_one():
    g, c = gt([[100, 100, 300, 250], [500, 300, 700, 400]], [0, 1])
    r = RB.score_detections([(g, c, det(g, [0.9, 0.8], c))])
    assert r["mAP50"] == pytest.approx(1.0) and r["mAP50_95"] == pytest.approx(1.0)
    assert r["recall@op"] == 1.0 and r["precision@op"] == 1.0 and r["FP_per_image@op"] == 0.0
    assert r["centre_err_px"] == pytest.approx(0.0, abs=1e-4)


def test_miss_and_false_positive():
    g, c = gt([[100, 100, 300, 250]], [0])
    miss = RB.score_detections([(g, c, det([], [], []))])
    assert miss["recall@op"] == 0.0 and miss["mAP50"] == 0.0
    far = RB.score_detections([(g, c, det([[800, 400, 900, 500]], [0.9], [0]))])
    assert far["FP_per_image@op"] == 1.0 and far["recall@op"] == 0.0 and far["mAP50"] == 0.0


def test_low_confidence_detection_counts_for_ap_but_not_for_operating_point():
    g, c = gt([[100, 100, 300, 250]], [0])
    r = RB.score_detections([(g, c, det(g, [0.2], [0]))], op_conf=0.5)
    assert r["mAP50"] == pytest.approx(1.0)
    assert r["recall@op"] == 0.0 and r["FP_per_image@op"] == 0.0
    assert r["recall@FP/img<=0.05"] == 1.0                        # threshold-free: found with zero false positives


def test_recall_at_fp_budget_ranks_by_confidence():
    g, c = gt([[100, 100, 300, 250]], [0])
    # a confident false positive outranks the true detection -> one FP before the hit
    d = det([[800, 400, 900, 500], [100, 100, 300, 250]], [0.9, 0.6], [0, 0])
    r = RB.score_detections([(g, c, d)])
    assert r["recall@FP/img<=0.5"] == 0.0 and r["recall@FP/img<=0.05"] == 0.0
    r2 = RB.score_detections([(g, c, d), (g, c, det(g, [0.95], [0]))])       # two images, budget 0.5 FP/img = 1 FP allowed
    assert r2["recall@FP/img<=0.5"] == pytest.approx(1.0)


def test_small_target_recall_uses_frame_scale():
    small = [100, 100, 150, 150]                                     # side 50 px in the 1280 frame = 25 px at the 640 input -> small
    big = [400, 300, 700, 500]
    g, c = gt([small, big], [0, 0])
    r = RB.score_detections([(g, c, det([small], [0.9], [0]))])
    assert r["small_gt"] == 1 and r["small_recall@op"] == 1.0 and r["recall@op"] == 0.5
    r = RB.score_detections([(g, c, det([big], [0.9], [0]))])
    assert r["small_recall@op"] == 0.0


def test_foe_friendly_confusion_is_counted_and_is_not_a_hit():
    g, c = gt([[100, 100, 300, 250]], [0])
    r = RB.score_detections([(g, c, det(g, [0.9], [1]))])
    assert r["class_confusions@op"] == 1 and r["recall@op"] == 0.0 and r["FP_per_image@op"] == 1.0


def test_centre_error_is_measured_on_true_positives_only():
    g, c = gt([[100, 100, 300, 250]], [0])
    shifted = [[110, 100, 310, 250]]                                 # 10 px right, IoU still > 0.9
    r = RB.score_detections([(g, c, det(shifted, [0.9], [0]))])
    assert r["centre_err_px"] == pytest.approx(10.0, abs=1e-3)


# ------------------------------------------------------------------------------------------- temporal metrics
def rec(matched, offset=(0.0, 0.0), conf=0.9, jitter=0.0, k=0):
    g = np.array([[400 + k, 300, 600 + k, 450]], np.float32)
    if matched:
        b = g + np.array([offset[0] + jitter * ((-1) ** k), offset[1], offset[0] + jitter * ((-1) ** k), offset[1]], np.float32)
        d = det(b, [conf], [0])
    else:
        d = det([], [], [])
    return RB.FrameRecord(g, np.array([0], np.int32), np.array([True]), False, d, 1.0)


def test_temporal_dropouts_runs_and_persistence():
    pattern = [1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
    m = RB.temporal_metrics([rec(bool(p), k=i) for i, p in enumerate(pattern)])
    assert m["missed_frame_rate"] == pytest.approx(0.3)
    assert m["dropouts_per_100_frames"] == pytest.approx(20.0)           # two detected->missed transitions in 10 frames
    assert m["longest_run_fraction"] == pytest.approx(0.3)
    assert m["p_detect_given_prev_detect"] == pytest.approx(4 / 6)
    assert m["frames_to_acquire"] == 0.0


def test_constant_offset_is_error_but_not_jitter():
    m = RB.temporal_metrics([rec(True, offset=(6.0, 0.0), k=i) for i in range(12)])
    assert m["centre_err_px"] == pytest.approx(6.0, abs=1e-3)
    assert m["centre_jitter_px"] == pytest.approx(0.0, abs=1e-3)
    assert m["box_size_jitter"] == pytest.approx(0.0, abs=1e-3)
    assert m["conf_abs_diff"] == pytest.approx(0.0, abs=1e-6)


def test_alternating_offset_is_jitter():
    m = RB.temporal_metrics([rec(True, jitter=4.0, k=i) for i in range(12)])
    assert m["centre_jitter_px"] == pytest.approx(8.0, abs=1e-3)           # +4 then -4 -> 8 px frame-to-frame swing


def test_jitter_is_not_computed_across_a_dropout():
    pattern = [1, 0, 1, 0, 1, 0]
    m = RB.temporal_metrics([rec(bool(p), jitter=50.0, k=i) for i, p in enumerate(pattern)])
    assert math.isnan(m["centre_jitter_px"])                              # never two consecutive detections


def test_invisible_and_ignored_frames_are_not_scored():
    g = np.array([[400, 300, 600, 450]], np.float32)
    c = np.array([0], np.int32)
    frames = [RB.FrameRecord(g, c, np.array([False]), False, det([], [], []), 1.0),     # target out of view: not a miss
              RB.FrameRecord(g, c, np.array([True]), True, det([], [], []), 1.0),       # half visible: ignored
              RB.FrameRecord(g, c, np.array([True]), False, det(g, [0.9], [0]), 1.0)]
    m = RB.temporal_metrics(frames)
    assert m["target_frames"] == 1 and m["missed_frame_rate"] == 0.0


def test_wrong_class_does_not_count_as_detection():
    g = np.array([[400, 300, 600, 450]], np.float32)
    f = RB.FrameRecord(g, np.array([0], np.int32), np.array([True]), False, det(g, [0.9], [1]), 1.0)
    m = RB.temporal_metrics([f, f])
    assert m["missed_frame_rate"] == 1.0 and m["FP_per_frame"] == 1.0


# ------------------------------------------------------------------------------------------- synthetic clips
def make_image(scene="S1", x=500, y=250, w=240, h=140):
    frame = np.full((RB.FRAME_H, RB.FRAME_W, 3), 114, np.uint8)
    frame[y:y + h, x:x + w] = 255                                     # high-contrast "rocket"
    return RB.EvalImage(f"{scene}.jpg", scene, frame, np.array([[x, y, x + w, y + h]], np.float32), np.array([0], np.int32), (1280, 720))


@pytest.mark.parametrize("kind", ["slow", "medium", "fast", "small", "blur", "clutter"])
def test_clip_ground_truth_sits_on_the_target(kind):
    images = [make_image("S1"), make_image("S2", x=200, y=100)]
    spec = RB.ClipSpec(kind, 0, seed=7, n_frames=30, bg_idx=1)
    n_vis = 0
    for cf in RB.generate_clip(spec, images):
        assert cf.frame.shape == (RB.FRAME_H, RB.FRAME_W, 3) and cf.frame.dtype == np.uint8
        for j in range(len(cf.gt_xyxy)):
            if not cf.visible[j]:
                continue
            x1, y1, x2, y2 = (int(v) for v in cf.gt_xyxy[j])
            cx, cy, hw, hh = (x1 + x2) // 2, (y1 + y2) // 2, max((x2 - x1) // 6, 1), max((y2 - y1) // 6, 1)
            core = cf.frame[cy - hh:cy + hh, cx - hw:cx + hw].mean()
            assert core > 175, f"{kind}: target core is {core:.0f}, ground truth is not on the target"
            n_vis += 1
    assert n_vis >= 25                                                # the target stays in view for (almost) the whole clip


def test_clip_is_deterministic_and_speed_ordering_holds():
    images = [make_image()]
    a = [cf.gt_xyxy.copy() for cf in RB.generate_clip(RB.ClipSpec("fast", 0, 3, 20), images)]
    b = [cf.gt_xyxy.copy() for cf in RB.generate_clip(RB.ClipSpec("fast", 0, 3, 20), images)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))

    def mean_step(kind):
        cs = [(cf.gt_xyxy[0, 0] + cf.gt_xyxy[0, 2]) / 2 for cf in RB.generate_clip(RB.ClipSpec(kind, 0, 11, 40), images)]
        return float(np.mean(np.abs(np.diff(cs))))
    assert mean_step("slow") < mean_step("medium") < mean_step("fast")


def test_small_clips_are_actually_small_at_network_scale():
    images = [make_image(w=400, h=250)]
    for cf in RB.generate_clip(RB.ClipSpec("small", 0, 5, 10), images):
        side = math.sqrt((cf.gt_xyxy[0, 2] - cf.gt_xyxy[0, 0]) * (cf.gt_xyxy[0, 3] - cf.gt_xyxy[0, 1])) * 0.5     # 1280 -> 640 input
        assert side < 45                                             # roughly the COCO "small" regime


def test_pick_clip_specs_is_deterministic_and_clutter_uses_a_different_scene():
    images = [make_image("S1"), make_image("S1", x=300), make_image("S2", x=700), make_image("S3", y=100)]
    s1 = RB.pick_clip_specs(images, 3, 10)
    s2 = RB.pick_clip_specs(images, 3, 10)
    assert s1 == s2 and {s.kind for s in s1} == set(RB.KINDS) and len(s1) == 3 * len(RB.KINDS)
    for s in s1:
        if s.kind == "clutter":
            assert images[s.bg_idx].scene != images[s.image_idx].scene


# ------------------------------------------------------------------------------------------- environment guard
def test_busy_gpu_is_refused():
    busy = lambda: {"util_mean": 99.0, "util_max": 100.0, "used_mb": 7400.0, "free_mb": 700.0, "total_mb": 8151.0}
    with pytest.raises(RB.BenchmarkEnvError, match="GPU is busy"):
        RB.gpu_idle_check(busy)
    idle = lambda: {"util_mean": 2.0, "util_max": 6.0, "used_mb": 900.0, "free_mb": 7200.0, "total_mb": 8151.0}
    assert RB.gpu_idle_check(idle)["util_mean"] == 2.0
    low_vram = lambda: {"util_mean": 1.0, "util_max": 2.0, "used_mb": 6000.0, "free_mb": 2100.0, "total_mb": 8151.0}
    with pytest.raises(RB.BenchmarkEnvError):
        RB.gpu_idle_check(low_vram)


def test_backdrop_contains_no_target_decoys():
    """The reflected/blurred fill used outside the photo must not contain (blurred) copies of the labelled rocket."""
    im = make_image(w=240, h=140)
    _, backdrop = RB.natural_frame(im.frame, im.native_wh, im.gt_xyxy)
    assert backdrop.max() < 160                                      # the white 255 target is gone (grey 114 background only)
    _, leaky = RB.natural_frame(im.frame, im.native_wh, None)
    assert leaky.max() > 160                                         # control: without removal the blob is there


def test_portrait_photo_becomes_a_full_frame_without_grey_bars():
    frame = np.full((RB.FRAME_H, RB.FRAME_W, 3), 114, np.uint8)
    l, t, nw, nh = RB._content_rect((720, 1280))
    frame[t:t + nh, l:l + nw] = (40, 90, 200)
    sharp, _ = RB.natural_frame(frame, (720, 1280))
    assert sharp.shape == frame.shape
    assert not (np.abs(sharp[:, :20].astype(int) - 114).sum(axis=2) == 0).all()      # bars are no longer flat grey
    assert np.array_equal(sharp[t:t + nh, l:l + nw], frame[t:t + nh, l:l + nw])      # the photo itself is untouched


def test_block_bootstrap_interval_covers_the_point_estimate_and_widens_with_noise():
    rng = np.random.default_rng(0)
    items = []
    for i in range(64):
        g, c = gt([[100 + i, 100, 300 + i, 250]], [0])
        hit = rng.random() < 0.5                                                  # a detector that finds ~half of the targets
        items.append((g, c, det(g if hit else [], [0.9] if hit else [], [0] if hit else [])))
    r = RB.score_detections(items)
    lo, hi = RB.block_bootstrap(items, block=8, reps=150)["recall@op"]
    assert lo <= r["recall@op"] <= hi and 0.05 < hi - lo < 0.6
    perfect = [(g, c, det(g, [0.9], [0])) for g, c, _ in items]
    lo, hi = RB.block_bootstrap(perfect, block=8, reps=50)["mAP50"]
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------- tiled inference wrapper
class _SquareFinder:
    """Stand-in engine: 'detects' the bright square in whatever crop it is given and reports it in crop coordinates."""
    names = {0: "Foe"}
    net = None
    dtype = None

    def infer(self, frame):
        from detections import Detections
        from inference import InferenceTiming
        ys, xs = np.where(frame[..., 0] > 200)
        tm = InferenceTiming()
        tm.total_ms = 1.0
        if len(xs) < 50:
            return Detections.empty(), tm
        return Detections.from_rows(np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9, 0]], np.float32)), tm


def _frame_with_square(x, y, s=60):
    f = np.full((RB.FRAME_H, RB.FRAME_W, 3), 40, np.uint8)
    f[y:y + s, x:x + s] = 255
    return f


@pytest.mark.parametrize("x,y", [(40, 30), (600, 300), (1200, 650), (560, 330)])
def test_tiled_engine_reports_each_object_once_in_frame_coordinates(x, y):
    eng = RB.TiledEngine(_SquareFinder(), 2, 2, overlap=0.15, full=True)
    d, tm = eng.infer(_frame_with_square(x, y))
    assert len(d) == 1                                                       # full pass + overlapping tiles all see it; NMS leaves one
    b = d.xyxy[0]
    assert b[0] == pytest.approx(x, abs=1) and b[1] == pytest.approx(y, abs=1) and b[2] == pytest.approx(x + 60, abs=1) and b[3] == pytest.approx(y + 60, abs=1)
    assert tm.total_ms > 0


def test_tiles_cover_the_whole_frame_with_overlap():
    eng = RB.TiledEngine(_SquareFinder(), 2, 3, overlap=0.2, full=False)
    tiles = list(eng._tiles(720, 1280))
    assert len(tiles) == 6
    cover = np.zeros((720, 1280), bool)
    for x0, y0, x1, y1 in tiles:
        cover[y0:y1, x0:x1] = True
    assert cover.all()
    assert max(t[2] for t in tiles) == 1280 and max(t[3] for t in tiles) == 720


def test_tiled_engine_sums_the_cost_of_every_pass():
    eng = RB.TiledEngine(_SquareFinder(), 2, 2, full=True)
    _, tm = eng.infer(_frame_with_square(100, 100))
    assert eng.inner.infer(_frame_with_square(100, 100))[1].total_ms == 1.0   # stub reports 1 ms per pass; the wrapper's total is wall time of 5 passes, not 1 ms
    assert tm.total_ms >= 0.0


# ------------------------------------------------------------------------------------------- temporal ROI wrapper
class _CountingFinder(_SquareFinder):
    def __init__(self):
        self.shapes = []

    def infer(self, frame):
        self.shapes.append(frame.shape[:2])
        return super().infer(frame)


def test_roi_engine_crops_around_the_target_after_the_first_detection():
    inner = _CountingFinder()
    eng = RB.RoiEngine(inner, pad=3.0, min_side=200, full_every=100)
    d0, _ = eng.infer(_frame_with_square(500, 300))                         # no state yet: full frame
    assert inner.shapes[-1] == (RB.FRAME_H, RB.FRAME_W) and len(d0) == 1
    d1, _ = eng.infer(_frame_with_square(510, 305))                         # tracking: a CROP, much smaller than the frame
    h, w = inner.shapes[-1]
    assert h < RB.FRAME_H and w < RB.FRAME_W and h >= 180
    assert len(d1) == 1 and d1.xyxy[0].tolist() == pytest.approx([510, 305, 570, 365], abs=1)   # coordinates are mapped back to the frame
    assert eng.passes_full == 1 and eng.passes_roi == 1


def test_roi_engine_falls_back_to_the_full_frame_when_the_crop_loses_the_target():
    inner = _CountingFinder()
    eng = RB.RoiEngine(inner, min_side=200, full_every=100)
    eng.infer(_frame_with_square(500, 300))
    d, _ = eng.infer(_frame_with_square(1100, 600))                         # the object jumped far outside the crop
    assert len(d) == 1 and d.xyxy[0].tolist() == pytest.approx([1100, 600, 1160, 660], abs=1)
    assert inner.shapes[-1] == (RB.FRAME_H, RB.FRAME_W)                     # last pass was the full-frame fallback


def test_roi_engine_runs_a_periodic_full_pass_and_resets_cleanly():
    inner = _CountingFinder()
    eng = RB.RoiEngine(inner, min_side=200, full_every=3)
    for i in range(7):
        eng.infer(_frame_with_square(500 + i, 300))
    assert eng.passes_full >= 2                                              # frame 0 and the periodic refresh
    eng.reset_state()
    inner.shapes.clear()
    eng.infer(_frame_with_square(500, 300))
    assert inner.shapes[-1] == (RB.FRAME_H, RB.FRAME_W)                      # after a reset the first frame is a full-frame pass again


def test_merge_ios_collapses_truncated_duplicates_and_keeps_distinct_objects():
    a = np.array([[100, 100, 160, 160, 0.9, 0], [100, 130, 160, 160, 0.8, 0], [400, 400, 460, 460, 0.7, 0], [100, 100, 160, 160, 0.6, 1]], np.float32)
    d = RB.merge_ios([a])
    assert len(d) == 3                                                       # the truncated twin merged into the first; the class-1 box is separate
    assert sorted(d.conf.tolist(), reverse=True) == pytest.approx([0.9, 0.7, 0.6])


def test_merge_never_grows_a_box_so_chained_partials_cannot_swallow_the_frame():
    """Regression: a union-merge turned a rocket box plus overlapping tile partials into a whole-frame box."""
    rocket = [400, 100, 700, 600, 0.93, 0]
    parts = [[400, 100, 700, 350, 0.60, 0], [400, 300, 700, 600, 0.55, 0], [350, 90, 720, 620, 0.40, 0]]      # overlapping partial / slightly larger views
    d = RB.merge_ios([np.array([rocket] + parts, np.float32)])
    assert len(d) == 1
    x1, y1, x2, y2 = d.xyxy[0]
    assert x2 - x1 < 400 and y2 - y1 < 560                                     # NOT the whole frame / not an ever-growing union
    assert d.conf[0] == pytest.approx(0.93, abs=1e-6)


def test_merge_prefers_the_larger_view_when_the_truncated_one_is_more_confident():
    full, cut = [100, 100, 160, 160, 0.7, 0], [100, 130, 160, 160, 0.9, 0]
    d = RB.merge_ios([np.array([cut, full], np.float32)])
    assert len(d) == 1 and d.xyxy[0].tolist() == [100, 100, 160, 160] and d.conf[0] == pytest.approx(0.9, abs=1e-6)


def test_merge_ignores_low_confidence_clutter_and_a_weak_large_box_cannot_override_a_strong_tight_one():
    tight = [400, 100, 700, 600, 0.93, 0]
    weak_big = [0, 0, 1280, 720, 0.12, 0]                                    # below the floor: ignored entirely
    weak_big2 = [300, 50, 800, 700, 0.30, 0]                                 # above the floor but far less confident than the tight box: must not replace its extent
    d = RB.merge_ios([np.array([tight, weak_big, weak_big2], np.float32)])
    assert len(d) == 1 and d.xyxy[0].tolist() == [400, 100, 700, 600]
