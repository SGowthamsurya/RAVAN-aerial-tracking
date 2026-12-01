"""Application-specific benchmark for RAVAN detectors (Model A, Model B candidates, controls).

One harness scores EVERY detector through the same standardized engine interface used by the app
(`engine.infer(frame_bgr) -> (Detections, timing)`, see detections.py / inference.py), so Model A and any Model B backend
(Ultralytics, ONNX Runtime, TensorRT, a DETR wrapper ...) are measured identically.

What it measures
  STILL IMAGES (held-out scene, letterboxed into the 1280x720 camera frame):
      precision / recall at the operating confidence, AP50, AP50-95 (mAP), recall at fixed false-positive budgets
      (threshold-free, so architectures with different score calibration stay comparable), small-target recall,
      false positives per image, centre-point error, Foe<->Friendly confusions.
  SYNTHETIC VIDEO (known ground truth; the project contains NO video footage, see MODEL_B_REPORT.md section 3):
      six categories - slow / medium / fast / small (distant) / blur / clutter crossing - and per target series:
      missed-frame rate, dropouts per 100 frames, longest consecutive-detection run, P(detected | detected previous frame),
      confidence stability, centre-point jitter, box-size jitter, frames-to-acquire.
  SPEED: pre / infer / post / total latency (mean, p50, p95, p99), FPS, GPU utilisation, VRAM, CPU utilisation.

The synthetic clips model a GIMBAL SLEW (the camera moves, scene and target move together, with directional motion blur
proportional to speed - the situation of the real servo rig) plus one "object crosses a static cluttered background" category.
They are a proxy: confirm the winner on real recorded footage before trusting it.

Safety: speed numbers are meaningless when another program uses the GPU (a running game made YOLO11n 27x slower in the
session that wrote this file), so `gpu_idle_check()` refuses to benchmark a busy GPU unless --allow-busy-gpu is given.

    python scripts/model_b/ravan_bench.py --engine A --protocol holdout_S3 --part test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

DS = os.path.join(ROOT, "datasets", "ravan_model_b")
FRAME_W, FRAME_H = 1280, 720
CLASS_NAMES = {0: "Foe", 1: "Friendly"}
IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
SMALL_SIDE_NET_PX = 32            # "small" = box side < 32 px at the 640-px network input (COCO convention)
KINDS = ("slow", "medium", "fast", "small", "blur", "clutter")


# =============================================================================================== geometry / IoU
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def letterbox(img: np.ndarray, width: int = FRAME_W, height: int = FRAME_H, color: int = 114) -> Tuple[np.ndarray, float, int, int]:
    """Same maths as camera.letterbox_to (kept local so the metrics have no hardware imports). Returns image, scale, left, top."""
    h, w = img.shape[:2]
    r = min(width / w, height / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    out = np.full((height, width, 3), color, dtype=np.uint8)
    top, left = (height - nh) // 2, (width - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


# =============================================================================================== still-image data
@dataclass
class EvalImage:
    name: str
    scene: str
    frame: np.ndarray            # 1280x720 BGR camera frame
    gt_xyxy: np.ndarray          # (n,4) in frame pixels
    gt_cls: np.ndarray           # (n,)
    native_wh: Tuple[int, int]

    @property
    def landscape(self) -> bool:
        return self.native_wh[0] >= self.native_wh[1]


def load_eval_images(protocol: str, part: str, root: str = DS) -> List[EvalImage]:
    meta = json.load(open(os.path.join(root, "meta.json"), encoding="utf-8"))
    out: List[EvalImage] = []
    for line in open(os.path.join(root, "splits", protocol, f"{part}.txt"), encoding="utf-8"):
        path = line.strip()
        if not path:
            continue
        name = os.path.basename(path)
        m = meta[name]
        img = cv2.imread(os.path.join(root, "images", name))
        frame, r, left, top = letterbox(img)
        gt = np.array([[(b["xc"] - b["w"] / 2) * m["w"], (b["yc"] - b["h"] / 2) * m["h"],
                        (b["xc"] + b["w"] / 2) * m["w"], (b["yc"] + b["h"] / 2) * m["h"]] for b in m["boxes"]], np.float32).reshape(-1, 4)
        gt = gt * r + np.array([left, top, left, top], np.float32)
        out.append(EvalImage(name, m["scene"], frame, gt, np.array([b["cls"] for b in m["boxes"]], np.int32), (m["w"], m["h"])))
    return out


# =============================================================================================== still-image metrics
@dataclass
class Det:
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray


def _match_class(gt: np.ndarray, det: np.ndarray, conf: np.ndarray, thr: float) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy match (descending confidence). Returns (tp flag per detection, matched gt index per detection or -1)."""
    order = np.argsort(-conf)
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(det), bool)
    gi = -np.ones(len(det), int)
    ious = iou_matrix(det, gt)
    for i in order:
        best, bj = thr, -1
        for j in range(len(gt)):
            if not used[j] and ious[i, j] >= best:
                best, bj = ious[i, j], j
        if bj >= 0:
            used[bj] = True
            tp[i] = True
            gi[i] = bj
    return tp, gi


def _ap(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    o = np.argsort(-conf)
    tpc = np.cumsum(tp[o]); fpc = np.cumsum(~tp[o])
    rec = tpc / n_gt
    prec = tpc / np.maximum(tpc + fpc, 1)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def score_detections(items: Sequence[Tuple[np.ndarray, np.ndarray, Det]], op_conf: float = 0.5, n_classes: int = 2,
                     small_side_frame_px: float = 2 * SMALL_SIDE_NET_PX, fp_budgets: Sequence[float] = (0.05, 0.1, 0.5)) -> Dict[str, Any]:
    """items: [(gt_xyxy (n,4), gt_cls (n,), Det)] in the same pixel frame. Pure numpy - unit tested."""
    n_img = len(items)
    per_cls = {c: dict(tp=[[] for _ in IOU_THRS], conf=[], n_gt=0) for c in range(n_classes)}
    # --- AP over IoU thresholds, per class
    for gt, gc, d in items:
        for c in range(n_classes):
            g = gt[gc == c]
            m = d.cls == c
            db, dc = d.xyxy[m], d.conf[m]
            per_cls[c]["n_gt"] += len(g)
            per_cls[c]["conf"].append(dc)
            for k, t in enumerate(IOU_THRS):
                tp, _ = _match_class(g, db, dc, float(t))
                per_cls[c]["tp"][k].append(tp)
    aps = {}
    for c, s in per_cls.items():
        conf = np.concatenate(s["conf"]) if s["conf"] else np.zeros(0)
        if s["n_gt"] == 0:
            aps[c] = None
            continue
        per_thr = [_ap(np.concatenate(s["tp"][k]) if s["tp"][k] else np.zeros(0, bool), conf, s["n_gt"]) for k in range(len(IOU_THRS))]
        aps[c] = dict(AP50=per_thr[0], AP50_95=float(np.mean(per_thr)), n_gt=s["n_gt"])
    have = [v for v in aps.values() if v is not None]
    # --- operating point + threshold-free numbers (IoU 0.5, class-aware)
    n_gt = tp_op = fp_op = n_small = small_hit = confusions = 0
    errs: List[float] = []
    pool: List[Tuple[float, bool]] = []
    for gt, gc, d in items:
        n_gt += len(gt)
        side = np.sqrt(np.clip((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]), 0, None)) if len(gt) else np.zeros(0)
        is_small = side < small_side_frame_px
        n_small += int(is_small.sum())
        hit_gt = np.zeros(len(gt), bool)
        for c in range(n_classes):
            gi_c = np.where(gc == c)[0]
            di_c = np.where(d.cls == c)[0]
            tp, gi = _match_class(gt[gi_c], d.xyxy[di_c], d.conf[di_c], 0.5)
            for k, di in enumerate(di_c):
                pool.append((float(d.conf[di]), bool(tp[k])))
                if d.conf[di] >= op_conf:
                    if tp[k]:
                        tp_op += 1
                        gj = gi_c[gi[k]]
                        hit_gt[gj] = True
                        a, b = d.xyxy[di], gt[gj]
                        errs.append(math.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2))
                    else:
                        fp_op += 1
        small_hit += int((hit_gt & is_small).sum())
        # Foe<->Friendly confusion: a localisation hit (IoU>=0.5) by a confident box of the OTHER class
        opd = d.conf >= op_conf
        if len(gt) and opd.any():
            ious = iou_matrix(d.xyxy[opd], gt)
            for ii, di in enumerate(np.where(opd)[0]):
                j = int(np.argmax(ious[ii]))
                if ious[ii, j] >= 0.5 and d.cls[di] != gc[j] and not hit_gt[j]:
                    confusions += 1
    pool.sort(key=lambda r: -r[0])
    tpc = np.cumsum([r[1] for r in pool]) if pool else np.zeros(0)
    fpc = np.cumsum([not r[1] for r in pool]) if pool else np.zeros(0)
    rec_at_fp = {}
    for b in fp_budgets:
        ok = np.where(fpc <= b * max(n_img, 1))[0]
        rec_at_fp[f"recall@FP/img<={b}"] = float(tpc[ok[-1]] / max(n_gt, 1)) if len(ok) else 0.0
    return {
        "images": n_img, "gt_boxes": n_gt,
        "mAP50": float(np.mean([v["AP50"] for v in have])) if have else float("nan"),
        "mAP50_95": float(np.mean([v["AP50_95"] for v in have])) if have else float("nan"),
        "per_class": {CLASS_NAMES.get(c, str(c)): v for c, v in aps.items()},
        "recall@op": tp_op / max(n_gt, 1), "precision@op": tp_op / max(tp_op + fp_op, 1), "op_conf": op_conf,
        "FP_per_image@op": fp_op / max(n_img, 1), "centre_err_px": float(np.mean(errs)) if errs else float("nan"),
        "small_gt": n_small, "small_recall@op": (small_hit / n_small) if n_small else float("nan"),
        "class_confusions@op": confusions, **rec_at_fp,
    }


# =============================================================================================== synthetic video
@dataclass
class ClipSpec:
    kind: str
    image_idx: int
    seed: int
    n_frames: int = 60
    bg_idx: int = -1          # clutter only: image supplying the background (different scene)


@dataclass
class ClipFrame:
    frame: np.ndarray
    gt_xyxy: np.ndarray       # (n,4) clipped to the canvas
    gt_cls: np.ndarray
    visible: np.ndarray       # (n,) bool  - target (>= 60 % inside the canvas) must be detected
    ignore: bool              # partially visible target: neither scored as miss nor as FP


KIND_PARAMS = {              # speed in canvas px/frame at 30 FPS (1280 px wide), exposure = half a frame, target width / canvas width
    "slow":    dict(speed=4.0,  blur=0.5, width=(0.15, 0.30), noise=2.0),
    "medium":  dict(speed=16.0, blur=0.5, width=(0.15, 0.30), noise=2.5),
    "fast":    dict(speed=48.0, blur=0.5, width=(0.15, 0.30), noise=3.0),
    "small":   dict(speed=10.0, blur=0.5, width=(0.035, 0.06), noise=3.0, composite=True),
    "blur":    dict(speed=16.0, blur=1.1, width=(0.15, 0.30), noise=3.5, defocus=2.0),
    "clutter": dict(speed=22.0, blur=0.5, width=(0.12, 0.25), noise=2.5, composite=True),
}
COMPOSITE = tuple(k for k, v in KIND_PARAMS.items() if v.get("composite"))      # target pasted onto a natural background of ANOTHER scene


def _line_kernel(length: float, angle: float) -> Optional[np.ndarray]:
    n = int(round(length))
    if n < 2:
        return None
    n = min(n, 61) | 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = math.cos(angle) * c, math.sin(angle) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    s = k.sum()
    return k / s if s > 0 else None


def _trajectory(rng: np.random.Generator, n: int, speed: float, w_t: float, h_t: float) -> np.ndarray:
    """Target-centre path (n,2) inside the canvas, reflecting at the margins, with a gentle sinusoidal wobble."""
    mx, my = w_t / 2 + 8, h_t / 2 + 8
    lo = np.array([mx, my]); hi = np.array([FRAME_W - mx, FRAME_H - my])
    hi = np.maximum(hi, lo + 1)
    ang = rng.uniform(-0.5, 0.5) + (math.pi if rng.random() < 0.5 else 0.0)
    v = speed * np.array([math.cos(ang), math.sin(ang)])
    p = rng.uniform(lo, hi)
    path = np.zeros((n, 2))
    for t in range(n):
        path[t] = p
        p = p + v
        for ax in (0, 1):
            if p[ax] < lo[ax] or p[ax] > hi[ax]:
                v[ax] = -v[ax]
                p[ax] = float(np.clip(p[ax], lo[ax], hi[ax]))
    wob = 0.015 * FRAME_H * np.sin(np.linspace(0, rng.uniform(2, 5) * math.pi, n) + rng.uniform(0, 6.28))
    path[:, 1] = np.clip(path[:, 1] + wob, lo[1], hi[1])
    return path


def _remove_boxes(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Background with the rockets inpainted away (so a background image does not add unlabeled targets)."""
    small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    mask = np.zeros((360, 640), np.uint8)
    for x1, y1, x2, y2 in boxes / 2.0:
        pw, ph = (x2 - x1) * 0.2, (y2 - y1) * 0.2
        cv2.rectangle(mask, (int(x1 - pw), int(y1 - ph)), (int(x2 + pw), int(y2 + ph)), 255, -1)
    out = cv2.inpaint(small, mask, 5, cv2.INPAINT_TELEA)
    return cv2.resize(out, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)


def _content_rect(native_wh: Tuple[int, int]) -> Tuple[int, int, int, int]:
    w, h = native_wh
    r = min(FRAME_W / w, FRAME_H / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    return (FRAME_W - nw) // 2, (FRAME_H - nh) // 2, nw, nh


def natural_frame(frame: np.ndarray, native_wh: Tuple[int, int], boxes: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(sharp 1280x720 frame, blurred backdrop). A portrait photo letterboxed with grey bars becomes a full frame whose bars are a
    blurred stretch of the photo itself (phone-video style), so synthetic clips do not test 'photo island on flat grey'.
    `boxes`: rockets are inpainted out of the BACKDROP only, otherwise its blurred, mirrored copies would be unlabeled decoys."""
    l, t, nw, nh = _content_rect(native_wh)
    content = frame[t:t + nh, l:l + nw]
    clean = _remove_boxes(frame, boxes)[t:t + nh, l:l + nw] if boxes is not None and len(boxes) else content
    small = cv2.resize(clean, (160, 90), interpolation=cv2.INTER_AREA)
    backdrop = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
    if nw >= FRAME_W - 2 and nh >= FRAME_H - 2:
        return frame, backdrop
    sharp = backdrop.copy()
    sharp[t:t + nh, l:l + nw] = content
    return sharp, backdrop


def generate_clip(spec: ClipSpec, images: Sequence[EvalImage]) -> Iterator[ClipFrame]:
    """Yield frames lazily (a 60-frame 720p clip is 160 MB). Fully deterministic for a given spec.

    slow / medium / fast / blur : camera slew - the (full-frame) photo and every labelled target translate together, with
                                  directional motion blur on the whole frame; borders are filled with a blurred backdrop.
    small / clutter             : the target is cut out of its photo and pasted, blurred along its motion, onto a natural
                                  background of ANOTHER scene (rockets inpainted away), so the background stays sharp."""
    rng = np.random.default_rng(spec.seed)
    P = KIND_PARAMS[spec.kind]
    composite = spec.kind in COMPOSITE
    src = images[spec.image_idx]
    n = spec.n_frames
    boxes = src.gt_xyxy.copy()
    cls = src.gt_cls.copy()
    b0 = boxes[0]                                      # all targets of the image move rigidly; the first box defines size and path
    bw0, bh0 = float(b0[2] - b0[0]), float(b0[3] - b0[1])
    want_w = rng.uniform(*P["width"]) * FRAME_W
    s = float(np.clip(want_w / max(bw0, 1.0), 0.08, 1.8))
    speed = P["speed"] * rng.uniform(0.85, 1.15)
    path = _trajectory(rng, n, speed, bw0 * s, bh0 * s)
    c0 = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2])
    vel = np.vstack([path[1:] - path[:-1], path[-1:] - path[-2:-1]]) if n > 1 else np.zeros((1, 2))
    blur_ang = float(math.atan2(np.mean(vel[:, 1]), np.mean(vel[:, 0]) + 1e-9))
    kern = _line_kernel(P["blur"] * speed, blur_ang)
    noise_pool: List[np.ndarray] = []
    bg = patch = alpha = backdrop = base = None
    off = np.zeros(2)
    if composite:
        bg_img = images[spec.bg_idx]
        bg, _ = natural_frame(_remove_boxes(bg_img.frame, bg_img.gt_xyxy), bg_img.native_wh)
        pad = 0.12
        x1, y1, x2, y2 = (int(max(0, b0[0] - pad * bw0)), int(max(0, b0[1] - pad * bh0)),
                          int(min(FRAME_W, b0[2] + pad * bw0)), int(min(FRAME_H, b0[3] + pad * bh0)))
        patch = src.frame[y1:y2, x1:x2]
        patch = cv2.resize(patch, (max(2, int(patch.shape[1] * s)), max(2, int(patch.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        m = np.zeros(patch.shape[:2], np.float32)
        f = max(1, int(0.06 * min(m.shape)))
        m[f:-f, f:-f] = 1.0 if min(m.shape) > 2 * f else 0.0
        if m.max() == 0:
            m[:] = 1.0
        alpha = cv2.GaussianBlur(m, (0, 0), max(f / 2.0, 0.5))[..., None]
        off = np.array([x1 - b0[0], y1 - b0[1]]) * s            # patch top-left relative to the box top-left (scaled)
    else:
        base, backdrop = natural_frame(src.frame, src.native_wh, boxes)
    for t in range(n):
        st = s * (1.0 + 0.03 * math.sin(2 * math.pi * t / max(n, 2) * 1.5))        # scale breathes by +-3 %
        centre = path[t]
        if composite:
            canvas = bg.copy()
            ph, pw = patch.shape[:2]
            tlx = int(round(centre[0] - (bw0 * s) / 2 + off[0])); tly = int(round(centre[1] - (bh0 * s) / 2 + off[1]))
            x0, y0, x1c, y1c = max(0, tlx), max(0, tly), min(FRAME_W, tlx + pw), min(FRAME_H, tly + ph)
            if x1c > x0 and y1c > y0:
                sub_p = patch[y0 - tly:y1c - tly, x0 - tlx:x1c - tlx].astype(np.float32)
                sub_a = alpha[y0 - tly:y1c - tly, x0 - tlx:x1c - tlx]
                if kern is not None:                                 # only the moving object is smeared; the background is sharp
                    sub_p = cv2.filter2D(sub_p, -1, kern, borderType=cv2.BORDER_REPLICATE)
                canvas[y0:y1c, x0:x1c] = (sub_a * sub_p + (1 - sub_a) * canvas[y0:y1c, x0:x1c].astype(np.float32)).astype(np.uint8)
            gt = np.array([[centre[0] - bw0 * s / 2, centre[1] - bh0 * s / 2, centre[0] + bw0 * s / 2, centre[1] + bh0 * s / 2]], np.float32)
            gcls = cls[:1]
        else:
            tx, ty = centre[0] - st * c0[0], centre[1] - st * c0[1]
            M = np.array([[st, 0, tx], [0, st, ty]], np.float32)
            interp = cv2.INTER_AREA if st < 1 else cv2.INTER_LINEAR
            warped = cv2.warpAffine(base, M, (FRAME_W, FRAME_H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            valid = cv2.warpAffine(np.ones((FRAME_H, FRAME_W), np.float32), M, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            fill = cv2.warpAffine(backdrop, M, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            a = valid[..., None]
            canvas = (a * warped.astype(np.float32) + (1 - a) * fill.astype(np.float32)).astype(np.uint8)
            gt = boxes * st + np.array([tx, ty, tx, ty], np.float32)
            gcls = cls
            if kern is not None:                                     # camera slew: the whole frame is smeared
                canvas = cv2.filter2D(canvas, -1, kern, borderType=cv2.BORDER_REPLICATE)
        if P.get("defocus"):
            canvas = cv2.GaussianBlur(canvas, (0, 0), P["defocus"])
        gain = 1.0 + rng.uniform(-0.08, 0.08)
        if len(noise_pool) < 6:                                  # sensor noise: a small pool of independent frames, reused at random
            noise_pool.append(rng.standard_normal(canvas.shape, dtype=np.float32) * np.float32(P["noise"]))
        noise = noise_pool[int(rng.integers(0, len(noise_pool)))] if len(noise_pool) == 6 else noise_pool[-1]
        canvas = np.clip(canvas.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8)
        full = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])                 # visibility of each target inside the canvas
        clipped = np.stack([np.clip(gt[:, 0], 0, FRAME_W), np.clip(gt[:, 1], 0, FRAME_H), np.clip(gt[:, 2], 0, FRAME_W), np.clip(gt[:, 3], 0, FRAME_H)], 1)
        area = np.clip(clipped[:, 2] - clipped[:, 0], 0, None) * np.clip(clipped[:, 3] - clipped[:, 1], 0, None)
        frac = area / np.maximum(full, 1e-6)
        vis = frac >= 0.6
        ignore = bool(np.any((frac > 0.05) & (frac < 0.6)))
        yield ClipFrame(canvas, clipped.astype(np.float32), gcls, vis, ignore)


def pick_clip_specs(images: Sequence[EvalImage], clips_per_kind: int, n_frames: int, seed: int = 1234) -> List[ClipSpec]:
    """Deterministic spec list. Composite kinds (small, clutter) need an image whose first box crop contains no other box and a background from another scene."""
    rng = np.random.default_rng(seed)
    usable = [i for i, im in enumerate(images) if len(im.gt_xyxy) >= 1]
    specs: List[ClipSpec] = []
    for kind in KINDS:
        pool = list(usable)
        if kind in COMPOSITE:
            ok = []
            for i in pool:
                g = images[i].gt_xyxy
                if len(g) == 1:
                    ok.append(i)
                else:
                    b0 = g[0]; w, h = b0[2] - b0[0], b0[3] - b0[1]
                    pb = np.array([[b0[0] - .15 * w, b0[1] - .15 * h, b0[2] + .15 * w, b0[3] + .15 * h]])
                    if not (iou_matrix(pb, g[1:]) > 0).any():
                        ok.append(i)
            pool = ok or pool
        picks = rng.choice(pool, size=min(clips_per_kind, len(pool)), replace=len(pool) < clips_per_kind)
        for j, i in enumerate(picks):
            bg = -1
            if kind in COMPOSITE:
                other = [k for k in usable if images[k].scene != images[int(i)].scene] or usable
                bg = int(rng.choice(other))
            specs.append(ClipSpec(kind, int(i), int(rng.integers(1, 2 ** 31 - 1)), n_frames, bg))
    return specs


# =============================================================================================== temporal metrics
@dataclass
class FrameRecord:
    gt_xyxy: np.ndarray
    gt_cls: np.ndarray
    visible: np.ndarray
    ignore: bool
    det: Det
    ms: float


def _runs(flags: Sequence[bool]) -> List[int]:
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        else:
            if cur:
                out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def temporal_metrics(frames: Sequence[FrameRecord], op_conf: float = 0.5) -> Dict[str, Any]:
    """Per-target time series (target = GT index, stable because the synthetic motion is rigid) aggregated over targets of one clip."""
    n_t = max((len(f.gt_xyxy) for f in frames), default=0)
    vis_total = det_total = dropouts = fp_total = 0
    runs_all: List[int] = []
    longest: List[float] = []
    stay_num = stay_den = 0
    conf_std: List[float] = []
    conf_dif: List[float] = []
    cerr: List[float] = []
    cjit: List[float] = []
    sjit: List[float] = []
    acquire: List[float] = []
    n_frames_scored = 0
    for f in frames:
        if f.ignore:
            continue
        n_frames_scored += 1
        d = f.det
        keep = d.conf >= op_conf
        db, dc, dcl = d.xyxy[keep], d.conf[keep], d.cls[keep]
        used = np.zeros(len(db), bool)
        if len(db) and len(f.gt_xyxy):
            ious = iou_matrix(db, f.gt_xyxy)
            for j in np.argsort([-1 if v else 0 for v in f.visible]):                       # visible targets first
                best, bi = 0.5, -1
                for i in range(len(db)):
                    if not used[i] and dcl[i] == f.gt_cls[j] and ious[i, j] >= best:
                        best, bi = ious[i, j], i
                if bi >= 0:
                    used[bi] = True
        fp_total += int((~used).sum())
    for ti in range(n_t):
        series = []
        for f in frames:
            if f.ignore or ti >= len(f.gt_xyxy) or not f.visible[ti]:
                series.append(None)
                continue
            d = f.det
            keep = np.where(d.conf >= op_conf)[0]
            best, bi = 0.5, -1
            if len(keep):
                ious = iou_matrix(d.xyxy[keep], f.gt_xyxy[ti:ti + 1])[:, 0]
                for q, i in enumerate(keep):
                    if d.cls[i] == f.gt_cls[ti] and ious[q] >= best:
                        best, bi = ious[q], i
            series.append((f, bi))
        flags = [s is not None and s[1] >= 0 for s in series]
        vis_idx = [k for k, s in enumerate(series) if s is not None]
        if not vis_idx:
            continue
        vis_total += len(vis_idx)
        det_total += sum(flags)
        seq = [flags[k] for k in vis_idx]
        dropouts += sum(1 for a, b in zip(seq, seq[1:]) if a and not b)
        r = _runs(seq)
        runs_all += r
        longest.append((max(r) if r else 0) / len(seq))
        for a, b in zip(seq, seq[1:]):
            if a:
                stay_den += 1
                stay_num += int(b)
        first = next((q for q, v in enumerate(seq) if v), None)
        acquire.append(float(first) if first is not None else float(len(seq)))
        prev = None
        confs: List[float] = []
        for k in vis_idx:
            if not flags[k]:
                prev = None
                continue
            f, bi = series[k]
            d = f.det
            gx, gy = (f.gt_xyxy[ti, 0] + f.gt_xyxy[ti, 2]) / 2, (f.gt_xyxy[ti, 1] + f.gt_xyxy[ti, 3]) / 2
            dx, dy = (d.xyxy[bi, 0] + d.xyxy[bi, 2]) / 2, (d.xyxy[bi, 1] + d.xyxy[bi, 3]) / 2
            err = (dx - gx, dy - gy)
            lw = math.log(max(d.xyxy[bi, 2] - d.xyxy[bi, 0], 1e-3) / max(f.gt_xyxy[ti, 2] - f.gt_xyxy[ti, 0], 1e-3))
            lh = math.log(max(d.xyxy[bi, 3] - d.xyxy[bi, 1], 1e-3) / max(f.gt_xyxy[ti, 3] - f.gt_xyxy[ti, 1], 1e-3))
            cerr.append(math.hypot(*err))
            confs.append(float(d.conf[bi]))
            if prev is not None:                           # consecutive-frame statistics only across consecutive detections
                cjit.append(math.hypot(err[0] - prev[0], err[1] - prev[1]))
                sjit.append(math.hypot(lw - prev[2], lh - prev[3]))
                conf_dif.append(abs(confs[-1] - confs[-2]))
            prev = (err[0], err[1], lw, lh)
        if len(confs) > 1:
            conf_std.append(float(np.std(confs)))
    ms = np.array([f.ms for f in frames], float) if frames else np.zeros(1)
    nan = float("nan")
    return {
        "frames": len(frames), "target_frames": vis_total, "detected_frames": det_total,
        "missed_frame_rate": 1 - det_total / vis_total if vis_total else nan,
        "dropouts_per_100_frames": 100 * dropouts / vis_total if vis_total else nan,
        "longest_run_fraction": float(np.mean(longest)) if longest else nan,
        "mean_run_length": float(np.mean(runs_all)) if runs_all else 0.0,
        "p_detect_given_prev_detect": stay_num / stay_den if stay_den else nan,
        "frames_to_acquire": float(np.mean(acquire)) if acquire else nan,
        "conf_std": float(np.mean(conf_std)) if conf_std else nan,
        "conf_abs_diff": float(np.mean(conf_dif)) if conf_dif else nan,
        "centre_err_px": float(np.mean(cerr)) if cerr else nan,
        "centre_jitter_px": float(np.mean(cjit)) if cjit else nan,
        "box_size_jitter": float(np.mean(sjit)) if sjit else nan,       # mean |delta log(w), log(h) error| between consecutive frames
        "FP_per_frame": fp_total / max(n_frames_scored, 1),
        "latency_ms_mean": float(ms.mean()), "latency_ms_p99": float(np.percentile(ms, 99)),
    }


def merge_temporal(per_clip: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [k for k in per_clip[0] if k not in ("frames", "target_frames", "detected_frames")]
    out: Dict[str, Any] = {k: float(np.nanmean([c[k] for c in per_clip])) if not all(math.isnan(c[k]) for c in per_clip) else float("nan") for k in keys}
    out["clips"] = len(per_clip)
    out["target_frames"] = int(sum(c["target_frames"] for c in per_clip))
    return out


# =============================================================================================== running an engine
def _to_det(dets: Any) -> Det:
    return Det(np.asarray(dets.xyxy, np.float32).reshape(-1, 4), np.asarray(dets.conf, np.float32).reshape(-1), np.asarray(dets.cls, np.int32).reshape(-1))


def block_bootstrap(items: Sequence[Tuple[np.ndarray, np.ndarray, Det]], op_conf: float = 0.5, block: int = 8, reps: int = 200,
                    seed: int = 0) -> Dict[str, Tuple[float, float]]:
    """95 % intervals by resampling BLOCKS of consecutive images (neighbouring frames are near-duplicates, so resampling single
    images would claim far more certainty than ~100 correlated frames provide)."""
    rng = np.random.default_rng(seed)
    blocks = [list(items[i:i + block]) for i in range(0, len(items), block)]
    acc: Dict[str, List[float]] = {"mAP50": [], "recall@op": [], "precision@op": []}
    for _ in range(reps):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        r = score_detections([it for k in pick for it in blocks[k]], op_conf)
        for key in acc:
            acc[key].append(r[key])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items()}


def run_still(engine: Any, images: Sequence[EvalImage], op_conf: float = 0.5, ci: bool = True) -> Dict[str, Any]:
    items, ms = [], []
    for im in images:
        if hasattr(engine, "reset_state"):
            engine.reset_state()                                      # stills are unrelated frames: stateful wrappers (temporal ROI) must not carry state across them
        d, tm = engine.infer(im.frame)
        items.append((im.gt_xyxy, im.gt_cls, _to_det(d)))
        ms.append(getattr(tm, "total_ms", 0.0))
    res = score_detections(items, op_conf)
    res["latency_ms_mean"] = float(np.mean(ms)) if ms else float("nan")
    if ci and len(items) >= 16:
        res["ci95"] = block_bootstrap(items, op_conf)
    return res


def run_negatives(engine: Any, images: Sequence[EvalImage], op_conf: float = 0.5) -> Dict[str, Any]:
    """False positives on ROCKET-FREE backgrounds: every labelled rocket of each held-out photo is inpainted away (real scene, real decoys such as red
    pen cases / extinguishers / doors), so ANY detection is a false positive.  Inpainting leaves smooth patches, so absolute numbers are a floor-ish proxy;
    the comparison between detectors on identical frames is what matters."""
    nfp, mx = [], []
    for im in images:
        neg = _remove_boxes(im.frame, im.gt_xyxy)
        if hasattr(engine, "reset_state"):
            engine.reset_state()
        d, _ = engine.infer(neg)
        conf = np.asarray(d.conf, np.float32)
        nfp.append(int((conf >= op_conf).sum()))
        mx.append(float(conf.max()) if len(conf) else 0.0)
    mx_a = np.array(mx)
    return {"images": len(images), "FP_per_image@op": float(np.mean(nfp)) if nfp else float("nan"), "images_with_FP@op": float(np.mean(np.array(nfp) > 0)) if nfp else float("nan"),
            "max_conf_median": float(np.median(mx_a)) if len(mx_a) else float("nan"), "max_conf_p95": float(np.percentile(mx_a, 95)) if len(mx_a) else float("nan"),
            "FP_per_image@0.3": float(np.mean(mx_a >= 0.3)) if len(mx_a) else float("nan")}


def run_clips_multi(engines: Dict[str, Any], images: Sequence[EvalImage], specs: Sequence[ClipSpec], op_conf: float = 0.5) -> Dict[str, Dict[str, Any]]:
    """Generate each clip ONCE and feed the identical frames to every engine (A and B see exactly the same video)."""
    by: Dict[str, Dict[str, List[Dict[str, Any]]]] = {n: {} for n in engines}
    for spec in specs:
        for eng in engines.values():
            if hasattr(eng, "reset_state"):
                eng.reset_state()
        recs: Dict[str, List[FrameRecord]] = {n: [] for n in engines}
        for cf in generate_clip(spec, images):
            for n, eng in engines.items():
                t0 = time.perf_counter()
                d, tm = eng.infer(cf.frame)
                wall = (time.perf_counter() - t0) * 1000
                recs[n].append(FrameRecord(cf.gt_xyxy, cf.gt_cls, cf.visible, cf.ignore, _to_det(d), getattr(tm, "total_ms", wall) or wall))
        for n in engines:
            by[n].setdefault(spec.kind, []).append(temporal_metrics(recs[n], op_conf))
    out: Dict[str, Dict[str, Any]] = {}
    for n, kinds in by.items():
        out[n] = {k: merge_temporal(v) for k, v in kinds.items()}
        out[n]["ALL"] = merge_temporal([c for v in kinds.values() for c in v])
    return out


def run_clips(engine: Any, images: Sequence[EvalImage], specs: Sequence[ClipSpec], op_conf: float = 0.5) -> Dict[str, Any]:
    return run_clips_multi({"e": engine}, images, specs, op_conf)["e"]


# =============================================================================================== GPU guard / resources
class BenchmarkEnvError(RuntimeError):
    pass


def gpu_sample(seconds: float = 1.5, interval: float = 0.1) -> Dict[str, float]:
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    utils, t_end = [], time.time() + seconds
    while time.time() < t_end:
        utils.append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        time.sleep(interval)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    return {"util_mean": float(np.mean(utils)), "util_max": float(np.max(utils)), "used_mb": mem.used / 2 ** 20, "free_mb": mem.free / 2 ** 20,
            "total_mb": mem.total / 2 ** 20}


def gpu_idle_check(sampler: Callable[[], Dict[str, float]] = gpu_sample, max_util: float = 15.0, min_free_mb: float = 3000.0) -> Dict[str, float]:
    s = sampler()
    if s["util_mean"] > max_util or s["free_mb"] < min_free_mb:
        raise BenchmarkEnvError(
            f"GPU is busy (utilisation {s['util_mean']:.0f} %, free VRAM {s['free_mb']:.0f} MB of {s['total_mb']:.0f} MB): another program "
            f"(a game?) is using it, so latency numbers would be wrong. Close it, or pass --allow-busy-gpu to measure anyway (then do not trust speed).")
    return s


def speed_probe(engine: Any, frame: np.ndarray, n: int = 400, warm: int = 40) -> Dict[str, Any]:
    """Latency distribution + FPS + GPU/CPU utilisation sampled in a side thread while the loop runs back to back."""
    import psutil
    for _ in range(warm):
        engine.infer(frame)
    stop = threading.Event()
    samples: Dict[str, List[float]] = {"gpu": [], "vram": [], "cpu": []}

    def sampler() -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            h = None
        proc = psutil.Process()
        proc.cpu_percent(None)
        while not stop.wait(0.1):
            if h is not None:
                samples["gpu"].append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                samples["vram"].append(pynvml.nvmlDeviceGetMemoryInfo(h).used / 2 ** 20)
            samples["cpu"].append(proc.cpu_percent(None))
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    tot, pre, inf, post = [], [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        _, tm = engine.infer(frame)
        tot.append((time.perf_counter() - t0) * 1000)
        pre.append(getattr(tm, "preprocess_ms", float("nan")))
        inf.append(getattr(tm, "gpu_infer_ms", float("nan")))
        post.append(getattr(tm, "postprocess_ms", float("nan")))
    stop.set()
    th.join(1.0)
    a = np.array(tot)
    return {"n": n, "total_ms_mean": float(a.mean()), "total_ms_p50": float(np.percentile(a, 50)), "total_ms_p95": float(np.percentile(a, 95)),
            "total_ms_p99": float(np.percentile(a, 99)), "fps_capacity": float(1000 / a.mean()),
            "pre_ms": float(np.nanmean(pre)), "infer_ms": float(np.nanmean(inf)), "post_ms": float(np.nanmean(post)),
            "gpu_util_pct": float(np.mean(samples["gpu"])) if samples["gpu"] else float("nan"),
            "vram_used_mb_peak": float(np.max(samples["vram"])) if samples["vram"] else float("nan"),
            "cpu_pct_of_one_core": float(np.mean(samples["cpu"])) if samples["cpu"] else float("nan")}


# =============================================================================================== engines
ENGINE_FACTORIES: Dict[str, Callable[[str], Any]] = {}


def register_engine(name: str):
    def deco(fn: Callable[[str], Any]):
        ENGINE_FACTORIES[name] = fn
        return fn
    return deco


def _gpu_inference(model_path: Optional[str], w: int = 640, h: int = 384):
    import config as C
    from inference import GPUInference
    cfg = dataclasses.replace(C.Config(), inference_width=w, inference_height=h, warmup_iterations=10)
    eng = GPUInference(cfg, model_path)                    # read-only load: the .pt is only opened, never written
    eng.warmup((FRAME_H, FRAME_W))
    return eng


@register_engine("A")
def _engine_a(_arg: str):
    """MODEL A exactly as the app runs it (PyTorch FP16 + CUDA graph). The checkpoint is only read."""
    return _gpu_inference(None)


@register_engine("pt")
def _engine_pt(arg: str):
    """Any Ultralytics Detect-head checkpoint through the same engine (e.g. a RAVAN-trained control)."""
    return _gpu_inference(arg)


def merge_ios(rows: List[np.ndarray], thr: float = 0.5, floor: float = 0.25, larger_if: float = 0.6):
    """Merge detections from several passes without ever GROWING a box or letting a weak box override a strong one.
    Only detections with conf >= `floor` take part (DETR output carries many low-score overlapping boxes).  Same class + intersection-over-SMALLER >= thr means the smaller box
    is (mostly) inside the larger one - a truncated or duplicate view of the same object: the more confident box is kept, and takes the LARGER view's extent only when that larger
    view is at least `larger_if` x as confident.  (A union-merge chains and ends in whole-frame boxes; a size-only rule let weak large boxes overwrite strong tight ones;
    both were measured and rejected.)  rows: list of (n,6) arrays x1,y1,x2,y2,conf,cls."""
    from detections import Detections
    if not rows:
        return Detections.empty()
    r = np.concatenate(rows, axis=0)
    r = r[r[:, 4] >= floor]
    out: List[List[float]] = []
    for c in np.unique(r[:, 5]):
        rc = r[r[:, 5] == c]
        kept: List[List[float]] = []
        for i in np.argsort(-rc[:, 4]):
            cur = [float(v) for v in rc[i]]
            merged = False
            for k in kept:
                iw, ih = min(cur[2], k[2]) - max(cur[0], k[0]), min(cur[3], k[3]) - max(cur[1], k[1])
                inter = max(iw, 0.0) * max(ih, 0.0)
                a_cur, a_k = (cur[2] - cur[0]) * (cur[3] - cur[1]), (k[2] - k[0]) * (k[3] - k[1])
                small = min(a_cur, a_k)
                if small > 0 and inter / small >= thr:
                    if a_cur > a_k and cur[4] >= larger_if * k[4]:
                        k[0], k[1], k[2], k[3] = cur[0], cur[1], cur[2], cur[3]
                    merged = True
                    break
            if not merged:
                kept.append(cur)
        out += kept
    return Detections.from_rows(np.array(out, np.float32)) if out else Detections.empty()


class TiledEngine:
    """SAHI-style inference around any engine: rows x cols overlapping tiles (each tile is run through the inner engine, which resizes it to its own input, so small
    targets get 1/ (tile fraction) more pixels) PLUS one full-frame pass for large targets; detections merged with per-class NMS.  Latency = the sum of the passes."""

    def __init__(self, inner: Any, rows: int, cols: int, overlap: float = 0.15, full: bool = True, nms_iou: float = 0.5) -> None:
        self.inner, self.rows, self.cols, self.overlap, self.full, self.nms_iou = inner, rows, cols, overlap, full, nms_iou
        self.names = inner.names
        self.net = inner.net
        self.dtype = inner.dtype
        self.using_graph = getattr(inner, "using_graph", False)

    def reset_state(self) -> None:
        if hasattr(self.inner, "reset_state"):
            self.inner.reset_state()

    def _tiles(self, h: int, w: int):
        th, tw = h / (self.rows - (self.rows - 1) * self.overlap), w / (self.cols - (self.cols - 1) * self.overlap)
        sy, sx = th * (1 - self.overlap), tw * (1 - self.overlap)
        for r in range(self.rows):
            for c in range(self.cols):
                y0, x0 = int(round(r * sy)), int(round(c * sx))
                yield x0, y0, min(w, int(round(x0 + tw))), min(h, int(round(y0 + th)))

    def infer(self, frame: np.ndarray):
        from detections import Detections
        from inference import InferenceTiming
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        rows: List[np.ndarray] = []
        tm_sum = InferenceTiming()
        passes = [(0, 0, W, H)] if self.full else []
        passes += list(self._tiles(H, W))
        for (x0, y0, x1, y1) in passes:
            crop = frame if (x1 - x0, y1 - y0) == (W, H) else np.ascontiguousarray(frame[y0:y1, x0:x1])
            d, tm = self.inner.infer(crop)
            for f in ("copy_ms", "gpu_pre_ms", "gpu_infer_ms", "gpu_post_ms", "sync_ms", "nms_ms"):
                setattr(tm_sum, f, getattr(tm_sum, f) + getattr(tm, f))
            if len(d):
                b = d.xyxy.copy()
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                rows.append(np.concatenate([b, d.conf[:, None], d.cls[:, None].astype(np.float32)], axis=1))
        det = merge_ios(rows, self.nms_iou)
        tm_sum.total_ms = (time.perf_counter() - t0) * 1000.0
        return det, tm_sum

    def close(self) -> None:
        self.inner.close()


class ColorClassEngine:
    """HYBRID classification around any detector: the network only has to find the ROCKET (class-agnostic: boxes of different classes that overlap collapse to the most
    confident one); Foe vs Friendly is then decided by COLOUR in the centre of the box, because in the RAVAN data the classes ARE colours (red/pink = Foe, green = Friendly:
    0/302 Foe boxes and 3/63 Friendly boxes disagree with the rule).  Costs one tiny HSV test per box.  Valid ONLY while the Foe/Friendly definition is colour-based."""

    def __init__(self, inner: Any, centre: float = 0.5, merge_iou: float = 0.5) -> None:
        self.inner, self.centre, self.merge_iou = inner, centre, merge_iou
        self.names, self.net, self.dtype = inner.names, inner.net, inner.dtype
        self.using_graph = getattr(inner, "using_graph", False)

    def reset_state(self) -> None:
        if hasattr(self.inner, "reset_state"):
            self.inner.reset_state()

    def _is_green(self, frame: np.ndarray, box: np.ndarray) -> bool:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        c = frame[max(int(y1 + h * (1 - self.centre) / 2), 0):int(y2 - h * (1 - self.centre) / 2), max(int(x1 + w * (1 - self.centre) / 2), 0):int(x2 - w * (1 - self.centre) / 2)]
        if c.size == 0:
            return False
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
        red = float((((hh <= 10) | (hh >= 160)) & (ss > 110) & (vv > 70)).mean())
        green = float(((hh >= 35) & (hh <= 90) & (ss > 70) & (vv > 50)).mean())
        return green > red

    def infer(self, frame: np.ndarray):
        from detr_inference import colour_resolve
        d, tm = self.inner.infer(frame)
        return colour_resolve(frame, d, self.centre, self.merge_iou), tm

    def close(self) -> None:
        self.inner.close()


@register_engine("color")
def _engine_color(arg: str):
    """color:<inner engine spec>   e.g. color:rfdetr:E:/.../checkpoint_best_total.pth"""
    iname, _, iarg = arg.partition(":")
    return ColorClassEngine(ENGINE_FACTORIES[iname](iarg))


class RoiEngine:
    """TEMPORAL ROI around any engine: after a confident detection, the next frame is processed as a CROP around it (square, `pad` x the box, at least `min_side` px), so a
    small target gets several times more network pixels for ONE forward pass.  A full-frame pass runs when nothing is being tracked, every `full_every` frames (to find new
    targets), and as a fallback whenever the crop finds nothing.  Stateful: reset_state() clears it (the harness resets per clip / per still image)."""

    def __init__(self, inner: Any, pad: float = 3.0, min_side: int = 384, full_every: int = 15, track_conf: float = 0.3, max_rois: int = 3) -> None:
        self.inner, self.pad, self.min_side, self.full_every, self.track_conf, self.max_rois = inner, pad, min_side, full_every, track_conf, max_rois
        self.names, self.net, self.dtype = inner.names, inner.net, inner.dtype
        self.using_graph = getattr(inner, "using_graph", False)
        self.passes_full = self.passes_roi = 0
        self.reset_state()

    def reset_state(self) -> None:
        self._boxes: List[np.ndarray] = []
        self._since_full = 0
        if hasattr(self.inner, "reset_state"):
            self.inner.reset_state()

    def _roi(self, box: np.ndarray, W: int, H: int):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        side = max(self.min_side, self.pad * max(box[2] - box[0], box[3] - box[1]))
        side = min(side, max(W, H))
        x0 = int(round(min(max(cx - side / 2, 0), max(W - side, 0)))); y0 = int(round(min(max(cy - side / 2, 0), max(H - side, 0))))
        return x0, y0, int(min(W, x0 + side)), int(min(H, y0 + side))

    def infer(self, frame: np.ndarray):
        from detections import Detections
        from inference import InferenceTiming
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        tm_sum = InferenceTiming()
        rows: List[np.ndarray] = []

        def run(x0, y0, x1, y1):
            crop = frame if (x1 - x0, y1 - y0) == (W, H) else np.ascontiguousarray(frame[y0:y1, x0:x1])
            d, tm = self.inner.infer(crop)
            for f in ("copy_ms", "gpu_pre_ms", "gpu_infer_ms", "gpu_post_ms", "sync_ms", "nms_ms"):
                setattr(tm_sum, f, getattr(tm_sum, f) + getattr(tm, f))
            if len(d):
                b = d.xyxy.copy()
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                rows.append(np.concatenate([b, d.conf[:, None], d.cls[:, None].astype(np.float32)], axis=1))
            return len(d)

        full = not self._boxes or self._since_full >= self.full_every
        if not full:
            found = 0
            for box in self._boxes[: self.max_rois]:
                found += run(*self._roi(box, W, H))
                self.passes_roi += 1
            if not found:
                full = True                                                      # the crop lost the target: look at the whole frame this frame
            else:
                self._since_full += 1
        if full:
            run(0, 0, W, H)
            self.passes_full += 1
            self._since_full = 0
        det = merge_ios(rows, 0.5)
        self._boxes = [det.xyxy[i] for i in np.argsort(-det.conf) if det.conf[i] >= self.track_conf][: self.max_rois] if len(det) else []
        tm_sum.total_ms = (time.perf_counter() - t0) * 1000.0
        return det, tm_sum

    def close(self) -> None:
        self.inner.close()


@register_engine("roi")
def _engine_roi(arg: str):
    """roi:<inner engine spec>   e.g. roi:rfdetr:E:/.../checkpoint_best_total.pth"""
    iname, _, iarg = arg.partition(":")
    return RoiEngine(ENGINE_FACTORIES[iname](iarg))


@register_engine("tiled")
def _engine_tiled(arg: str):
    """tiled:<rows>x<cols>|<inner engine spec>   e.g. tiled:2x2|rfdetr:E:/.../checkpoint_best_total.pth"""
    spec, inner_spec = arg.split("|", 1)
    rows, cols = (int(v) for v in spec.split("x"))
    iname, _, iarg = inner_spec.partition(":")
    return TiledEngine(ENGINE_FACTORIES[iname](iarg), rows, cols)


@register_engine("rfdetr")
def _engine_rfdetr(arg: str):
    """Fine-tuned RF-DETR checkpoint through detr_inference.RFDETREngine (needs an environment with `rfdetr`, e.g. .venv_train)."""
    from detr_inference import RFDETREngine
    eng = RFDETREngine(arg)
    eng.warmup((FRAME_H, FRAME_W), iterations=30)
    return eng


@register_engine("dfine")
def _engine_dfine(arg: str):
    """Fine-tuned D-FINE: arg = <checkpoint.pth>|<config.yml>"""
    from detr_inference import DFINEEngine
    ck, cfg = arg.rsplit("|", 1)
    eng = DFINEEngine(ck, cfg)
    eng.warmup((FRAME_H, FRAME_W), iterations=30)
    return eng


# =============================================================================================== CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    ap.add_argument("--engine", action="append", required=True, help="repeatable: A | pt:<path/to/checkpoint.pt> | <registered name>[:arg]")
    ap.add_argument("--root", default=DS, help="dataset root (datasets/ravan_model_b or datasets/ravan_model_b_v2)")
    ap.add_argument("--protocol", default="holdout_S3")
    ap.add_argument("--part", default="test")
    ap.add_argument("--op-conf", type=float, default=0.5)
    ap.add_argument("--clips-per-kind", type=int, default=4)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--only-negatives", action="store_true", help="run just the rocket-free-background false-positive test")
    ap.add_argument("--no-speed", action="store_true", help="skip the speed probe (e.g. while the GPU is shared)")
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--out", default=None, help="output JSON (default docs/model_b/data/bench_<engines>_<protocol>_<part>.json)")
    args = ap.parse_args()
    for spec_s in args.engine:
        if spec_s.partition(":")[0] not in ENGINE_FACTORIES:
            print(f"unknown engine '{spec_s}'; registered: {sorted(ENGINE_FACTORIES)}")
            return 2
    try:
        idle = gpu_idle_check()
    except BenchmarkEnvError as exc:
        if not args.allow_busy_gpu:
            print("REFUSING TO BENCHMARK:", exc)
            return 3
        print("WARNING (busy GPU, speed invalid):", exc)
        idle = {}
    images = load_eval_images(args.protocol, args.part, root=args.root)
    print(f"{args.protocol}/{args.part}: {len(images)} images, scenes {sorted({i.scene for i in images})}")
    engines = {}
    for spec_s in args.engine:
        name, _, arg = spec_s.partition(":")
        engines[spec_s] = ENGINE_FACTORIES[name](arg)
    res: Dict[str, Any] = {"protocol": args.protocol, "part": args.part, "idle_gpu": idle, "op_conf": args.op_conf, "engines": {}}
    if args.only_negatives:
        for key, eng in engines.items():
            res["engines"][key] = {"negatives": run_negatives(eng, images, args.op_conf)}
            n = res["engines"][key]["negatives"]
            print(f"[{key}] NEGATIVES  FP/img@{args.op_conf} {n['FP_per_image@op']:.3f}  images with FP {100 * n['images_with_FP@op']:.0f}%  max-conf median {n['max_conf_median']:.2f}  p95 {n['max_conf_p95']:.2f}  >=0.3: {100 * n['FP_per_image@0.3']:.0f}%")
        out = args.out or os.path.join(ROOT, "docs", "model_b", "data", f"neg_{args.protocol}_{args.part}.json")
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float)
        print("saved", out)
        return 0
    for key, eng in engines.items():
        res["engines"][key] = {"still_all": run_still(eng, images, args.op_conf), "negatives": run_negatives(eng, images, args.op_conf),
                               "still_landscape": run_still(eng, [i for i in images if i.landscape], args.op_conf)}
    specs = pick_clip_specs(images, args.clips_per_kind, args.frames)
    for key, vid in run_clips_multi(engines, images, specs, args.op_conf).items():
        res["engines"][key]["video"] = vid
    if not args.no_speed:
        for key, eng in engines.items():
            res["engines"][key]["speed"] = speed_probe(eng, images[0].frame)
    for key, r in res["engines"].items():
        s = r["still_all"]
        ci = s.get("ci95", {})
        if ci:
            print(f"[{key}] 95% CI  mAP50 {ci['mAP50'][0]:.2f}-{ci['mAP50'][1]:.2f}  recall@op {ci['recall@op'][0]:.2f}-{ci['recall@op'][1]:.2f}")
        print(f"[{key}] STILL  mAP50 {s['mAP50']:.3f}  mAP50-95 {s['mAP50_95']:.3f}  rec@op {s['recall@op']:.2f}  prec@op {s['precision@op']:.2f}  FP/img {s['FP_per_image@op']:.2f}")
        for k, v in r["video"].items():
            print(f"[{key}] VIDEO {k:8s} missed {v['missed_frame_rate']:.2f}  dropouts/100 {v['dropouts_per_100_frames']:.1f}  jitter {v['centre_jitter_px']:.1f}px")
        if "speed" in r:
            sp = r["speed"]
            print(f"[{key}] SPEED  {sp['total_ms_mean']:.2f} ms mean  p99 {sp['total_ms_p99']:.2f}  {sp['fps_capacity']:.0f} FPS  GPU {sp['gpu_util_pct']:.0f} %  VRAM {sp['vram_used_mb_peak']:.0f} MB")
    tag = "+".join(k.replace(":", "_").replace("\\", "_").replace("/", "_")[-24:] for k in engines)
    out = args.out or os.path.join(ROOT, "docs", "model_b", "data", f"bench_{tag}_{args.protocol}_{args.part}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
