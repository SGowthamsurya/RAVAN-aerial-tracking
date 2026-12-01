"""Semi-automatic labels for recorded RAVAN takes (datasets/ravan_video/raw/<session>), reviewed by eye before use.

Per take:
  * empty_* scenarios     -> every frame is a NEGATIVE (no rocket); Model B's detections there are recorded as false positives (and the frames are checked on sheets).
  * rocket scenarios      -> ANCHOR = Model B detection with confidence >= --anchor (sharp frames).  Between two anchors at most --max-gap frames apart (the rocket was
                             blurred / dim, not gone), each frame gets a candidate box, in this order:
                               1. a low-confidence Model B box (>= --low) inside the corridor spanned by the two anchors AND on moving pixels, else
                               2. the largest moving blob that has the rocket's colours (hue histogram learned from this take's anchors) inside the corridor.
                             Frames with no consistent candidate stay UNLABELLED (excluded) - never guessed.
  * friendly_mixed        -> two rockets: anchors only.
Writes datasets/ravan_video/labels/<session>/<take>.json and review contact sheets (datasets/ravan_video/review/<session>/) that show every non-anchor label,
every 10th anchor, every empty-scene frame with a model detection and every 30th empty frame. Decisions from the visual review go to
datasets/ravan_video/labels/<session>/review.json (reject / fix by frame) and are applied by build_video_dataset.py.

    .venv_train\\Scripts\\python scripts/model_b/label_video.py --session session_01 [--model models/model_b/ravan_model_b.pth]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
VID = os.path.join(ROOT, "datasets", "ravan_video")
S = 4                                   # analysis frames are 1/4 size (320x180)


def corridor(a, b, W, H, grow=0.6):
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2, y2 = max(a[2], b[2]), max(a[3], b[3])
    g = grow * max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return max(0, x1 - g), max(0, y1 - g), min(W, x2 + g), min(H, y2 + g)


def inside(c, r):
    return r[0] <= c[0] <= r[2] and r[1] <= c[1] <= r[3]


def colour_model(small, anchors):
    """Hue-saturation ratio histogram: rocket pixels (inside anchor boxes) vs whole frames, learned from THIS take (adapts to dim light)."""
    rh = np.zeros((30, 32), np.float32)
    bh = np.zeros((30, 32), np.float32)
    for t, a in list(anchors.items())[:: max(1, len(anchors) // 60)]:
        hsv = cv2.cvtColor(small[t], cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        x1, y1, x2, y2 = [int(v / S) for v in a[:4]]
        m[max(0, y1):y2, max(0, x1):x2] = 255
        rh += cv2.calcHist([hsv], [0, 1], m, [30, 32], [0, 180, 0, 256])
        bh += cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    if rh.sum() == 0:
        return None
    # motion blur blends the rocket with the background: it keeps its hue but loses saturation. Spread every rocket bin to neighbouring hues and to
    # up to 8 lower saturation bins (~25 %), then smooth, so a smeared rocket still matches.
    ext = rh.copy()
    for k in range(1, 9):
        ext[:, :-k] = np.maximum(ext[:, :-k], rh[:, k:])
    rh = cv2.GaussianBlur(ext, (5, 5), 0)
    ratio = (rh / rh.sum()) / (bh / bh.sum() + 1e-6)
    return np.clip(ratio / max(ratio.max(), 1e-6) * 255.0, 0, 255).astype(np.float32)


def motion_mask(g, t, thr=16):
    n = len(g)
    p, q = max(0, t - 2), min(n - 1, t + 2)
    if p == t or q == t:
        return None
    d1 = cv2.absdiff(g[t], g[p]) > thr
    d2 = cv2.absdiff(g[t], g[q]) > thr
    return cv2.dilate((d1 & d2).astype(np.uint8), np.ones((3, 3), np.uint8))


def analyse(path, eng, low):
    cap = cv2.VideoCapture(path)
    dets, small = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d, _ = eng.infer(f)
        rows = [(*map(float, d.xyxy[i]), float(d.conf[i]), int(d.cls[i])) for i in range(len(d)) if d.conf[i] >= low]
        dets.append(sorted(rows, key=lambda r: -r[4]))
        small.append(cv2.resize(f, (f.shape[1] // S, f.shape[0] // S), interpolation=cv2.INTER_AREA))
    H, W = (small[0].shape[0] * S, small[0].shape[1] * S) if small else (720, 1280)
    cap.release()
    return dets, small, W, H


def label_take(scenario, dets, small, W, H, anchor_thr, low, max_gap):
    n = len(dets)
    labels, info = {}, dict(frames=n, anchors=0, low_conf=0, motion_colour=0, unlabelled=0, model_fp_frames=0)
    if scenario.startswith("empty"):
        for t in range(n):
            labels[t] = dict(boxes=[], source="empty-scene", model_dets=[r for r in dets[t] if r[4] >= 0.25])
            info["model_fp_frames"] += int(any(r[4] >= 0.5 for r in dets[t]))
        return labels, info
    multi = scenario.startswith("friendly")
    anchors = {}
    for t in range(n):
        strong = [r for r in dets[t] if r[4] >= anchor_thr]
        if strong:
            anchors[t] = strong if multi else strong[0]
    for t, a in anchors.items():
        rows = a if multi else [a]
        labels[t] = dict(boxes=[[*r[:4], r[5]] for r in rows], source="B-anchor", conf=[r[4] for r in rows])
    info["anchors"] = len(anchors)
    if multi or len(anchors) < 2:
        info["unlabelled"] = n - len(labels)
        return labels, info
    gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
    cm = colour_model(small, anchors)
    areas = [(a[2] - a[0]) * (a[3] - a[1]) for a in anchors.values()]
    med_area = float(np.median(areas))
    ts = sorted(anchors)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        if t1 - t0 <= 1 or t1 - t0 > max_gap:
            continue
        a, b = anchors[t0], anchors[t1]
        cls = a[5]
        cor = corridor(a, b, W, H)
        prev_c = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
        for t in range(t0 + 1, t1):
            mm = motion_mask(gray, t)
            box, src, conf = None, None, None
            for r in dets[t]:
                if r[4] >= anchor_thr or r[4] < low:
                    continue
                c = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
                if not inside(c, cor):
                    continue
                if mm is not None:
                    x1, y1, x2, y2 = [int(v / S) for v in r[:4]]
                    sub = mm[max(0, y1):y2, max(0, x1):x2]
                    if sub.size == 0 or sub.mean() < 0.15:
                        continue
                box, src, conf = list(r[:4]), "B-low", r[4]
                break
            if box is None and mm is not None and cm is not None:
                hsv = cv2.cvtColor(small[t], cv2.COLOR_BGR2HSV)
                bp = cv2.calcBackProject([hsv], [0, 1], cm, [0, 180, 0, 256], 1)
                sel = ((bp > 40) & (mm > 0)).astype(np.uint8)
                cx1, cy1, cx2, cy2 = [int(v / S) for v in cor]
                lim = np.zeros_like(sel)
                lim[cy1:cy2, cx1:cx2] = 1
                sel = cv2.morphologyEx(sel * lim, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                k, lab, st, cen = cv2.connectedComponentsWithStats(sel, connectivity=8)
                if k > 1:
                    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    x, y, w, h = st[j, :4]
                    bx = [x * S, y * S, (x + w) * S, (y + h) * S]
                    ar = (bx[2] - bx[0]) * (bx[3] - bx[1])
                    c = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
                    jump = np.hypot(c[0] - prev_c[0], c[1] - prev_c[1])
                    if 0.15 * med_area <= ar <= 8 * med_area and jump <= 0.35 * W:
                        pad = 0.06 * max(bx[2] - bx[0], bx[3] - bx[1])
                        box, src = [max(0, bx[0] - pad), max(0, bx[1] - pad), min(W, bx[2] + pad), min(H, bx[3] + pad)], "motion-colour"
            if box is not None:
                labels[t] = dict(boxes=[[*box, cls]], source=src, conf=[conf] if conf is not None else [])
                prev_c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                info["low_conf" if src == "B-low" else "motion_colour"] += 1
    info["unlabelled"] = n - len(labels)
    return labels, info


def pooled_colour_model(items):
    """Rocket colour learned from confident detections across ALL takes of one lighting (dim footage changes the colours, so bright and dim get their own)."""
    rh = np.zeros((30, 32), np.float32)
    bh = np.zeros((30, 32), np.float32)
    for small, a in items:
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        x1, y1, x2, y2 = [int(v / S) for v in a[:4]]
        w, h = x2 - x1, y2 - y1
        m[max(0, y1 + h // 6):y2 - h // 6, max(0, x1 + w // 6):x2 - w // 6] = 255          # inner part: less background, fewer fingers
        rh += cv2.calcHist([hsv], [0, 1], m, [30, 32], [0, 180, 0, 256])
        bh += cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    if rh.sum() == 0:
        return None
    ext = rh.copy()
    for k in range(1, 9):
        ext[:, :-k] = np.maximum(ext[:, :-k], rh[:, k:])
    rh = cv2.GaussianBlur(ext, (5, 5), 0)
    rn, bn = rh / rh.sum(), cv2.GaussianBlur(bh, (3, 3), 0) / bh.sum()
    post = rn / (rn + bn + 1e-5)                                          # P(rocket | colour bin), equal priors: 0..1
    post[rn < 1e-4] = 0.0                                                  # colours the rocket essentially never has
    return (post * 255.0).astype(np.float32)


def label_take_fg(scenario, dets, small, W, H, anchor_thr, low, cm, min_area_frac=0.0015, diff_thr=22, bp_thr=60):
    """Rocket takes: confident Model B box if any; otherwise the largest region that differs from the take's median background AND has the rocket's
    colour (a still rocket and a motion-blurred streak both qualify); a low-confidence Model B box overlapping that region is preferred for its shape."""
    n = len(dets)
    labels, info = {}, dict(frames=n, anchors=0, low_conf=0, fg_colour=0, unlabelled=0, model_fp_frames=0)
    bg = np.median(np.stack(small[:: max(1, n // 120)]), axis=0).astype(np.uint8)
    min_area = min_area_frac * small[0].shape[0] * small[0].shape[1]
    for t in range(n):
        strong = [r for r in dets[t] if r[4] >= anchor_thr]
        if strong:
            r = strong[0]
            labels[t] = dict(boxes=[[*r[:4], r[5]]], source="B-anchor", conf=[r[4]])
            info["anchors"] += 1
            continue
        if cm is None:
            continue
        fr = small[t]
        diff = cv2.absdiff(fr, bg).max(axis=2) > diff_thr
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0, 1], cm, [0, 180, 0, 256], 1) > bp_thr
        sel = cv2.morphologyEx((diff & bp).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        sel = cv2.dilate(sel, np.ones((5, 5), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(sel, connectivity=8)
        if k <= 1:
            continue
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[j, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = st[j, :4]
        box = [float(x * S), float(y * S), float((x + w) * S), float((y + h) * S)]
        best = None
        for r in dets[t]:
            if r[4] < low:
                continue
            ix = max(0, min(r[2], box[2]) - max(r[0], box[0])) * max(0, min(r[3], box[3]) - max(r[1], box[1]))
            if ix > 0.3 * (r[2] - r[0]) * (r[3] - r[1]):
                best = r
                break
        if best is not None:
            labels[t] = dict(boxes=[[*best[:4], best[5]]], source="B-low", conf=[best[4]])
            info["low_conf"] += 1
        else:
            labels[t] = dict(boxes=[[*box, 0]], source="fg-colour", conf=[])
            info["fg_colour"] += 1
    info["unlabelled"] = n - len(labels)
    return labels, info


COL = {"B-anchor": (0, 220, 0), "B-low": (0, 200, 255), "motion-colour": (255, 0, 255), "fg-colour": (255, 0, 255), "empty-scene": (255, 255, 0)}


def sheets(take, labels, small, out_dir, n_frames, cols=6, rows=5):
    pick = []
    for t in range(n_frames):
        L = labels.get(t)
        if L is None:
            continue
        s = L["source"]
        if s in ("B-low", "motion-colour", "fg-colour") or (s == "B-anchor" and t % 10 == 0) or (s == "empty-scene" and (L.get("model_dets") or t % 30 == 0)):
            pick.append(t)
    paths = []
    per = cols * rows
    th, tw = small[0].shape[:2]
    for k in range(0, len(pick), per):
        canvas = np.zeros((rows * (th + 18), cols * tw, 3), np.uint8)
        for i, t in enumerate(pick[k:k + per]):
            r, c = divmod(i, cols)
            im = small[t].copy()
            L = labels[t]
            for bx in L["boxes"]:
                cv2.rectangle(im, (int(bx[0] / S), int(bx[1] / S)), (int(bx[2] / S), int(bx[3] / S)), COL[L["source"]], 1)
            for md in L.get("model_dets") or []:
                cv2.rectangle(im, (int(md[0] / S), int(md[1] / S)), (int(md[2] / S), int(md[3] / S)), (0, 0, 255), 1)
            y0 = r * (th + 18)
            canvas[y0 + 18:y0 + 18 + th, c * tw:(c + 1) * tw] = im
            tag = f"{t} {L['source'][:6]}" + (f" {L['conf'][0]:.2f}" if L.get("conf") else "") + (" FP!" if L.get("model_dets") else "")
            cv2.putText(canvas, tag, (c * tw + 3, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL[L["source"]], 1, cv2.LINE_AA)
        p = os.path.join(out_dir, f"{os.path.splitext(take)[0]}_sheet{k // per:02d}.jpg")
        cv2.imwrite(p, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "model_b", "ravan_model_b.pth"))
    ap.add_argument("--anchor", type=float, default=0.6)
    ap.add_argument("--low", type=float, default=0.05)
    ap.add_argument("--max-gap", type=int, default=45, help="longest run of frames between two anchors that is filled (1.5 s at 30 FPS)")
    ap.add_argument("--only", default="", help="comma list of take files")
    ap.add_argument("--force-class", type=int, default=None, help="set every label to this class (e.g. 0 when only the red Foe rocket was used in the session)")
    ap.add_argument("--mode", choices=["fg", "gap"], default="fg", help="fg = background-difference + rocket colour (default); gap = fill only between nearby anchors")
    a = ap.parse_args()
    from ravan_bench import gpu_idle_check
    print("GPU idle check:", gpu_idle_check(min_free_mb=3000.0))
    from detr_inference import make_detr_engine
    raw = os.path.join(VID, "raw", a.session)
    man = json.load(open(os.path.join(raw, "session.json"), encoding="utf-8"))
    lab_dir = os.path.join(VID, "labels", a.session)
    rev_dir = os.path.join(VID, "review", a.session)
    os.makedirs(lab_dir, exist_ok=True)
    os.makedirs(rev_dir, exist_ok=True)
    eng = make_detr_engine(a.model, conf_floor=a.low, color_resolve=True)
    eng.warmup((720, 1280), iterations=20)
    summary = {}
    segs = [seg for seg in man["segments"] if not a.only or seg["file"] in a.only.split(",")]
    cache = {}
    for seg in segs:
        dets, small, W, H = analyse(os.path.join(raw, seg["file"]), eng, a.low)
        # brightness normalisation for the colour / background steps (dim takes are ~5x darker); detections above came from the ORIGINAL frames
        med = float(np.median([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for f in small[:: max(1, len(small) // 60)]]))
        gain = float(np.clip(120.0 / max(med, 1.0), 1.0, 6.0))
        if gain > 1.05:
            small = [cv2.convertScaleAbs(f, alpha=gain) for f in small]
        cache[seg["file"]] = (dets, small, W, H)
        seg["_gain"] = gain
        print(f"analysed {seg['file']} (median brightness {med:.0f}, gain {gain:.2f})", flush=True)
    models = {}
    for light in ("bright", "dim"):
        items = []
        for seg in segs:
            if seg["lighting"] != light or seg["scenario"].startswith(("empty", "friendly")):
                continue
            dets, small, W, H = cache[seg["file"]]
            items += [(small[t], d[0]) for t, d in enumerate(dets) if d and d[0][4] >= 0.8]
        models[light] = pooled_colour_model(items[:: max(1, len(items) // 400)]) if items else None
        print(f"colour model {light}: {len(items)} confident boxes", flush=True)
    for seg in segs:
        t0 = time.perf_counter()
        dets, small, W, H = cache.pop(seg["file"])
        if a.mode == "fg" and not seg["scenario"].startswith(("empty", "friendly")):
            labels, info = label_take_fg(seg["scenario"], dets, small, W, H, a.anchor, a.low, models.get(seg["lighting"]),
                                         diff_thr=int(22 * max(1.0, seg["_gain"] ** 0.5)))
        else:
            labels, info = label_take(seg["scenario"], dets, small, W, H, a.anchor, a.low, a.max_gap)
        if a.force_class is not None:
            for L in labels.values():
                for bx in L["boxes"]:
                    bx[4] = a.force_class
        sh = sheets(seg["file"], labels, small, rev_dir, len(dets))
        out = dict(take=seg["file"], scenario=seg["scenario"], lighting=seg["lighting"], take_no=seg["take"], width=W, height=H, model=a.model, brightness_gain=seg["_gain"],
                   thresholds=dict(anchor=a.anchor, low=a.low, max_gap=a.max_gap), info=info, sheets=[os.path.basename(p) for p in sh],
                   labels={str(t): v for t, v in labels.items()}, raw_detections={str(t): d for t, d in enumerate(dets) if d})
        json.dump(out, open(os.path.join(lab_dir, seg["file"].replace(".avi", ".json")), "w"), indent=0, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        summary[seg["file"]] = info
        print(f"{seg['file']:32s} {seg['scenario']:15s} frames {info['frames']:4d} anchors {info['anchors']:4d} B-low {info['low_conf']:3d} "
              f"fg/motion-colour {info.get('fg_colour', info.get('motion_colour', 0)):3d} unlabelled {info['unlabelled']:4d} model-FP-frames {info['model_fp_frames']:3d}  "
              f"sheets {len(sh)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    eng.close()
    json.dump(summary, open(os.path.join(lab_dir, "summary.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
