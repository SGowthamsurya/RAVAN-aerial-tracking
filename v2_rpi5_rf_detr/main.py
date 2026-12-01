"""RAVAN RF-DETR on the Raspberry Pi 5 - detection / tracking / path prediction (no hardware is driven).

Camera -> RF-DETR (ONNX Runtime, CPU) -> tracker / target state machine -> path prediction -> window

    ./run.sh                          live: camera + window (R reset tracker, D debug, P snapshot, Q quit)
    ./run.sh --no-display             live, headless (status line every 5 s)
    ./run.sh --source video.mp4       replay a video / image folder instead of the camera
    ./run.sh --selftest               same detections as the PC app? (bundled frames vs the PC's GPU results) + inference time
    ./run.sh --benchmark              measured FPS / latency on THIS Pi (bundled frames, then the live camera headless)
    ./run.sh --check                  environment report (opens no camera)
    ./run.sh --list-cameras           list /dev/video* and what CAMERA_INDEX=-1 would pick (opens nothing)

Raspberry Pi build of the PC main.py: the serial / servo / trigger tools and the desktop shell are gone, --selftest / --benchmark measure the Pi.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Optional

from config import ConfigError, PROJECT_ROOT, load_config, parse_override, resolve_path

log = logging.getLogger("ravan")
SELFTEST_DIR = os.path.join(PROJECT_ROOT, "selftest")


def setup_logging(level: str, log_dir: str, to_file: bool = True) -> Optional[str]:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-7s %(name)-16s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    path = None
    if to_file:
        try:
            d = resolve_path(log_dir)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"ravan_{time.strftime('%Y%m%d_%H%M%S')}.log")
            fh = RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError as exc:
            print(f"warning: cannot write log file ({exc}); logging to console only")
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="configuration file (default: config/ravan.toml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting, e.g. --set CAMERA_INDEX=1 (repeatable)")
    run = p.add_argument_group("run options")
    run.add_argument("--source", help="'camera' (default), a video file, an image folder or one image")
    run.add_argument("--no-display", action="store_true", help="headless")
    run.add_argument("--debug", action="store_true", help="debug overlay + DEBUG logging")
    run.add_argument("--unpaced", action="store_true", help="do not pace file sources like a camera")
    run.add_argument("--duration", type=float, default=0.0, help="stop automatically after N seconds (0 = run until quit)")
    tools = p.add_argument_group("tools")
    tools.add_argument("--check", action="store_true", help="environment report + one inference; opens no camera")
    tools.add_argument("--list-cameras", action="store_true", help="list cameras and what CAMERA_INDEX=-1 selects; opens nothing")
    tools.add_argument("--selftest", action="store_true", help="bundled frames: detections vs the PC app's GPU results + timing")
    tools.add_argument("--benchmark", action="store_true", help="measured inference time and live pipeline FPS on this machine")
    tools.add_argument("--bench-seconds", type=float, default=30.0, help="seconds of live pipeline in --benchmark (0 = skip the camera part)")
    return p


def _engine(cfg):
    from pipeline import Pipeline
    return Pipeline._make_engine(cfg)


def _selftest_frames() -> List[Dict[str, Any]]:
    import cv2
    with open(os.path.join(SELFTEST_DIR, "reference.json"), encoding="utf-8") as fh:
        ref = json.load(fh)
    out = []
    for item in ref["frames"]:
        img = cv2.imread(os.path.join(SELFTEST_DIR, item["file"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"selftest frame missing: {item['file']}")
        out.append(dict(item, image=img))
    return out


def cmd_check(cfg) -> int:
    from diagnostics import startup_report
    try:
        eng = _engine(cfg)
        eng.warmup((cfg.camera_height, cfg.camera_width), 1)
        print(startup_report(cfg, eng, {"Config": os.path.join(PROJECT_ROOT, "config", "ravan.toml")}))
        eng.close()
    except Exception as exc:
        print(startup_report(cfg))
        print(f"\nERROR: {exc}")
        return 1
    return 0


def cmd_list_cameras(cfg) -> int:
    import camera_discovery as cd
    devs = cd.enumerate_devices()
    print("Cameras (no camera is opened by this command):")
    print(cd.listing(devs))
    try:
        idx, dev = cd.resolve_camera_index(cfg.camera_backend)
        print(f"\nCAMERA_INDEX=-1 (auto) would use: '{dev.name}' -> /dev/video{idx}")
    except cd.CameraSetupError as exc:
        print(f"\nCAMERA_INDEX=-1 (auto) would FAIL (it never guesses): {exc}")
    print(f"Configured CAMERA_INDEX = {cfg.camera_index}, CAMERA_BACKEND = {cfg.camera_backend}")
    return 0


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def cmd_selftest(cfg) -> int:
    """Bundled held-out webcam frames; the expected detections were produced by the CURRENT PC app (CUDA FP16 RF-DETR, colour-resolved).
    PASS = every PC detection at >= CONFIDENCE_THRESHOLD is found here (same class, IoU >= 0.5) and nothing extra is reported, allowing only
    for detections whose PC confidence lies within the reference's tolerance of the threshold (FP16 vs FP32 rounding can move those across)."""
    import numpy as np
    from diagnostics import rss_mb, system_line
    eng = _engine(cfg)
    frames = _selftest_frames()
    with open(os.path.join(SELFTEST_DIR, "reference.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    tol = float(meta.get("threshold_tolerance", 0.03))
    thr = cfg.confidence_threshold
    eng.warmup(frames[0]["image"].shape[:2], cfg.warmup_iterations)
    print(f"Selftest: {len(frames)} held-out webcam frames, reference = {meta['reference']}")
    print(f"System: {system_line()}")
    ok_all, worst_dc, times = True, 0.0, []
    for f in frames:
        d, tm = eng.infer(f["image"])
        times.append(tm)
        mine = [[*map(float, d.xyxy[i]), float(d.conf[i]), int(d.cls[i])] for i in range(len(d)) if d.conf[i] >= thr]
        ref = [r for r in f["detections"] if r[4] >= thr - tol]
        used, problems = set(), []
        for r in ref:
            best, bj = 0.0, -1
            for j, m in enumerate(mine):
                if j not in used and m[5] == r[5] and _iou(r, m) > best:
                    best, bj = _iou(r, m), j
            if bj >= 0 and best >= 0.5:
                used.add(bj)
                worst_dc = max(worst_dc, abs(mine[bj][4] - r[4]))
            elif r[4] >= thr + tol:
                problems.append(f"missed {eng.names.get(r[5], r[5])} {r[4]:.3f}")
        for j, m in enumerate(mine):
            if j not in used and m[4] >= thr + tol:
                problems.append(f"extra {eng.names.get(m[5], m[5])} {m[4]:.3f}")
        ok_all &= not problems
        got = ", ".join(f"{eng.names.get(m[5], m[5])} {m[4]:.3f}" for m in mine) or "nothing"
        exp = ", ".join(f"{eng.names.get(r[5], r[5])} {r[4]:.3f}" for r in f["detections"] if r[4] >= thr) or "nothing"
        print(f"  {'OK  ' if not problems else 'FAIL'} {f['file']:34s} PC: {exp:28s} Pi: {got:28s} {tm.total_ms:7.0f} ms  {'; '.join(problems)}")
    tot = np.array([t.total_ms for t in times])
    net = np.array([t.infer_ms for t in times])
    print(f"Largest confidence difference vs the PC on matched detections: {worst_dc:.4f}")
    print(f"Inference (this machine): total {tot.mean():.0f} ms mean (network {net.mean():.0f} ms) -> {1000.0 / tot.mean():.2f} FPS ceiling; "
          + (f"RSS {rss_mb():.0f} MB" if rss_mb() else "RSS n/a"))
    print("SELFTEST PASSED" if ok_all else "SELFTEST FAILED")
    eng.close()
    return 0 if ok_all else 4


def cmd_benchmark(cfg, args) -> int:
    """1) inference ceiling on the bundled frames (no camera), 2) the full live pipeline, headless, for --bench-seconds. All numbers measured."""
    import numpy as np
    from diagnostics import cpu_temp_c, rss_mb, system_line, throttled
    res: Dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "system_start": system_line(), "config": cfg.to_dict()}
    print(f"System: {res['system_start']}")
    t0 = time.perf_counter()
    eng = _engine(cfg)
    res["model_load_s"] = time.perf_counter() - t0
    frames = [f["image"] for f in _selftest_frames()]
    eng.warmup(frames[0].shape[:2], cfg.warmup_iterations)
    n = max(20, 2 * len(frames))
    tms = [eng.infer(frames[i % len(frames)])[1] for i in range(n)]
    tot = np.array([t.total_ms for t in tms])
    res["ceiling"] = {k: {"mean": float(np.mean(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
                      for k, v in (("total_ms", tot), ("preprocess_ms", [t.preprocess_ms for t in tms]), ("network_ms", [t.infer_ms for t in tms]),
                                   ("postprocess_ms", [t.postprocess_ms for t in tms]))}
    res["ceiling"]["fps"] = 1000.0 / float(np.mean(tot))
    res["rss_mb_after_ceiling"] = rss_mb()
    c = res["ceiling"]
    print(f"[1] inference only, {n} runs on {frames[0].shape[1]}x{frames[0].shape[0]} frames ({eng.info()['backend']}, {eng.meta.get('precision')}):")
    print(f"    total {c['total_ms']['mean']:.0f} ms mean / {c['total_ms']['p95']:.0f} p95  (pre {c['preprocess_ms']['mean']:.1f}, network {c['network_ms']['mean']:.0f}, "
          f"post {c['postprocess_ms']['mean']:.1f})  ->  {c['fps']:.2f} FPS ceiling;  RSS {res['rss_mb_after_ceiling'] or 0:.0f} MB")
    if args.bench_seconds > 0:
        import threading
        from pipeline import FatalError, Pipeline, RunOptions
        pipe = Pipeline(cfg, RunOptions(source=args.source, display=False, engine=eng))
        try:
            pipe.setup()
        except FatalError as exc:
            print(f"[2] live pipeline skipped: {exc}")
            pipe.shutdown()
        else:
            print(f"[2] live pipeline, headless, {args.bench_seconds:.0f} s: {pipe.camera.source.describe() if pipe.camera else '-'}")
            threading.Timer(args.bench_seconds, lambda: pipe.request_stop("benchmark time elapsed")).start()
            temp0, t_run0 = cpu_temp_c(), time.perf_counter()
            pipe.run()
            st = pipe.stats
            fs = st.fps_stats()
            res["live"] = {"seconds": args.bench_seconds, "source": pipe.camera.source.describe() if pipe.camera else "-", "frames": st.processed,
                           "pipeline_fps_avg": fs["avg"], "pipeline_fps_low1": fs["low1"], "camera_fps": pipe.camera.frames / max(time.perf_counter() - t_run0, 1e-6) if pipe.camera else 0.0,
                           "skipped_camera_frames": st.skipped_frames, "infer_ms_mean": st.ms["infer_total"].mean, "network_ms_mean": st.ms["inference"].mean,
                           "e2e_ms_mean": st.ms["e2e"].mean, "e2e_ms_p95": st.ms["e2e"].percentile(95), "tracking_ms_mean": st.ms["tracking"].mean,
                           "temp_c_start": temp0, "temp_c_end": cpu_temp_c(), "throttled": throttled(), "rss_mb": rss_mb()}
            L = res["live"]
            print(f"    MEASURED pipeline {L['pipeline_fps_avg']:.2f} FPS avg ({L['pipeline_fps_low1']:.2f} 1%-low), camera {L['camera_fps']:.1f} FPS, "
                  f"{L['frames']} frames processed, {L['skipped_camera_frames']} camera frames skipped (newest-frame policy)")
            print(f"    latency: inference {L['infer_ms_mean']:.0f} ms, capture->result {L['e2e_ms_mean']:.0f} ms mean / {L['e2e_ms_p95']:.0f} p95; "
                  f"CPU {L['temp_c_start'] or 0:.0f} -> {L['temp_c_end'] or 0:.0f} C, throttled={L['throttled']}, RSS {L['rss_mb'] or 0:.0f} MB")
    out = resolve_path("output")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved", path)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        overrides = dict(parse_override(s) for s in args.set)
        cfg = load_config(args.config, overrides)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1
    tool = args.check or args.list_cameras or args.selftest
    level = "DEBUG" if args.debug else cfg.log_level
    setup_logging(level if not tool else "WARNING", cfg.log_dir, to_file=not tool)

    if args.list_cameras:
        return cmd_list_cameras(cfg)
    if args.check:
        return cmd_check(cfg)
    if args.selftest:
        return cmd_selftest(cfg)
    if args.benchmark:
        return cmd_benchmark(cfg, args)

    # ------------------------------------------------------------------ normal run
    import dataclasses
    from pipeline import EXIT_SETUP, FatalError, Pipeline, RunOptions
    from detr_inference import InferenceError
    if args.debug:
        cfg = dataclasses.replace(cfg, debug_enabled=True)
    opts = RunOptions(source=args.source, display=False if args.no_display else None, paced=not args.unpaced)
    pipe = Pipeline(cfg, opts)
    try:
        pipe.setup()
    except FatalError as exc:
        log.critical("%s", exc)
        pipe.shutdown()
        return exc.code
    except InferenceError as exc:
        log.critical("%s", exc)
        pipe.shutdown()
        return EXIT_SETUP
    except Exception as exc:
        log.exception("setup failed: %s", exc)
        pipe.shutdown()
        return EXIT_SETUP
    from diagnostics import startup_report
    print(startup_report(cfg, pipe.engine, {
        "Source": pipe.camera.source.describe() if pipe.camera else "-",
        "Detector": f"RF-DETR (acquire {cfg.confidence_threshold:.2f} / retain {cfg.retain_confidence_threshold:.2f})",
        "Tracker": cfg.tracker_type, "Path prediction": str(cfg.path_prediction),
        "Display": "window" if pipe.show else "headless"}))
    if args.duration > 0:
        import threading
        threading.Timer(args.duration, lambda: pipe.request_stop(f"--duration {args.duration:g}s elapsed")).start()
    return pipe.run()


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
