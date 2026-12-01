"""RAVAN PC - autonomous aerial threat detection / tracking (Windows + CUDA).

Camera -> PC -> CUDA YOLO -> tracker / controller -> USB serial -> Arduino -> servos

    python main.py --check                 environment report (CUDA, GPU, model, serial ports). Opens neither camera nor serial.
    python main.py --mock                  full pipeline on recorded images + a MOCK Arduino. No hardware is touched.
    python main.py --mock-serial           REAL camera, MOCK Arduino: test vision/tracking safely, servos cannot move
    python main.py                         real camera + real Arduino. Servos stay still until you press 'e'.
    python main.py --benchmark             measured FPS / latency report (files + mock Arduino, nothing can move)
    python main.py --discover-models       find and identify model files (never picks one silently)
    python main.py --serial-ping           measure USB-serial round trip with PING packets only (cannot move servos)
    python main.py --probe-camera          measure what FPS your camera really delivers (opens the camera)

Keys in the window:  e = enable/disable servo motion   h = return to centre   r = reset tracker   d = debug overlay
                     a / x = arm / disarm trigger   f = fire (manual mode)   p = snapshot   q or Esc = quit
"""
from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "False")              # never let Ultralytics pip-install things silently
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import argparse
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import List, Optional

from config import ConfigError, PROJECT_ROOT, load_config, parse_override, resolve_path

log = logging.getLogger("ravan")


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


def _utf8_console() -> None:
    """The HUD vocabulary (arrows, degree signs) must never crash a Windows cp1252 console or a redirected log."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="configuration file (default: config/ravan.toml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting, e.g. --set KP_X=2.0 (repeatable)")
    run = p.add_argument_group("run options")
    run.add_argument("--mock", action="store_true", help="recorded images + mock Arduino (nothing real is touched)")
    run.add_argument("--mock-serial", action="store_true", help="mock Arduino (real or file camera)")
    run.add_argument("--no-serial", "--dry-run", dest="no_serial", action="store_true", help="vision only: never open a serial port")
    run.add_argument("--source", help="'camera' (default), a video file, an image folder or one image")
    run.add_argument("--no-display", action="store_true", help="headless")
    run.add_argument("--debug", action="store_true", help="debug overlay + DEBUG logging")
    run.add_argument("--record", action="store_true", help="record every processed frame to output/video_<stamp>.mp4 (+ frame index; implies --trace)")
    run.add_argument("--trace", action="store_true", help="write a per-frame CSV to output/")
    run.add_argument("--model", choices=["a", "b", "A", "B"], help="detector for this run: A = YOLO Model A, B = RAVAN RF-DETR Model B "
                     "(needs .venv_train). Default: DETECTOR in the config")
    run.add_argument("--classic-ui", action="store_true", help="use the old OpenCV windows instead of the RAVAN desktop HUD")
    run.add_argument("--no-browser", action="store_true", help="serve the HUD but do not open the desktop window")
    run.add_argument("--quick-start", action="store_true", help="skip the verified power-up sequence (sequential set-up, no servo self-test)")
    run.add_argument("--tilt-only", action="store_true", help="track up/down only: X is held at SERVO_X_CENTER (same as --set SERVO_X_ENABLED=false)")
    run.add_argument("--enable-motion", action="store_true", help="start with servo motion already enabled (default: press 'e')")
    run.add_argument("--unpaced", action="store_true", help="do not pace file sources like a camera")
    run.add_argument("--duration", type=float, default=0.0, help="stop automatically after N seconds (0 = run until quit)")
    tools = p.add_argument_group("tools")
    tools.add_argument("--check", action="store_true", help="environment report; opens neither the camera nor the serial port")
    tools.add_argument("--benchmark", action="store_true", help="measured performance report")
    tools.add_argument("--bench-seconds", type=float, default=15.0, help="seconds per benchmark scenario")
    tools.add_argument("--bench-fps", type=float, default=30.0, help="camera-like pacing for the second scenario")
    tools.add_argument("--discover-models", action="store_true", help="list and identify model files")
    tools.add_argument("--search", action="append", default=[], metavar="DIR", help="extra directory for --discover-models (repeatable)")
    tools.add_argument("--adopt-model", metavar="FILE", help="copy FILE to models/ravan_custom/ravan_model.pt (never overwrites)")
    tools.add_argument("--force-adopt", action="store_true", help="allow --adopt-model to overwrite")
    tools.add_argument("--list-ports", action="store_true", help="list serial ports")
    tools.add_argument("--serial-ping", action="store_true", help="USB-serial round-trip test, PING only (cannot move servos)")
    tools.add_argument("--port", help="serial port for --serial-ping (default: SERIAL_PORT)")
    tools.add_argument("--probe-camera", action="store_true", help="measure the camera's real FPS for several backends/formats")
    tools.add_argument("--list-cameras", action="store_true", help="list cameras (integrated / external / virtual) and which one CAMERA_INDEX=-1 selects; opens nothing")
    return p


def cmd_check(cfg) -> int:
    from diagnostics import startup_report
    from hardware import format_survey, survey
    from inference import CudaUnavailableError, GPUInference
    print(format_survey(survey()) + "\n")
    try:
        engine = GPUInference(cfg)
        engine.warmup((cfg.camera_height, cfg.camera_width), iterations=3)
        print(startup_report(cfg, engine, {"Config": os.path.join(PROJECT_ROOT, "config", "ravan.toml")}))
        engine.close()
    except CudaUnavailableError as exc:
        print(startup_report(cfg))
        print(f"\nERROR: {exc}")
        return 1
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1
    try:
        from servo_controller import list_serial_ports
        ports = list_serial_ports()
        print("Serial ports:", "; ".join(f"{d} ({desc})" for d, desc, *_ in ports) or "none found")
    except Exception as exc:
        print("Serial ports: cannot list:", exc)
    return 0


def cmd_discover(args) -> int:
    import model_discovery as md
    cands = md.discover_models(extra_roots=args.search)
    print(f"Searched: {', '.join(md.default_search_roots() + list(args.search))}")
    print(md.format_report(cands))
    print("\nNothing was copied or changed. To use a candidate: python main.py --adopt-model <file>")
    return 0


def cmd_ping(cfg, args) -> int:
    from servo_controller import SerialSetupError, ping_test
    try:
        r = ping_test(cfg, args.port)
    except (SerialSetupError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 5
    print(f"port {r['port']}  firmware {r['firmware']}  pings {r['sent']}  lost {r['lost']}")
    print(f"round trip ms: min {r['min_ms']:.2f}  mean {r['mean_ms']:.2f}  p50 {r['p50_ms']:.2f}  p95 {r['p95_ms']:.2f}  "
          f"p99 {r['p99_ms']:.2f}  max {r['max_ms']:.2f}   (no motion packets were sent)")
    return 0


def cmd_list_cameras(cfg) -> int:
    import camera_discovery as cd
    try:
        devs = cd.enumerate_devices()
    except cd.CameraSetupError as exc:
        print(f"ERROR: {exc}")
        return 6
    print("Cameras (no camera is opened by this command):")
    print(cd.listing(devs))
    try:
        idx, dev = cd.resolve_camera_index(cfg.camera_backend, cfg.camera_auto)
        print(f"\nCAMERA_INDEX=-1 (auto) would use: '{dev.name}' -> OpenCV index {idx} with backend '{cfg.camera_backend}'")
    except cd.CameraSetupError as exc:
        print(f"\nCAMERA_INDEX=-1 (auto) would FAIL (it never guesses): {exc}")
    print(f"Configured CAMERA_INDEX = {cfg.camera_index}")
    return 0


def cmd_probe_camera(cfg) -> int:
    from camera import CameraError, CvCameraSource
    import dataclasses
    print("Opening the camera for ~3 s per mode (this DOES turn the camera on). Results are what the driver actually delivers:")
    for backend in ("dshow", "msmf"):
        for fourcc in ("MJPG", "YUY2", ""):
            c = dataclasses.replace(cfg, camera_backend=backend, camera_fourcc=fourcc)
            src = CvCameraSource(c)
            try:
                src.open()
            except CameraError as exc:
                print(f"  {backend:5s} {fourcc or 'default':8s}: {exc}")
                continue
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < 3.0:
                if src.read() is not None:
                    n += 1
            dt = time.perf_counter() - t0
            print(f"  {backend:5s} {fourcc or 'default':8s}: {src.width}x{src.height}  {n / dt:5.1f} FPS measured (driver reports {src.fps:.0f}, fourcc {src.fourcc})")
            src.close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        overrides = dict(parse_override(s) for s in args.set)
        cfg = load_config(args.config, overrides)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1
    level = "DEBUG" if args.debug else cfg.log_level
    setup_logging(level, cfg.log_dir, to_file=not (args.check or args.discover_models or args.list_ports))

    if args.discover_models:
        return cmd_discover(args)
    if args.adopt_model:
        import model_discovery as md
        try:
            print("copied to", md.adopt_model(args.adopt_model, force=args.force_adopt))
            return 0
        except md.ModelNotFoundError as exc:
            print(f"ERROR: {exc}")
            return 1
    if args.list_ports:
        from servo_controller import list_serial_ports
        for d, desc, _vid, hw in list_serial_ports():
            print(f"{d:8s} {desc}  {hw}")
        return 0
    if args.check:
        return cmd_check(cfg)
    if args.serial_ping:
        return cmd_ping(cfg, args)
    if args.list_cameras:
        return cmd_list_cameras(cfg)
    if args.probe_camera:
        return cmd_probe_camera(cfg)
    if args.benchmark:
        from benchmark import run_benchmark
        from inference import CudaUnavailableError, InferenceError
        try:
            src = args.source
            run_benchmark(cfg, duration=args.bench_seconds, source=src, paced_fps=args.bench_fps)
            return 0
        except (CudaUnavailableError, InferenceError, RuntimeError) as exc:
            print(f"ERROR: {exc}")
            return 1

    # ------------------------------------------------------------------ normal run
    import dataclasses
    from pipeline import EXIT_SETUP, FatalError, Pipeline, RunOptions
    from inference import CudaUnavailableError, InferenceError

    serial_mode = "mock" if (args.mock or args.mock_serial) else ("none" if args.no_serial else "real")
    source = args.source
    if args.mock and source is None:
        source = os.path.join(os.path.dirname(PROJECT_ROOT), "Model", "Yolo", "Imag")
    if args.debug:
        cfg = dataclasses.replace(cfg, debug_enabled=True)
    if args.model:
        cfg = dataclasses.replace(cfg, detector=args.model.upper())
    if args.tilt_only:
        cfg = dataclasses.replace(cfg, servo_x_enabled=False)
    if not args.classic_ui and not args.no_display:
        cfg = dataclasses.replace(cfg, web_ui=True, web_ui_open=not args.no_browser)
    opts = RunOptions(source=source, serial=serial_mode, display=False if args.no_display else None, paced=not args.unpaced,
                      trace=True if args.trace else None, motion_at_start=True if args.enable_motion else None, record=args.record)
    if serial_mode == "real":
        log.warning("REAL Arduino mode. Opening the serial port resets the Arduino, which moves the servos to the neutral pose. "
                    "Servo motion from tracking stays OFF until you press 'e'.")
    pipe = Pipeline(cfg, opts)
    from startup import StartupAborted
    try:
        if cfg.web_ui and cfg.startup_sequence and not args.quick_start:
            pipe.setup_staged()
        else:
            pipe.setup()
    except StartupAborted as exc:
        log.warning("start-up ended: %s", exc)
        pipe.exit_reason = str(exc)
        pipe.shutdown()
        return exc.code
    except FatalError as exc:
        log.critical("%s", exc)
        pipe.shutdown()
        return exc.code
    except (CudaUnavailableError, InferenceError) as exc:
        log.critical("%s", exc)
        pipe.shutdown()
        return EXIT_SETUP
    except Exception as exc:
        log.exception("setup failed: %s", exc)
        pipe.shutdown()
        return EXIT_SETUP
    from diagnostics import startup_report
    print(startup_report(cfg, pipe.engine, {
        "Source": pipe.camera.source.describe() if pipe.camera else "-", "Serial": pipe.opts.serial,
        "Detector": f"Model {pipe.cfg.detector} (acquire {pipe.cfg.confidence_threshold:.2f} / retain {pipe.cfg.retain_confidence_threshold:.2f})",
        "Axes": "X + tilt" if cfg.servo_x_enabled else "TILT ONLY (X held at centre)",
        "Tracker": cfg.tracker_type, "Motion at start": str(pipe._want_motion)}))
    if args.duration > 0:
        import threading
        threading.Timer(args.duration, lambda: pipe.request_stop(f"--duration {args.duration:g}s elapsed")).start()
    return pipe.run()


if __name__ == "__main__":
    _utf8_console()
    from winutil import high_resolution_timer
    with high_resolution_timer():
        code = main()
    sys.exit(code)
