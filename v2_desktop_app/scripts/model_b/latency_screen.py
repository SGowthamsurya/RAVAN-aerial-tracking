"""Architecture latency screen: which Model B candidates are even worth training?

Latency does not depend on trained weights, so each architecture is built from its YAML with RANDOM weights (nc=2) and timed
exactly like the production path (inference.py): FP16 + channels_last + Conv/BN fusion + CUDA-graph replay, batch 1.
Nothing is downloaded and no RAVAN weights are loaded; Model A's .pt is never opened by this script
(its architecture is timed from the stock `yolo11n.yaml`, i.e. the same graph with random weights).

Reports the GPU forward time (CUDA events around graph replay), parameters and GFLOPs. Pre/post-processing (letterbox, NMS) is
measured separately by the end-to-end benchmark; here the point is to eliminate architectures that cannot be competitive.

    python scripts/model_b/latency_screen.py            # writes docs/model_b/data/latency_screen.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

CANDIDATES = [
    # (label, yaml, family note)
    ("YOLO11n  [= Model A architecture, random weights]", "yolo11n.yaml", "conv, anchor-free, DFL, NMS"),
    ("YOLO26n", "yolo26n.yaml", "conv, end-to-end (NMS-free), no DFL"),
    ("YOLO26n-P2 (extra stride-4 head)", "yolo26n-p2.yaml", "conv, small-object P2 head"),
    ("YOLO26s", "yolo26s.yaml", "conv, end-to-end"),
    ("YOLOv10n", "yolov10n.yaml", "conv, NMS-free (dual assignment)"),
    ("RT-DETR-ResNet50 (Ultralytics)", "rtdetr-resnet50.yaml", "hybrid encoder + transformer decoder"),
    ("RT-DETR-L (Ultralytics)", "rtdetr-l.yaml", "hybrid encoder + transformer decoder"),
]
SIZES = [(384, 640), (640, 640)]


def build(yaml_name: str):
    from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
    cls = RTDETRDetectionModel if yaml_name.startswith("rtdetr") else DetectionModel
    net = cls(yaml_name, nc=2, verbose=False)
    return net


def time_graph(net, h: int, w: int, iters: int = 400, warm: int = 60):
    import torch
    net = net.cuda().eval()
    try:
        net = net.fuse(verbose=False)
    except Exception:
        pass
    net = net.half().to(memory_format=torch.channels_last)
    x = torch.randn(1, 3, h, w, device="cuda", dtype=torch.half).contiguous(memory_format=torch.channels_last)

    def fwd():
        o = net(x)
        return o

    with torch.inference_mode():
        for _ in range(8):
            fwd()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fwd()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graphed = True
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fwd()
            run = g.replay
        except Exception:
            graphed = False
            run = fwd
        for _ in range(warm):
            run()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))
        # back-to-back throughput (no per-iteration sync): what the GPU sustains
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            run()
        torch.cuda.synchronize()
        thr = (time.perf_counter() - t0) / iters * 1000.0
    ts.sort()
    return dict(graph=graphed, mean_ms=statistics.fmean(ts), p50_ms=ts[len(ts) // 2], p99_ms=ts[int(len(ts) * 0.99) - 1],
                throughput_ms=thr, vram_mb=torch.cuda.max_memory_allocated() / 2**20)


def main() -> int:
    import torch
    from ultralytics.utils.torch_utils import get_flops
    if not torch.cuda.is_available():
        print("CUDA not available")
        return 1
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    rows = []
    for label, yml, note in CANDIDATES:
        try:
            net = build(yml)
        except Exception as exc:                        # an architecture that cannot even be built here is itself a result
            print(f"{label:55s} BUILD FAILED: {type(exc).__name__}: {str(exc)[:90]}")
            rows.append(dict(label=label, yaml=yml, error=str(exc)[:200]))
            continue
        params = sum(p.numel() for p in net.parameters())
        try:
            gf = get_flops(net, 640)
        except Exception:
            gf = float("nan")
        row = dict(label=label, yaml=yml, note=note, params_m=params / 1e6, gflops_640=gf, sizes={})
        for (h, w) in SIZES:
            torch.cuda.reset_peak_memory_stats()
            try:
                net_i = build(yml)
                r = time_graph(net_i, h, w)
            except Exception as exc:
                r = dict(error=f"{type(exc).__name__}: {str(exc)[:120]}")
            row["sizes"][f"{h}x{w}"] = r
            del_ok = "error" not in r
            print(f"{label:55s} {h}x{w}  params {params/1e6:5.2f}M  {gf:6.1f} GFLOPs  "
                  + (f"fwd p50 {r['p50_ms']:.2f} ms  p99 {r['p99_ms']:.2f}  thr {r['throughput_ms']:.2f} ms  graph={r['graph']}" if del_ok else r["error"]))
        rows.append(row)
        torch.cuda.empty_cache()
    out = os.path.join(ROOT, "docs", "model_b", "data")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "latency_screen.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, rows=rows), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
