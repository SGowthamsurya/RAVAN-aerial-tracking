"""Does RF-DETR run on this GPU, and what does its forward pass cost?  (random weights are NOT used: the official COCO checkpoints are loaded.)

Run from models/ravan_custom/model_b/pretrained so the checkpoints land there.  Idle-GPU check first (a busy GPU invalidates every number).
Timing = GPU forward only, FP16, batch 1, square input at the model's resolution, CUDA-graph replay when capture works (same method as the
Model A latency in docs/BENCHMARKS.md); NO pre/post-processing here.
"""
from __future__ import annotations

import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def time_forward(net, res: int, iters: int = 300):
    import torch
    x = torch.randn(1, 3, res, res, device="cuda", dtype=torch.half)

    def fwd():
        return net(x)

    with torch.inference_mode():
        for _ in range(10):
            fwd()
        torch.cuda.synchronize()
        graphed = True
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    fwd()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fwd()
            run = g.replay
        except Exception as exc:
            graphed, run = False, fwd
            print("   (CUDA graph capture failed, eager timing:", type(exc).__name__, str(exc)[:80], ")")
        for _ in range(40):
            run()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); run(); b.record(); b.synchronize()
            ts.append(a.elapsed_time(b))
    ts.sort()
    return graphed, statistics.fmean(ts), ts[len(ts) // 2], ts[int(len(ts) * 0.99) - 1]


def main() -> int:
    import torch
    from ravan_bench import gpu_idle_check
    print("GPU idle check:", gpu_idle_check())
    from rfdetr import RFDETRNano, RFDETRSmall
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    for cls in (RFDETRNano, RFDETRSmall):
        t0 = time.perf_counter()
        m = cls()                                                  # downloads the official COCO checkpoint on first use
        load_s = time.perf_counter() - t0
        import copy
        res = m.model.resolution
        base = m.model.model
        n_params = sum(p.numel() for p in base.parameters())
        eager = copy.deepcopy(base).cuda().eval().half()
        g0, mean0, p50_0, p99_0 = time_forward(eager, res)
        exp = copy.deepcopy(base).eval()
        exp.export()                                                # static, capture-safe forward (what ONNX/TensorRT export uses)
        exp = exp.cuda().half()
        tr = getattr(exp, "transformer", None)
        if tr is not None and hasattr(tr, "enable_cuda_graph_capture"):
            tr.enable_cuda_graph_capture()                          # the library's own switch: caches the constant spatial-shape tensors
        g1, mean1, p50_1, p99_1 = time_forward(exp, res)
        print(f"{cls.__name__:14s} res {res}x{res}  params {n_params / 1e6:5.1f} M  load {load_s:5.1f} s")
        print(f"   eager      forward fp16 mean {mean0:6.2f} ms  p50 {p50_0:6.2f}  p99 {p99_0:6.2f}  cuda-graph={g0}")
        print(f"   export()   forward fp16 mean {mean1:6.2f} ms  p50 {p50_1:6.2f}  p99 {p99_1:6.2f}  cuda-graph={g1}   VRAM peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        net = exp
        del m, net
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
