"""A/B test of Windows scheduling profiles for the RAVAN vision pipeline (mock camera + mock Arduino; no camera, serial or servo is touched).

Each variant runs in its OWN process (fresh engine, fresh scheduler state), interleaved A B C A B C ... so slow drift of the machine
(thermals, other apps) hits every variant equally. Reports mean / min / max across repetitions; a variant is only worth adopting when it
beats the baseline by more than the run-to-run spread.

    python scripts/ab_profile.py --reps 3 --seconds 20
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VARIANTS = {
    "A baseline": {},
    "B above-normal + no EcoQoS": {"priority": True, "no_throttle": True},
    "C B + vision/capture pinned to P-cores": {"priority": True, "no_throttle": True, "pin": True},
    "D vision/capture pinned to P-cores only": {"pin": True},
}


def child(name: str, seconds: float) -> None:
    import dataclasses
    import winutil
    import config as C
    from benchmark import _measure, load_benchmark_frames
    from camera import ListSource
    from hardware import os_cpu_topology
    from inference import GPUInference

    v = VARIANTS[name]
    applied: dict = {}
    if v.get("priority"):
        applied["priority"] = winutil.set_priority(True)
    if v.get("no_throttle"):
        applied["no_throttle"] = winutil.set_power_throttling(False)
    if v.get("pin"):
        topo = os_cpu_topology()
        p = topo.performance_cpus
        if len(p) >= 2:
            winutil.set_thread_plan({"vision": [p[0]], "capture": [p[1]]})
            applied["pin"] = {"vision": p[0], "capture": p[1]}
        else:
            applied["pin"] = "no P-cores found"
    cfg = dataclasses.replace(C.load_config(None, {}), camera_width=1280, camera_height=720)
    with winutil.high_resolution_timer(1):
        eng = GPUInference(cfg)
        eng.warmup((cfg.camera_height, cfg.camera_width))
        frames = load_benchmark_frames(eng, cfg)
        out = {"variant": name, "applied": applied}
        for label, fps in (("paced30", 30.0), ("unthrottled", 0.0)):
            r = _measure(cfg, eng, lambda: ListSource(frames, fps=0, hold=40), label, seconds, fps, 3.0, "images")
            out[label] = {"fps_avg": r["fps"]["avg"], "fps_low1": r["fps"]["low1"], "e2e": r["ms"].get("e2e", {}), "infer": r["ms"].get("infer_total", {}),
                          "loop": r["ms"].get("loop", {}), "cpu_proc": r["cpu"]["proc_mean"]}
        eng.close()
    print("RESULT " + json.dumps(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--variants", default="", help="comma separated first letters, e.g. A,B (default all)")
    ap.add_argument("--child")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data", "ab_profile.json"))
    a = ap.parse_args()
    if a.child:
        child(a.child, a.seconds)
        return 0
    names = [n for n in VARIANTS if not a.variants or n[0] in a.variants.split(",")]
    runs: dict = {n: [] for n in names}
    for rep in range(a.reps):
        for n in names:
            t0 = time.time()
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", n, "--seconds", str(a.seconds)], capture_output=True, text=True, cwd=ROOT)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if not line:
                print(f"[rep {rep + 1}] {n}: FAILED\n{p.stderr[-800:]}")
                continue
            r = json.loads(line[7:])
            runs[n].append(r)
            u, p30 = r["unthrottled"], r["paced30"]
            print(f"[rep {rep + 1}] {n:42s} paced e2e mean {p30['e2e']['mean']:.2f} p99 {p30['e2e']['p99']:.2f} max {p30['e2e']['max']:.2f} ms | "
                  f"capacity {u['fps_avg']:.0f} FPS, e2e p50 {u['e2e']['p50']:.2f} p99 {u['e2e']['p99']:.2f} ms  ({time.time() - t0:.0f}s) applied={r['applied']}", flush=True)
    print("\nSummary over repetitions (min / mean / max):")
    for n, rs in runs.items():
        if not rs:
            continue
        def agg(sc: str, grp: str, key: str, rs: list = rs) -> str:
            vals = [r[sc][grp][key] for r in rs]
            return f"{min(vals):.2f}/{sum(vals) / len(vals):.2f}/{max(vals):.2f}"
        fps = [r["unthrottled"]["fps_avg"] for r in rs]
        print(f"  {n:42s} paced e2e p99 {agg('paced30', 'e2e', 'p99')}  max {agg('paced30', 'e2e', 'max')} | capacity FPS {min(fps):.0f}/{sum(fps) / len(fps):.0f}/{max(fps):.0f}, "
              f"e2e p99 {agg('unthrottled', 'e2e', 'p99')}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"reps": a.reps, "seconds": a.seconds, "runs": runs}, f, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
