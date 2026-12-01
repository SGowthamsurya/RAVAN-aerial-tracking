"""PC-SIDE TOOL (not needed on the Raspberry Pi): export RAVAN Model B (RF-DETR) to the ONNX file the Pi runs.

The ONNX file is written by rfdetr's OWN exporter from the SAME checkpoint the PC app loads (models/model_b/ravan_model_b.pth),
FP32, static 1x3xRxR input. Nothing is retrained or changed. A metadata JSON is written next to it (classes, input size, mean/std,
num_select, SHA-256 of the source checkpoint and of the ONNX file) so the Pi engine never hard-codes any of it.

    E:\\RAVAN\\RAVAN_PC\\.venv_train\\Scripts\\python.exe tools\\export_onnx.py                      # FP32 @ 512 (the deployed file)
    E:\\RAVAN\\RAVAN_PC\\.venv_train\\Scripts\\python.exe tools\\export_onnx.py --res 384 --out ...  # other sizes, for evaluation only
    ... --int8   additionally writes a dynamic-INT8 copy (MatMul weights INT8), for evaluation

Needs the `rfdetr`, `onnx` and `onnxruntime` packages (.venv_train).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CKPT = os.path.join(os.path.dirname(ROOT), "RAVAN_App", "models", "model_b", "ravan_model_b.pth")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--res", type=int, default=0, help="square input size (multiple of 32); 0 = the trained resolution")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "ravan_model_b.onnx"))
    ap.add_argument("--int8", action="store_true", help="also write <out>_int8.onnx (dynamic quantization, evaluation only)")
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")                  # export on the CPU in FP32: nothing GPU-specific ends up in the graph
    from rfdetr import RFDETR
    m = RFDETR.from_checkpoint(a.checkpoint)
    res = a.res or int(m.model.resolution)
    if res % 32:
        print("ERROR: --res must be a multiple of 32 (patch 16 x 2 windows)")
        return 1
    names = list(getattr(m, "class_names", None) or ["Foe", "Friendly"])
    tmp = tempfile.mkdtemp(prefix="rfdetr_export_")
    t0 = time.time()
    try:
        p = m.export(output_dir=tmp, opset_version=17, shape=(res, res), batch_size=1, verbose=False)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        shutil.move(str(p), a.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta = {
        "model": "RAVAN Model B (RF-DETR Small, DINOv2 windowed backbone + deformable decoder, NMS-free)",
        "source_checkpoint": os.path.basename(a.checkpoint),
        "source_sha256": sha256(a.checkpoint),
        "onnx_sha256": sha256(a.out),
        "precision": "fp32",
        "resolution": res,
        "trained_resolution": int(m.model.resolution),
        "classes": {str(i): str(n) for i, n in enumerate(names)},
        "means": [float(v) for v in m.means],
        "stds": [float(v) for v in m.stds],
        "num_select": int(getattr(m.model_config, "num_select", 300)),
        "inputs": {"input": [1, 3, res, res]},
        "outputs": {"dets": "normalised cxcywh boxes (1,Q,4)", "labels": "class logits (1,Q,num_classes+1)"},
        "exported_with": {"rfdetr": version("rfdetr"), "torch": version("torch"), "onnx": version("onnx"), "opset": 17},
    }
    meta_path = os.path.splitext(a.out)[0] + ".json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**20:.1f} MiB, {time.time() - t0:.1f} s) and {meta_path}")
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = os.path.splitext(a.out)[0] + "_int8.onnx"
        quantize_dynamic(a.out, q, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        qm = dict(meta, precision="int8-dynamic (MatMul weights INT8, activations quantised per run)", onnx_sha256=sha256(q))
        with open(os.path.splitext(q)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump(qm, fh, indent=1)
        print(f"wrote {q} ({os.path.getsize(q) / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
