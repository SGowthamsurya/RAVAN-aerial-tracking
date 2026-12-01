"""Package a trained RF-DETR checkpoint as the deployable Model B: models/model_b/ravan_model_b.pth + ravan_model_b.provenance.json.
Nothing is converted or modified (a plain copy; the training run keeps its own copy). Lives OUTSIDE models/ravan_custom/ because the app refuses a Model B inside Model A's folder.

    python scripts/model_b/package_model_b.py --run rfdetr_final_deploy [--eval docs/model_b/data/final_*.json]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="checkpoint_best_total.pth")
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    run = os.path.join(ROOT, "models", "ravan_custom", "model_b", "training", a.run)
    src = os.path.join(run, a.ckpt)
    if not os.path.isfile(src):
        print("missing", src)
        return 1
    dst_dir = os.path.join(ROOT, "models", "model_b")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "ravan_model_b.pth")
    shutil.copyfile(src, dst)
    tc = json.load(open(os.path.join(run, "training_config.json"), encoding="utf-8")) if os.path.isfile(os.path.join(run, "training_config.json")) else {}
    import importlib.metadata as md
    prov = {"model": "RAVAN Model B", "architecture": "RF-DETR (DINOv2 windowed backbone + deformable decoder, NMS-free)", "file": "ravan_model_b.pth", "sha256": sha(dst), "bytes": os.path.getsize(dst),
            "source_checkpoint": src, "source_sha256": sha(src), "classes": {"0": "Foe", "1": "Friendly"}, "trained_with": {"rfdetr": md.version("rfdetr"), "torch": md.version("torch")},
            "training_config": tc, "dataset": "datasets/ravan_model_b_v2 (see docs/model_b/DATASET_AUDIT.md)", "evaluation_files": a.eval, "notes": a.notes,
            "packaged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_a_untouched": "models/ravan_custom/ravan_model.pt SHA-256 12a63ddd518711f3adc70cde7fb715b1ebdb24ae5037fbfd585ebf4cc738acff"}
    json.dump(prov, open(os.path.join(dst_dir, "ravan_model_b.provenance.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("packaged", dst, round(prov["bytes"] / 2**20, 1), "MB  sha256", prov["sha256"][:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
