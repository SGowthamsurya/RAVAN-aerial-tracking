"""Fine-tune RF-DETR (Nano / Small) on a v2 protocol export.  Run with the ISOLATED env:  .venv_train\\Scripts\\python scripts/model_b/train_rfdetr.py ...

COCO weights are only the initialisation; the output is a RAVAN-trained checkpoint (class head re-initialised for Foe / Friendly).
Outputs go to models/ravan_custom/model_b/training/<name>/ ; Model A is never touched.

    python scripts/model_b/train_rfdetr.py --name rfdetr_s_few --size small --export few_foam__plain --epochs 40
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", choices=["nano", "small", "medium"], required=True)
    ap.add_argument("--export", default="", help="folder under datasets/ravan_model_b_v2/export (uses its coco/ subfolder)")
    ap.add_argument("--data-dir", default="", help="explicit COCO dataset folder (train/ valid/ with _annotations.coco.json), e.g. datasets/ravan_video/export/<name>/coco")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-encoder", type=float, default=1.5e-4)
    ap.add_argument("--resolution", type=int, default=0, help="0 = the model's default (nano 384, small 512, medium 576); must be a multiple of the patch*window size")
    ap.add_argument("--no-multi-scale", action="store_true")
    ap.add_argument("--patience", type=int, default=12, help="early stopping patience in epochs on validation mAP (0 = off)")
    ap.add_argument("--aug", choices=["default", "small_blur"], default="default",
                    help="default = the library's flip-only augmentation; small_blur = zoom-out (Affine scale 0.3-1.0, so rockets get SMALL) + MotionBlur + mild photometric")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    from ravan_bench import gpu_idle_check
    print("GPU idle check:", gpu_idle_check(min_free_mb=5000.0))
    import torch
    torch.manual_seed(a.seed)
    from rfdetr import RFDETRMedium, RFDETRNano, RFDETRSmall
    cls = {"nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium}[a.size]
    kw = {}
    if a.resolution:
        kw["resolution"] = a.resolution
    model = cls(**kw)
    out = os.path.join(ROOT, "models", "ravan_custom", "model_b", "training", a.name)
    os.makedirs(out, exist_ok=True)
    if not (a.export or a.data_dir):
        ap.error("give --export or --data-dir")
    data = os.path.abspath(a.data_dir) if a.data_dir else os.path.join(ROOT, "datasets", "ravan_model_b_v2", "export", a.export, "coco")
    t0 = time.perf_counter()
    aug = {"HorizontalFlip": {"p": 0.5},
           "Affine": {"scale": (0.3, 1.0), "translate_percent": (-0.1, 0.1), "p": 0.5},
           "MotionBlur": {"blur_limit": (7, 25), "p": 0.25},
           "RandomBrightnessContrast": {"brightness_limit": 0.15, "contrast_limit": 0.15, "p": 0.3}} if a.aug == "small_blur" else None
    extra = {"aug_config": aug} if aug is not None else {}
    model.train(**extra, dataset_dir=data, output_dir=out, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.accum, lr=a.lr, lr_encoder=a.lr_encoder,
                use_ema=True, early_stopping=a.patience > 0, early_stopping_patience=max(a.patience, 1), multi_scale=not a.no_multi_scale,
                num_workers=a.workers, tensorboard=False, class_names=["Foe", "Friendly"], progress_bar="tqdm", checkpoint_interval=100000)
    for f in os.listdir(out):                                         # ~500 MB resume files per run: only the best weights are kept (disk is limited)
        if f.endswith(".ckpt") or f in ("checkpoint_best_ema.pth", "last_ema.pth"):          # keep only checkpoint_best_total.pth (the one the harness/app load)
            try:
                os.remove(os.path.join(out, f))
            except OSError:
                pass
    print(f"DONE {a.name} in {time.perf_counter() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
