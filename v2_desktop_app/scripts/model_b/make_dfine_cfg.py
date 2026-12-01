"""Write a D-FINE config for a v2 protocol export (small-data recipe).  The D-FINE repo is only READ except for the two generated files this script adds under
configs/dfine/custom/ (prefixed ravan_).

  python scripts/model_b/make_dfine_cfg.py --name dfine_n_few --size n --export few_foam__plain --epochs 60
then (isolated env, from the D-FINE folder):
  python train.py -c configs/dfine/custom/ravan_dfine_n_few.yml -t <pretrained>/dfine_n_coco.pth --use-amp --seed=0

Recipe deltas vs the official custom config (written for COCO-scale data, batch 128, 220 epochs): total batch 16, learning rates scaled by 16/128, augmentation-stop
and multi-scale-stop epochs placed 10 epochs before the end, EMA restart as in the official recipe.
"""
import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.join(ROOT, "models", "ravan_custom", "model_b", "architecture", "D-FINE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", choices=["n", "s", "m"], required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr-scale", type=float, default=1.0, help="extra multiplier on the batch-scaled learning rates")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cust = os.path.join(REPO, "configs", "dfine", "custom")
    base = yaml.safe_load(open(os.path.join(cust, f"dfine_hgnetv2_{a.size}_custom.yml"), encoding="utf-8"))
    coco = os.path.join(ROOT, "datasets", "ravan_model_b_v2", "export", a.export, "coco").replace("\\", "/")
    ds = {
        "task": "detection",
        "evaluator": {"type": "CocoEvaluator", "iou_types": ["bbox"]},
        "num_classes": 2,
        "remap_mscoco_category": False,
        "train_dataloader": {"type": "DataLoader", "dataset": {"type": "CocoDetection", "img_folder": f"{coco}/train", "ann_file": f"{coco}/train/_annotations.coco.json",
                                                              "return_masks": False, "transforms": {"type": "Compose", "ops": None}},
                             "shuffle": True, "num_workers": a.workers, "drop_last": True, "collate_fn": {"type": "BatchImageCollateFunction"}},
        "val_dataloader": {"type": "DataLoader", "dataset": {"type": "CocoDetection", "img_folder": f"{coco}/valid", "ann_file": f"{coco}/valid/_annotations.coco.json",
                                                            "return_masks": False, "transforms": {"type": "Compose", "ops": None}},
                           "shuffle": False, "num_workers": a.workers, "drop_last": False, "collate_fn": {"type": "BatchImageCollateFunction"}},
    }
    ds_name = f"ravan_dataset_{a.name}.yml"
    yaml.safe_dump(ds, open(os.path.join(REPO, "configs", "dataset", ds_name), "w", encoding="utf-8"), sort_keys=False)
    base["__include__"][0] = f"../../dataset/{ds_name}"
    base["output_dir"] = os.path.join(ROOT, "models", "ravan_custom", "model_b", "training", a.name).replace("\\", "/")
    base["epochs"] = a.epochs
    f = (a.batch / 128.0) * a.lr_scale
    opt = base["optimizer"]
    for grp in opt["params"]:
        if "lr" in grp:
            grp["lr"] = float(grp["lr"]) * f
    opt["lr"] = float(opt["lr"]) * f
    stop = max(1, a.epochs - 10)
    tdl = base.setdefault("train_dataloader", {})
    tdl["total_batch_size"] = a.batch
    tdl.setdefault("dataset", {}).setdefault("transforms", {}).setdefault("policy", {})["epoch"] = stop
    tdl.setdefault("collate_fn", {})["stop_epoch"] = stop
    base.setdefault("val_dataloader", {})["total_batch_size"] = 16
    out = os.path.join(cust, f"ravan_{a.name}.yml")
    yaml.safe_dump(base, open(out, "w", encoding="utf-8"), sort_keys=False)
    print("wrote", out, "| dataset cfg", ds_name, "| lr factor", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
