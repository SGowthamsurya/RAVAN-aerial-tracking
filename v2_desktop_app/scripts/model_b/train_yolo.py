"""Controlled Ultralytics fine-tune on a v2 protocol (a CONTROL arm: it separates "data/recipe" effects from "architecture" effects).
Never touches Model A: initial weights are the stock COCO YOLO11n copy; outputs go to models/ravan_custom/model_b/training/<name>/.
Offline: no downloads are attempted (YOLO_OFFLINE=1).

    python scripts/model_b/train_yolo.py --name yolo11n_few_plain --export few_foam__plain [--epochs 60] [--imgsz 640] [--weights models/fast_detector/yolo11n_coco.pt]
"""
import argparse
import os
import sys

os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "False"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--export", required=True, help="folder name under datasets/ravan_model_b_v2/export")
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "fast_detector", "yolo11n_coco.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="extra ultralytics args as k=v,k=v")
    a = ap.parse_args()
    from ultralytics import YOLO
    data = os.path.join(ROOT, "datasets", "ravan_model_b_v2", "export", a.export, "yolo", "yolo.yaml")
    kw = dict(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, workers=2, plots=False, project=os.path.join(ROOT, "models", "ravan_custom", "model_b", "training"),
              name=a.name, exist_ok=True, device=0, verbose=False, patience=100, deterministic=True)
    for kv in filter(None, a.extra.split(",")):
        k, v = kv.split("=")
        kw[k] = float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
    model = YOLO(a.weights)
    res = model.train(**kw)
    print("DONE", a.name, "best:", os.path.join(kw["project"], a.name, "weights", "best.pt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
