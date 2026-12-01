# Which model does RAVAN use, and how do we know?

**`models/ravan_custom/ravan_model.pt`** (MODEL A; it lived at `models/ravan_model.pt` until the two-model layout was introduced, moved without
touching its bytes: SHA-256 checked before and after) is a byte-for-byte copy of `E:\RAVAN\yolo\my_model4.pt`
(SHA-256 `12a63ddd518711f3adc70cde7fb715b1ebdb24ae5037fbfd585ebf4cc738acff`).
It is the PyTorch checkpoint from which the NCNN export `yolo/my_model3_ncnn_model` (loaded by the original `RAVAN.py`) was made.

## The naming trap

| File the old code names | What it really is |
|---|---|
| `my_model3_ncnn_model` (`RAVAN.py:36`) | NCNN export of **`my_model4.pt`**. There is **no** `my_model3.pt` anywhere. |
| `yolo/my_model2.pt` / `my_model2_ncnn_model` | a *different* training run (25 Feb 2025). **Not** what `RAVAN.py` used. |

Picking `my_model2.pt` because of the similar name would have silently changed the model.

## Evidence (reproducible, read-only)

For every candidate `.pt` the Conv+BatchNorm-fused weights (87 convolution tensors) were compared tensor-by-tensor with the float32
data stored in `model.ncnn.bin`:

| Candidate checkpoint | `my_model3_ncnn_model` | `my_model2_ncnn_model` |
|---|---|---|
| `yolo/my_model4.pt` (= `Model/Yolo/my_model/my_model.pt` = `.../train/weights/best.pt`) | **87 / 87 tensors identical** | 0 / 87 |
| `yolo/my_model2.pt` (= `Model/Yolo/train/weights/best.pt`) | 0 / 87 | **87 / 87** |
| `Model/Yolo/train/weights/last.pt` | 0 / 87 | 0 / 87 |
| `Model/Yolo/my_model/train/weights/last.pt` | 0 / 87 | 0 / 87 |

The NCNN metadata agrees: exported 2025-02-24 22:31, four seconds before `my_model4.torchscript`.
`RAVAN.py` is whitespace-identical to `yolo/mpmpcexpo.py` (Nov 2025), which also loads `my_model3_ncnn_model`.

## Model facts (read from the checkpoint, not from comments)

* Classes: `{0: 'Foe', 1: 'Friendly'}`. (The unused `classNames = ["Friend", "Foe"]` in the old code had the order and the name wrong.)
* Architecture: YOLO11n detect, 2,582,542 parameters fused, 6.3 GFLOPs at 640. Ultralytics 8.3.78, trained from `yolo11n.pt`.
* Training: Google Colab, `/content/data.yaml`, 60 epochs, imgsz 640, 24 Feb 2025. Probable data: `Model/Yolo/d1.zip`
  (159 images, 149 Foe + 66 Friendly boxes).
* Final-epoch validation (from `Model/Yolo/my_model/train/results.csv`): precision 0.851, recall 0.741, mAP50 0.785, mAP50-95 0.511.
  This is a small dataset, so expect imperfect detections; this project does not retrain.

## Other model files in the workspace (not used)

`python main.py --discover-models` lists all of them. Notable ones:

* `yolo/my_model2.zip` contains an **April 2025** run (class names `{0: Foe, 1: Friend}`, 95 Foe-only images in `data.zip`). It is *not*
  the model the old system used; it would also break the `"Friendly"` comparison. It is left untouched.
* `yolo/yolo11n.pt`, `yolo/yolov8n.pt`: official COCO models (80 classes), irrelevant to RAVAN.

## Why not NCNN on the PC?

NCNN is a CPU/Vulkan runtime; PyTorch/CUDA cannot load it and it cannot be converted back to a PyTorch checkpoint. Because the original
`.pt` was found, no conversion was needed and **no weights were re-trained, re-exported or altered**. TensorRT/ONNX would be a possible
future optimisation (re-exported *from this same `.pt`*), see `docs/BENCHMARKS.md`.
