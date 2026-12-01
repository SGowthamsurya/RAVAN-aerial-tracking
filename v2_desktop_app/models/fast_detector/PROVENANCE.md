# MODEL B folder: the separate fast detector

Everything here is **independent of Model A** (`models/ravan_custom/`). Nothing in this folder is read, written or converted by any code path that touches
Model A, and the loader refuses a `FAST_MODEL_PATH` that points into `models/ravan_custom/`.

## What is in here today: GENERIC COCO detectors, NOT RAVAN-trained

| file | what it is | SHA-256 | notes |
|---|---|---|---|
| `yolo11n_coco.pt` | **byte-for-byte copy** of `E:\RAVAN\yolo\yolo11n.pt`: the official Ultralytics YOLO11n COCO checkpoint (Ultralytics 8.2.100, `yolo11n.yaml`, 80 classes) | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | the base model Model A was fine-tuned from; same architecture as Model A with an 80-class head. **Default Model B** (`FAST_MODEL_PATH`) |
| `yolov8n_coco.pt` | **byte-for-byte copy** of `E:\RAVAN\yolo\yolov8n.pt`: the official Ultralytics YOLOv8n COCO checkpoint (80 classes) | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | candidate only (`--candidates`) |
| `yolo26n.pt` | **downloaded with your approval (2026-10-01)** from `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt` (release v8.4.0, 5,544,453 bytes): the official Ultralytics YOLO26n COCO checkpoint, 80 classes. Size and SHA-256 equal GitHub's published digest | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | candidate only (`--candidates`, also `:e2e` for its NMS-free head); AGPL-3.0 |

The first two hashes are of the copies in this folder and were checked equal to the originals' hashes (`Get-FileHash`, then again in Python).

All three are licensed AGPL-3.0 (Ultralytics). The first two are copies, so the originals in `E:\RAVAN\yolo\` are untouched.

**They do not know the RAVAN classes.** Their vocabulary is the 80 COCO classes (person, car, kite, ...). They have no `Foe` and no `Friendly`.
The application therefore labels this slot **FAST GENERIC DETECTOR** and shows "GENERIC classes - no Foe/Friendly" on screen. Measured on the labelled
RAVAN images only 21 of 78 Foe boxes (27%, YOLO11n) / 16 of 78 (21%, YOLOv8n) / 12-16 of 78 (15-21%, YOLO26n) were even overlapped by a box of ANY class on the
probable training images, and 4 of 23 (17%) / 3 of 23 (13%) / 2 of 23 (9%) on the held-out images, always with the wrong class names (scissors, bottle, kite...): see `docs/TWO_MODEL_DETECTION.md`. They must never be used to decide Foe/Friendly.

## Putting a RAVAN-trained fast detector here later
1. Train/fine-tune on the same RAVAN dataset (**requires your explicit authorization; nothing was trained here**), with the SAME class names
   (`Foe`, `Friendly`) so the downstream logic is unchanged.
2. Copy the weights into this folder (never into `models/ravan_custom/`) and set `FAST_MODEL_PATH` in `config/ravan.toml` (or `--model-b FILE`).
3. Nothing else changes: when the checkpoint contains `Foe` and `Friendly` the label automatically becomes **FAST DETECTOR**, the overlay warning
   disappears, and the benchmark also reports its Foe AP50 / recall next to Model A's. Both YOLOv8/YOLO11-style heads and the NMS-free end-to-end heads
   of YOLOv10 / YOLO26 are supported (`fast_detector.py`).
4. Re-run `python detection_test.py --benchmark` and compare accuracy as well as speed before trusting it.
