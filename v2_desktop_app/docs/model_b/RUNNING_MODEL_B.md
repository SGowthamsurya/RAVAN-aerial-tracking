# Running Model B (RF-DETR) next to Model A

Model A is untouched: `models/ravan_custom/ravan_model.pt` (SHA-256 `12a63ddd518711f3adc70cde7fb715b1ebdb24ae5037fbfd585ebf4cc738acff`).
Model B is a separate file in a separate folder: `models/model_b/ravan_model_b.pth` (+ `ravan_model_b.provenance.json` with its SHA-256, training recipe and evaluation files).

## Which Python

Model B needs the `rfdetr` package, which lives in the isolated overlay environment **`.venv_train`** (it shares the app's CUDA-12.8 torch through a `.pth` file, so it also has
Ultralytics for Model A). The production `.venv` was deliberately not changed. If `rfdetr` is missing, the app does **not** crash: Model B simply shows as unavailable
("DETR engine could not be loaded ... run from .venv_train") and Model A keeps running.

> **Fixed 2026-10-02:** `rfdetr` had pulled `opencv-python-headless` into `.venv_train`; that build has no window support, could not open the webcam and hid the app's OpenCV,
> so the live command failed with "cannot open the camera". It was removed from `.venv_train` (the app's `.venv` was not touched); `.venv_train` now uses `.venv`'s OpenCV 4.12.0
> (same version, with window support). If a future `pip install` in `.venv_train` brings it back, remove it again: `.\.venv_train\Scripts\python.exe -m pip uninstall -y opencv-python-headless`.

## Detection-only test with ENTER switching (no Arduino, no serial, no servos, no GPIO, no trigger)

```powershell
Set-Location E:\RAVAN\RAVAN_PC; .\.venv_train\Scripts\python.exe detection_test.py --live --duration 300 --model-b models\model_b\ravan_model_b.pth --model-b-label "RAVAN RF-DETR"
```

* Current Model B (2026-10-03): trained on the photos + 709 hand-labelled webcam frames (bright/dim, still/slow/fast) and empty-room frames; the photo-only version is kept as
  `models\model_b\ravan_model_b_photos_only.pth`. Held-out webcam results: `docs/model_b/data/video_eval_r2.json`.
* `--path-prediction` draws the predicted path (+100/+200/+300 ms, image-space Kalman filter, `path_prediction.py`); `--detection-log FILE.csv` writes one row per frame.
  Detection-only: the prediction is drawn and logged, never sent to servos. Measured on held-out takes: median error at +100 ms 11 cm vs 18 cm without prediction, but it
  overshoots when a hand-swung rocket reverses direction (worst 10 % of predictions worse than no prediction): `docs/model_b/data/path_prediction_r2.json`.
* Options for Model B: `--model-b-conf 0.5` (lowest confidence it reports; default 0.5, Model A keeps 0.25) and `--model-b-classes color|learned` (default `color`: Foe/Friendly decided by the colour of the detected box; `learned` uses the network's own class head).
* Both models are loaded and warmed once at start-up; **ENTER** (click the OpenCV window first; keys are only read while it has focus) flips the active model between two frames,
  in microseconds, with no reload and no camera restart. **Q** quits; `--duration` stops it automatically (it uses the webcam, so always give it a limit).
* On screen: `MODEL: <label>`, FPS, latency, detection count, and for every detection class, confidence and box.
* Both models return the same `Detection` structure (`class_id, class_name, confidence, x1, y1, x2, y2, center_x, center_y`), so tracking never needs to know which produced it.

## Benchmark (no camera needed)

```powershell
Set-Location E:\RAVAN\RAVAN_PC; .\.venv_train\Scripts\python.exe scripts\model_b\ravan_bench.py --root datasets\ravan_model_b_v2 --protocol few_foam --part test --engine A --engine rfdetr:models\model_b\ravan_model_b.pth
```

It refuses to run if another program is using the GPU (a running game made latency 27x worse in an earlier session). Close games first.

## Choosing Model B's confidence threshold

DETR scores are not calibrated like YOLO scores. `scripts/model_b/operating_point.py` prints recall, precision and false positives (on real photos and on the same photos with the rocket
inpainted away) for thresholds 0.25-0.9 (saved: `docs/model_b/data/operating_point_few_foam.json`). Measured: at 0.25 Model B puts a false box on 20 % of rocket-free photos, at 0.5 on 5 %, at 0.7 on 1 %
(recall 0.97 / 0.94 / 0.89). Suggested for tracking: acquire at 0.7, retain down to 0.4-0.5. See `MODEL_B_REPORT.md`, section H.

## Tests

```powershell
Set-Location E:\RAVAN\RAVAN_PC; .\.venv_train\Scripts\python.exe -m pytest tests\test_detr_engine.py tests\test_model_b_bench.py tests\test_two_models.py -q
```
