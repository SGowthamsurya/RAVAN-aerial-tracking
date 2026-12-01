# RAVAN dataset audit (2026-10-02)

Read-only audit of everything found under `E:\RAVAN`. **No original file was modified**: the label exports were extracted to `datasets/ravan_original/` (read-only, SHA-256 manifest),
all derived data lives in `datasets/ravan_model_b/` (v1: renamed copies + scene splits) and `datasets/ravan_model_b_v2/` (v2: corrected + extended, every change logged in
`corrections.json`). Scripts: `scripts/model_b/audit_dataset.py`, `label_review.py`, `build_dataset_v2.py`, `make_protocols_v2.py`. Contact sheets: `docs/model_b/img/`.

## 1. What exists on disk

| source | images | labels | what it is |
|---|---:|---|---|
| `Model/Yolo/d1.zip` | 159 | Label Studio YOLO export, classes `Foe`, `Friendly` | **Model A's training set** (149 Foe + 66 Friendly boxes = exactly the counts recorded in its provenance) |
| `Model/Yolo/data.zip` | 95 | same format, classes `Foe`, **`Friend`** | newer photos of a **different rocket** (pink foam flame rocket), Foe only |
| `Model/Yolo/Imag/` | 234 | **none** | all 159 d1 photos **plus 75 photos nobody labelled** (a fourth shoot, paper rockets) |
| `yolo/reference_images/` | 17 | none | the **newest** photos on disk (highest ids): the foam rocket again, on tables, floors, a laptop |
| `yolo/my_model2.zip` | n/a | n/a | a third RAVAN run (April, Foe-only, `data.zip`); weights only |
| `Model/Yolo/train`, `.../my_model/train` | n/a | n/a | Colab training outputs of two February runs (plots, `results.csv`, weights) |
| videos | **0** | | **there is no video footage anywhere** |

`data.yaml`, any train/val/test split and the Colab dataset folder do **not** exist on disk (`/content/data.yaml` was a Colab path).

## 2. What each existing model was trained on (recovered from its own plots)

| model | file | training data (recovered) | validation it reported |
|---|---|---|---|
| **Model A** | `models/ravan_custom/ravan_model.pt` (SHA `12a63ddd…acff`) | d1: `labels.jpg` shows ≈133 Foe + ≈60 Friendly train boxes; the confusion matrix shows 16 Foe + 6 Friendly val boxes; 133+16 = 149, 60+6 = 66 = all of d1 | mAP50 0.80 on a **random ~10 % slice of the same 159 photos** |
| the "Model B" of the live test | `yolo/my_model2.pt` (SHA `9c190ffb…93d0`) | d1 **+ 75 more photos** (train 202 Foe + 59 Friendly, val 22 + 7 → 224 Foe = 149 + 75): the 75 unlabelled `Imag` photos, whose label files are lost | mAP50 0.875 on a random ~10 % slice |

Both are YOLO11n (2,590,230 parameters) trained 60 epochs at 640 from the COCO checkpoint. **Neither ever saw the foam rocket.**

## 3. The dataset (v1, 254 labelled photos)

| | S1 | S2 | S3 |
|---|---:|---:|---:|
| source | d1 | d1 | data.zip |
| object | red/black paper rocket | red **and green** paper rockets | **pink foam flame rocket** |
| images / Foe / Friendly boxes | 86 / 88 / 0 | 73 / 61 / 66 | 95 / 95 / 0 |
| orientation (portrait photos) | 51 | 23 | 72 |
| median target side at 640 px input | 113 | 118 | 235 |
| median Laplacian-variance (sharpness) | **262** (blurry/dark) | 1114 | 1498 |

* **Class balance:** Foe 244, Friendly 66 (4:1). **Friendly exists in a single scene (S2)**: no unseen-scene test of Friendly is possible with this data.
* **No empty/negative images**: every photo contains at least one rocket (so a false-positive rate cannot be read from the labelled photos; the harness builds one by inpainting rockets away).
* **Target size** (310 boxes): side at 640 px: min 4, p10 51, median 147, p90 275, max 436. 2 boxes < 16 px, 11 at 16-32 px, 71 at 32-96 px, **226 ≥ 96 px**. 60 boxes touch an image border. Aspect w/h: p10 0.33, median 0.80, p90 2.76; 155 vertical, 46 square-ish, 109 horizontal (rockets are rotated by the camera/hand, so orientation varies fully). Boxes per image: 1 (198), 2 (56).
  **The data is therefore dominated by large, close-up targets; "small and fast" is barely present** (S1 has the real tiny ones: rockets 8-25 px at the 640 input, in a corridor and on shelves).
* **Motion blur / lighting:** S1 is genuinely hard (hand-held motion smear, backlit, low light: image brightness V < 70 in 4 images, median Laplacian variance 4x lower than S2/S3).
* **Camera movement / video:** none. The photos are single phone shots in photo-id sequences (14 sequences by id gap ≤ 3). Adjacent photos are **not near-duplicates**: median box-centre shift between adjacent photos is 17 % of the image (p10 4 %).
* **Duplicates:** 2 exact duplicate pairs (S3: `…884` and `…885`, 4 files); 20 of 254 images have a hash-level twin; no duplicates across scenes. A **random 10 % split of d1** leaves only 2 % of validation images with a near-duplicate in train; what a random split *does* leak is the **scene** (same background, lighting, object, hand), which is what inflated the reported validation numbers.
* **Naming inconsistency:** `data.zip` calls class 1 `Friend`, `d1.zip` calls it `Friendly` (Model A and the app use `Friendly`).

## 4. Annotation quality (all 310 boxes inspected on contact sheets; heuristics only flagged candidates)

| problem | found | evidence |
|---|---|---|
| **class errors** (red rocket labelled Friendly) | **3 boxes**: `S2_024` box 0, `S2_025` box 0, `S2_047` box 1 | confirmed by eye; both RAVAN models also disagree on them |
| **misplaced / cut boxes** | **8 boxes in 4 images**: `S2_008`, `S2_009`, `S2_010`, `S2_022` (box covers the top 40 % of a diagonal rocket, or is cut by the image edge) | confirmed by eye on gridded renderings |
| stray box | 1: `S1_033` (8 x 8 px mis-click) | |
| exact duplicate images | 2 (`S3_089`, `S3_091`) | byte-identical |
| tiny but valid | `S1_058` (47 x 20 px rocket on a shelf) | kept: a real small target |
| missing labels | **none confirmed** | the model-disagreement test found 6 candidates; on inspection 5 were false alarms (a yellow-green notebook, a part of the labelled rocket) and 1 was the misplaced `S2_022` box |
| loose boxes | diagonal rockets (axis-aligned boxes) and hand-held foam rocket photos include fingers | not corrected: inherent to axis-aligned boxes |
| class/colour "mismatches" from my colour heuristic | 10 flagged, **7 false alarms** (red walls/doors behind green rockets) | the heuristic is not evidence of mislabels |

**Overall: ≈ 12 of 310 boxes (≈ 4 %) were wrong. Label noise is a minor contributor to the poor recognition.** The measured reasons are in section 6.

## 5. Derived dataset v2 (`datasets/ravan_model_b_v2`, 310 images)

16 logged corrections (`corrections.json`): 3 relabelled, 8 boxes re-placed by eye, 1 stray box removed, 2 duplicate images dropped, plus two additions:

| scene | images | Foe | Friendly | note |
|---|---:|---:|---:|---|
| S1 | 86 | 87 | 0 | paper rockets, hard (blur/dark/tiny) |
| S2 | 73 | 64 | 63 | paper rockets, the only scene with Friendly |
| S3 | 93 | 93 | 0 | foam rocket (data.zip, duplicates dropped) |
| **S4** | **41** | 41 | 0 | the lost-label photos: reconstructed with `my_model2.pt` (trained on exactly these) and **accepted only where Model A independently agrees (IoU ≥ 0.6) or confidence ≥ 0.8**; 34 photos were left unlabelled rather than guessed |
| **S5** | **17** | 17 | 0 | the 17 newest photos (foam rocket), colour-fitted boxes, one fixed by eye |

Caveat: S4 labels are model-reconstructed, biased towards easy cases, so **S4 is used for training only, never as a test scene**.

Protocols (never random frame splits; validation = contiguous tail of every training scene with a buffer gap):

| protocol | train | test | question it answers |
|---|---|---|---|
| `zero_foam` | S1+S2+S4 (paper only) | S3+S5 (110 foam photos) | how a detector that has only seen the OLD rockets copes with the NEW one (Model A's situation) |
| `few_foam` | S1+S2+S4+S5 | S3 (93) | the same after adding 17 photos of the new rocket in other places |
| `hold_S1` | S2+S3+S4+S5 | S1 (86) | an unseen, hard paper-rocket scene |
| `deploy_all` | everything (minus validation tails) | none | final weights |

## 6. Why recognition is poor (measured, not assumed)

1. **The object changed.** Model A and the current "Model B" were trained only on red/black paper rockets. The newest photos (S3, S5) show a **different, pink foam rocket**. Zero-shot on those 110 photos Model A reaches mAP50 **0.47** (recall 0.40, 62 % missed frames in synthetic video) and `my_model2` 0.42 (recall 0.36): statistically indistinguishable (95 % CIs 0.34-0.61 and 0.27-0.60). The current Model B is a second copy of the same architecture with the same blind spot, not a worse architecture.
2. **A fresh YOLO11n trained under my protocol on the same old data reproduces Model A** (mAP50 0.468 vs 0.470, recall 0.42 vs 0.40): the recipe is not the problem.
3. **Data, not architecture, is the first lever:** adding just 17 photos of the new rocket (S5) lifts the *same* YOLO11n from recall 0.37 (Model A on the same frames) to 0.54, and from 65 % to 38 % missed video frames.
4. The validation numbers reported at training time (mAP50 0.80 / 0.875) came from a random slice of the same scenes and are not evidence of generalisation.
5. Friendly is learnable from one scene only; its real-world reliability is unknown.
