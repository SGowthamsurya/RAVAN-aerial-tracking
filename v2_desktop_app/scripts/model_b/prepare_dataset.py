"""Build the Model B dataset from the original RAVAN label exports WITHOUT touching them.

    E:\\RAVAN\\Model\\Yolo\\d1.zip, data.zip           (originals: never opened for writing)
        -> datasets/ravan_original/{d1,data}/         hash-verified, read-only extraction + MANIFEST.json
        -> datasets/ravan_model_b/                    renamed copies, canonical class map, scene-aware splits

Why the splits look like this (measured, see docs/model_b/MODEL_B_REPORT.md section 3):
  * ~85% of consecutive photos are adjacent frames (photo-id gap == 1): a random train/val split leaks near-duplicates.
  * There are exactly three natural scenes (photo-id prefix): S1, S2 in d1.zip and S3 = data.zip (a different rocket model).
  * So every protocol HOLDS OUT A WHOLE SCENE as test, and takes validation from the contiguous tail of each training scene
    with a buffer gap, never from random frames.

Canonical classes = Model A's: {0: Foe, 1: Friendly}.  data.zip names class 1 "Friend"; it is mapped to Friendly (it has no such boxes).

    python scripts/model_b/prepare_dataset.py           # idempotent
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import zipfile
from typing import Dict, List

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WS = os.path.abspath(os.path.join(ROOT, ".."))
SRC_DIR = os.path.join(WS, "Model", "Yolo")
ZIPS = {"d1": "d1.zip", "data": "data.zip"}
ORIG = os.path.join(ROOT, "datasets", "ravan_original")
OUT = os.path.join(ROOT, "datasets", "ravan_model_b")
CANON = {"foe": 0, "friendly": 1, "friend": 1}
CANON_NAMES = {0: "Foe", 1: "Friendly"}
VAL_FRACTION, VAL_MIN, VAL_BUFFER = 0.15, 8, 4


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_originals() -> Dict[str, dict]:
    """Extract each zip once into datasets/ravan_original/<set>/ (read-only) and record hashes."""
    manifest: Dict[str, dict] = {}
    for tag, zname in ZIPS.items():
        zpath = os.path.join(SRC_DIR, zname)
        if not os.path.isfile(zpath):
            raise SystemExit(f"missing original {zpath}")
        zsha = sha256(zpath)
        dest = os.path.join(ORIG, tag)
        mpath = os.path.join(dest, "MANIFEST.json")
        if os.path.isfile(mpath):
            with open(mpath, "r", encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("zip_sha256") != zsha:
                raise SystemExit(f"{zname} changed since it was extracted (sha256 differs); refusing to continue")
            manifest[tag] = old
            continue
        os.makedirs(dest, exist_ok=True)
        files = {}
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = os.path.join(dest, info.filename)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                files[info.filename] = {"sha256": sha256(target), "bytes": os.path.getsize(target)}
                os.chmod(target, stat.S_IREAD)                     # read-only: accidental edits fail loudly
        manifest[tag] = {"zip": zname, "zip_sha256": zsha, "n_files": len(files), "files": files}
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(manifest[tag], fh, indent=1)
        os.chmod(mpath, stat.S_IREAD)
    return manifest


def load_records() -> List[dict]:
    recs: List[dict] = []
    for tag in ZIPS:
        root = os.path.join(ORIG, tag)
        names = [ln.strip() for ln in open(os.path.join(root, "classes.txt"), encoding="utf-8") if ln.strip()]
        remap = {i: CANON[n.lower()] for i, n in enumerate(names)}
        labels = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(root, "labels"))}
        for img in sorted(os.listdir(os.path.join(root, "images"))):
            stem, ext = os.path.splitext(img)
            m = re.search(r"photo_(\d+)_y", img)
            if not m:
                raise SystemExit(f"cannot derive photo id from {img}")
            lab = [v for k, v in labels.items() if k.endswith(stem)]
            if len(lab) != 1:
                raise SystemExit(f"label match for {img}: {lab}")
            a = cv2.imread(os.path.join(root, "images", img))
            h, w = a.shape[:2]
            boxes = []
            for row in open(os.path.join(root, "labels", lab[0]), encoding="utf-8").read().split("\n"):
                if row.strip():
                    c, x, y, bw, bh = row.split()[:5]
                    boxes.append((remap[int(c)], float(x), float(y), float(bw), float(bh)))
            recs.append(dict(set=tag, src=os.path.join(root, "images", img), ext=ext.lower(), photo_id=int(m.group(1)),
                             prefix=m.group(1)[:10], w=w, h=h, boxes=boxes))
    scenes = sorted({(r["set"], r["prefix"]) for r in recs})
    scene_name = {s: f"S{i + 1}" for i, s in enumerate(scenes)}
    for r in recs:
        r["scene"] = scene_name[(r["set"], r["prefix"])]
    recs.sort(key=lambda r: (r["scene"], r["photo_id"]))
    idx: Dict[str, int] = {}
    for r in recs:
        idx[r["scene"]] = idx.get(r["scene"], -1) + 1
        r["order"] = idx[r["scene"]]
        r["name"] = f"{r['scene']}_{r['order']:03d}_{r['photo_id']}"
    return recs


def split_scene_tail(rows: List[dict]):
    """Contiguous tail block -> val, VAL_BUFFER frames before it dropped (they are near-duplicates of the val frames)."""
    n = len(rows)
    nv = max(VAL_MIN, round(VAL_FRACTION * n))
    train = rows[: n - nv - VAL_BUFFER]
    buffer = rows[n - nv - VAL_BUFFER: n - nv]
    val = rows[n - nv:]
    return train, val, buffer


def build_protocols(recs: List[dict]) -> Dict[str, dict]:
    scenes = sorted({r["scene"] for r in recs})
    by = {s: [r for r in recs if r["scene"] == s] for s in scenes}
    protos: Dict[str, dict] = {}
    for hold in scenes:
        tr, va, bf = [], [], []
        for s in scenes:
            if s == hold:
                continue
            a, b, c = split_scene_tail(by[s])
            tr += a
            va += b
            bf += c
        protos[f"holdout_{hold}"] = dict(train=tr, val=va, test=by[hold], buffer=bf)
    tr, va, bf = [], [], []
    for s in scenes:
        a, b, c = split_scene_tail(by[s])
        tr += a
        va += b
        bf += c
    protos["deploy_all"] = dict(train=tr, val=va, test=[], buffer=bf)
    return protos


def main() -> int:
    manifest = extract_originals()
    recs = load_records()
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    meta = {}
    for r in recs:
        dst_img = os.path.join(OUT, "images", r["name"] + r["ext"])
        if not os.path.isfile(dst_img):
            shutil.copyfile(r["src"], dst_img)
        with open(os.path.join(OUT, "labels", r["name"] + ".txt"), "w", encoding="utf-8") as fh:
            for c, x, y, w, h in r["boxes"]:
                fh.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        meta[r["name"] + r["ext"]] = dict(set=r["set"], scene=r["scene"], order=r["order"], photo_id=r["photo_id"], w=r["w"], h=r["h"],
                                          boxes=[dict(cls=c, xc=x, yc=y, w=w, h=h) for c, x, y, w, h in r["boxes"]])
    protos = build_protocols(recs)
    summary = {}
    for pname, sp in protos.items():
        d = os.path.join(OUT, "splits", pname)
        os.makedirs(d, exist_ok=True)
        for part in ("train", "val", "test", "buffer"):
            rows = sp[part]
            with open(os.path.join(d, f"{part}.txt"), "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(os.path.join(OUT, "images", r["name"] + r["ext"]).replace("\\", "/") + "\n")
        yaml_path = os.path.join(OUT, f"data_{pname}.yaml")
        with open(yaml_path, "w", encoding="utf-8") as fh:
            fh.write(f"# Ultralytics dataset file for protocol '{pname}' (generated by scripts/model_b/prepare_dataset.py)\n")
            fh.write(f"path: {OUT.replace(chr(92), '/')}\n")
            fh.write(f"train: splits/{pname}/train.txt\nval: splits/{pname}/val.txt\n")
            if sp["test"]:
                fh.write(f"test: splits/{pname}/test.txt\n")
            fh.write("names:\n  0: Foe\n  1: Friendly\n")
        summary[pname] = {k: dict(images=len(v), boxes=sum(len(r["boxes"]) for r in v),
                                  foe=sum(1 for r in v for b in r["boxes"] if b[0] == 0),
                                  friendly=sum(1 for r in v for b in r["boxes"] if b[0] == 1),
                                  scenes=sorted({r["scene"] for r in v})) for k, v in sp.items()}
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(OUT, "protocols.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(classes=CANON_NAMES, val_fraction=VAL_FRACTION, val_buffer=VAL_BUFFER, protocols=summary,
                       originals={k: dict(zip=v["zip"], sha256=v["zip_sha256"], n_files=v["n_files"]) for k, v in manifest.items()}),
                  fh, indent=1)
    print("originals (read-only extraction):", {k: (v["zip"], v["zip_sha256"][:12]) for k, v in manifest.items()})
    print(f"model-B dataset: {len(recs)} images -> {OUT}")
    for pname, s in summary.items():
        print(f"  {pname:14s} " + " | ".join(f"{k}: {v['images']} img/{v['boxes']} box {v['scenes']}" for k, v in s.items() if v["images"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
