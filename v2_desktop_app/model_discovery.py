"""Find and identify RAVAN model files without ever picking one silently.

* Scans the project, the surrounding workspace and any ``--search`` directories (no other part of the disk).
* Recognises .pt, .torchscript, .onnx, .engine, NCNN directories (model.ncnn.param/.bin + metadata.yaml) and weights inside .zip files.
* Reads metadata (class names, task, version, date, training data, image size) WITHOUT loading the model: .pt files are read with a
  restricted unpickler that never imports modules or runs code, so a scan cannot execute anything hidden in an unknown file.
* Marks the known RAVAN model (SHA-256 recorded in models/ravan_custom/ravan_model.provenance.json) and anything with Foe/Friendly classes.
* Duplicates (same SHA-256) are grouped. Nothing is copied, moved or overwritten unless ``adopt_model`` is called explicitly.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import logging
import os
import pickle
import re
import shutil
import struct
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from config import PROJECT_ROOT

log = logging.getLogger("ravan.discovery")

SKIP_DIRS = {".venv", "venv", "env", "site-packages", "node_modules", ".git", "__pycache__", "build", ".mypy_cache", ".pytest_cache", "$recycle.bin"}
MODEL_EXT = {".pt", ".onnx", ".engine", ".torchscript", ".zip"}
PROVENANCE = os.path.join(PROJECT_ROOT, "models", "ravan_custom", "ravan_model.provenance.json")
COCO_HINT = {"person", "bicycle", "car"}


# --------------------------------------------------------------------------- safe pickle inspection
class _Stub:
    """Absorbs any construction/state so a pickle can be walked without importing or running anything."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state

    def __call__(self, *a: Any, **k: Any) -> "_Stub":
        return _Stub()

    def __getattr__(self, name: str) -> Any:         # missing attributes are simply absent, never an error
        raise AttributeError(name)

    def __setitem__(self, k: Any, v: Any) -> None:    # some reduce chains build dict-like objects
        self.__dict__.setdefault("_items", {})[k] = v

    def extend(self, *_: Any) -> None:
        pass

    def append(self, *_: Any) -> None:
        pass


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:     # NEVER import anything
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins" and name in ("dict", "list", "set", "tuple", "frozenset", "int", "float", "str", "bool", "bytes", "slice"):
            return {"dict": dict, "list": list, "set": set, "tuple": tuple, "frozenset": frozenset, "int": int, "float": float,
                    "str": str, "bool": bool, "bytes": bytes, "slice": slice}[name]
        return _Stub

    def persistent_load(self, pid: Any) -> Any:             # tensor storages: not needed
        return None


def _safe_unpickle(data: bytes) -> Any:
    return _SafeUnpickler(io.BytesIO(data)).load()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, "__dict__", {}).get(key, default)


@dataclass
class ModelCandidate:
    path: str                                   # file, directory (NCNN) or "archive.zip::member"
    kind: str                                   # pt | torchscript | onnx | engine | ncnn | zip-member
    size: int = 0
    sha256: str = ""
    names: Optional[Dict[int, str]] = None
    nc: Optional[int] = None
    task: str = ""
    version: str = ""
    date: str = ""
    imgsz: str = ""
    train_data: str = ""
    base_model: str = ""
    notes: List[str] = field(default_factory=list)
    is_known_ravan: bool = False                # SHA-256 matches the provenance record
    derived_from_known: bool = False            # an export (NCNN/TorchScript) of the known model, verified in the provenance
    ravan_like: bool = False                    # class names look like Foe/Friendly
    cuda_ready: str = ""                        # how it can be used on the GPU
    duplicates: List[str] = field(default_factory=list)

    @property
    def score(self) -> int:
        s = 0
        if self.is_known_ravan:
            s += 100
        elif self.derived_from_known:
            s += 60
        if self.names and set(self.names.values()) == {"Foe", "Friendly"}:
            s += 40
        elif self.names and "Foe" in self.names.values():
            s += 20
        if self.kind == "pt":
            s += 10
        elif self.kind == "zip-member":
            s -= 5
        return s


def _meta_from_ckpt(c: ModelCandidate, ckpt: Any) -> None:
    model = _get(ckpt, "model") or _get(ckpt, "ema")
    names = _get(model, "names") if model is not None else None
    if isinstance(names, (dict, collections.OrderedDict)):
        c.names = {int(k): str(v) for k, v in names.items()}
    elif isinstance(names, (list, tuple)):
        c.names = {i: str(v) for i, v in enumerate(names)}
    if c.names:
        c.nc = len(c.names)
    ta = _get(ckpt, "train_args") or {}
    c.version = str(_get(ckpt, "version", "") or "")
    c.date = str(_get(ckpt, "date", "") or "")
    c.task = str(_get(ta, "task", "") or _get(model, "task", "") or "")
    c.train_data = str(_get(ta, "data", "") or "")
    c.base_model = str(_get(ta, "model", "") or "")
    isz = _get(ta, "imgsz")
    c.imgsz = str(isz) if isz is not None else ""
    if c.names and COCO_HINT.issubset(set(c.names.values())):
        c.notes.append("COCO pretrained / official model, NOT the RAVAN model")


def _inspect_pt_bytes(c: ModelCandidate, data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            pkl = next((n for n in zf.namelist() if n.endswith("data.pkl")), None)
            if pkl is None:
                c.notes.append("not a torch zip checkpoint")
                return
            _meta_from_ckpt(c, _safe_unpickle(zf.read(pkl)))
    except Exception as exc:
        c.notes.append(f"metadata unreadable ({type(exc).__name__}: {exc})")


def _inspect_torchscript(c: ModelCandidate, path: str) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            cfg = next((n for n in zf.namelist() if n.endswith("extra/config.txt")), None)
            if cfg:
                meta = json.loads(zf.read(cfg).decode("utf-8", "replace"))
                names = meta.get("names")
                if isinstance(names, dict):
                    c.names = {int(k): str(v) for k, v in names.items()}
                    c.nc = len(c.names)
                c.imgsz, c.task, c.date, c.version = str(meta.get("imgsz", "")), str(meta.get("task", "")), str(meta.get("date", "")), str(meta.get("version", ""))
            else:
                c.notes.append("no Ultralytics metadata inside the TorchScript file")
    except Exception as exc:
        c.notes.append(f"metadata unreadable ({type(exc).__name__}: {exc})")


def _inspect_engine(c: ModelCandidate, path: str) -> None:
    try:
        with open(path, "rb") as fh:
            n = struct.unpack("<i", fh.read(4))[0]
            if 0 < n < 1_000_000:
                meta = json.loads(fh.read(n).decode("utf-8", "replace"))
                names = meta.get("names")
                if isinstance(names, dict):
                    c.names = {int(k): str(v) for k, v in names.items()}
                    c.nc = len(c.names)
                c.imgsz, c.task, c.date, c.version = str(meta.get("imgsz", "")), str(meta.get("task", "")), str(meta.get("date", "")), str(meta.get("version", ""))
        c.notes.append("TensorRT engines are tied to one GPU + TensorRT version")
    except Exception as exc:
        c.notes.append(f"metadata unreadable ({type(exc).__name__})")


def _inspect_onnx(c: ModelCandidate, path: str) -> None:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            blob = fh.read(min(size, 4_000_000))
            tail = b""
            if size > 4_000_000:                                   # Ultralytics also writes metadata near the end of large files
                fh.seek(-20000, os.SEEK_END)
                tail = fh.read()
        m = re.search(rb"names.{0,6}(\{[^}]{0,2000}\})", blob + tail, re.S)
        if m:
            c.names = {int(k): v.strip("'\" ") for k, v in re.findall(r"(\d+)\s*:\s*('[^']*'|\"[^\"]*\")", m.group(1).decode("utf-8", "replace"))}
            c.nc = len(c.names)
    except Exception as exc:
        c.notes.append(f"metadata unreadable ({type(exc).__name__})")


def _inspect_ncnn_dir(path: str) -> ModelCandidate:
    c = ModelCandidate(path=path, kind="ncnn", cuda_ready="NO - NCNN runs on CPU/Vulkan; it cannot be loaded by PyTorch CUDA")
    binp = os.path.join(path, "model.ncnn.bin")
    c.size = os.path.getsize(binp) if os.path.exists(binp) else 0
    c.sha256 = _sha256(binp) if os.path.exists(binp) else ""
    meta = os.path.join(path, "metadata.yaml")
    if os.path.exists(meta):
        with open(meta, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        c.version = _rx(text, r"^version:\s*(.+)$")
        c.date = _rx(text, r"^date:\s*'?([^'\n]+)'?$")
        c.task = _rx(text, r"^task:\s*(.+)$")
        m = re.search(r"^names:\s*\n((?:\s+\d+:.*\n?)+)", text, re.M)
        if m:
            c.names = {int(k): v.strip().strip("'\"") for k, v in re.findall(r"(\d+):\s*(.+)", m.group(1))}
            c.nc = len(c.names)
        isz = re.search(r"imgsz:\s*\n\s*-\s*(\d+)\s*\n\s*-\s*(\d+)", text)
        c.imgsz = f"{isz.group(1)}x{isz.group(2)}" if isz else ""
        c.train_data = _rx(text, r"trained on (\S+)")
    c.notes.append("NCNN export: weights are fp32 inside .bin; the original .pt is needed for CUDA (see provenance)")
    return c


def _rx(text: str, pattern: str) -> str:
    """First capture group of ``pattern`` (multiline), stripped; '' when there is no match."""
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else ""


# --------------------------------------------------------------------------- utilities
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_provenance() -> Dict[str, Any]:
    try:
        with open(PROVENANCE, encoding="utf-8-sig") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _walk(roots: Iterable[str], max_depth: int) -> Iterator[Tuple[str, List[str], List[str]]]:
    seen = set()
    for root in roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirs, files in os.walk(root):
            if dirpath.rstrip(os.sep).count(os.sep) - base_depth >= max_depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS]
            key = os.path.normcase(os.path.abspath(dirpath))
            if key in seen:
                dirs[:] = []
                continue
            seen.add(key)
            yield dirpath, dirs, files


def default_search_roots() -> List[str]:
    """Project directory and the workspace around it (e.g. E:\\RAVAN). Nothing else on the disk."""
    return [PROJECT_ROOT, os.path.dirname(PROJECT_ROOT)]


def discover_models(extra_roots: Sequence[str] = (), max_depth: int = 6, include_zip: bool = True) -> List[ModelCandidate]:
    roots = [r for r in list(default_search_roots()) + list(extra_roots)]
    known = {k.lower() for k in load_provenance().get("sha256_all", [])}
    out: List[ModelCandidate] = []
    for dirpath, dirs, files in _walk(roots, max_depth):
        if "model.ncnn.param" in files and "model.ncnn.bin" in files:
            nc = _inspect_ncnn_dir(dirpath)
            _finish(nc, known)
            out.append(nc)
            dirs[:] = []
            continue
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in MODEL_EXT:
                continue
            p = os.path.join(dirpath, f)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if ext == ".zip":
                if include_zip:
                    out.extend(_inspect_zip(p, known))
                continue
            c = ModelCandidate(path=p, kind=ext.lstrip("."), size=size, sha256=_sha256(p))
            if ext == ".pt":
                with open(p, "rb") as fh:
                    _inspect_pt_bytes(c, fh.read())
                c.cuda_ready = "YES - PyTorch checkpoint, loads directly on CUDA"
            elif ext == ".torchscript":
                _inspect_torchscript(c, p)
                c.cuda_ready = "possible (torch.jit) but fixed input shape; not used by this project"
            elif ext == ".onnx":
                _inspect_onnx(c, p)
                c.cuda_ready = "needs onnxruntime-gpu / TensorRT; not used by default"
            elif ext == ".engine":
                _inspect_engine(c, p)
                c.cuda_ready = "needs TensorRT, GPU-specific; not used by default"
            _finish(c, known)
            out.append(c)
    return _group_duplicates(out)


def _inspect_zip(zpath: str, known: set) -> List[ModelCandidate]:
    res: List[ModelCandidate] = []
    try:
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(".pt") and not info.is_dir():
                    data = zf.read(info)
                    c = ModelCandidate(path=f"{zpath}::{info.filename}", kind="zip-member", size=len(data),
                                       sha256=hashlib.sha256(data).hexdigest())
                    _inspect_pt_bytes(c, data)
                    c.cuda_ready = "extract first (not auto-extracted); then a normal PyTorch checkpoint"
                    _finish(c, known)
                    res.append(c)
    except zipfile.BadZipFile:
        pass
    return res


def _finish(c: ModelCandidate, known: set) -> None:
    c.is_known_ravan = c.sha256.lower() in known
    prov = load_provenance()
    derived = {str((prov.get("ncnn_export") or {}).get("bin_sha256", "")).lower(),
               str((prov.get("torchscript_export") or {}).get("sha256", "")).lower()} - {""}
    if c.sha256.lower() in derived:
        c.derived_from_known = True
        c.notes.insert(0, "EXPORT of the KNOWN RAVAN model (verified by weight comparison, see models/MODEL_PROVENANCE.md)")
    if c.names:
        vals = set(c.names.values())
        c.ravan_like = "Foe" in vals
        if vals == {"Foe", "Friend"}:
            c.notes.append("class is called 'Friend' (not 'Friendly'): a different training run than the one RAVAN.py used")
        if c.ravan_like and c.nc and c.nc != 2:
            c.notes.append(f"{c.nc} classes (expected 2)")
    if c.is_known_ravan:
        c.notes.insert(0, "KNOWN RAVAN MODEL: SHA-256 matches the provenance record")


def _group_duplicates(cands: List[ModelCandidate]) -> List[ModelCandidate]:
    by_hash: Dict[str, List[ModelCandidate]] = collections.defaultdict(list)
    for c in cands:
        if c.sha256:
            by_hash[c.sha256].append(c)
    for group in by_hash.values():
        for c in group:
            c.duplicates = [o.path for o in group if o is not c]
    return sorted(cands, key=lambda c: (-c.score, c.path))


def format_report(cands: Sequence[ModelCandidate], only_unique: bool = True) -> str:
    lines: List[str] = []
    shown = set()
    for i, c in enumerate(cands):
        if only_unique and c.sha256 and c.sha256 in shown and c.kind != "ncnn":
            continue
        shown.add(c.sha256)
        tag = "KNOWN RAVAN" if c.is_known_ravan else ("RAVAN export" if c.derived_from_known else ("RAVAN-like" if c.ravan_like else "other"))
        lines.append(f"[{i + 1}] {tag:<12} {c.kind:<10} {c.size / 1e6:7.2f} MB  {c.path}")
        if c.names:
            lines.append(f"      classes: {c.names}")
        meta = [f"{k}={v}" for k, v in (("task", c.task), ("ultralytics", c.version), ("date", c.date), ("imgsz", c.imgsz),
                                        ("data", c.train_data), ("base", c.base_model)) if v]
        if meta:
            lines.append("      " + "  ".join(meta))
        if c.sha256:
            lines.append(f"      sha256: {c.sha256[:16]}...")
        lines.append(f"      GPU: {c.cuda_ready}")
        for n in c.notes:
            lines.append(f"      note: {n}")
        if c.duplicates:
            lines.append(f"      identical copies ({len(c.duplicates)}): " + "; ".join(c.duplicates[:4]) + (" ..." if len(c.duplicates) > 4 else ""))
    return "\n".join(lines) if lines else "no model files found"


# --------------------------------------------------------------------------- validating / adopting
class ModelNotFoundError(RuntimeError):
    pass


def check_configured_model(path: str, target_class: str) -> ModelCandidate:
    """Validate the configured model file; raise a helpful error (with the discovered candidates) instead of guessing."""
    if not os.path.isfile(path):
        cands = [c for c in discover_models() if c.kind in ("pt", "zip-member")]
        hint = format_report(cands[:8]) if cands else "no candidates found"
        raise ModelNotFoundError(
            f"model file not found: {path}\n"
            f"Nothing was chosen automatically. Candidates found in the workspace:\n{hint}\n"
            f"Run 'python main.py --discover-models' for the full list, then either set MODEL_PATH or 'python main.py --adopt-model <file>'.")
    c = inspect_model_file(path)
    if c.names is not None and target_class not in c.names.values():
        raise ModelNotFoundError(f"model {path} has classes {c.names}; it does not contain the target class '{target_class}'. Wrong model?")
    return c


def inspect_model_file(path: str) -> ModelCandidate:
    """Read-only inspection of one model file (hash, format, classes, training metadata) WITHOUT requiring any particular class.
    Used for Model A's identity check and to describe a generic Model B honestly. Never executes code from the file."""
    c = ModelCandidate(path=path, kind=os.path.splitext(path)[1].lstrip(".").lower(), size=os.path.getsize(path), sha256=_sha256(path))
    if c.kind == "pt":
        with open(path, "rb") as fh:
            _inspect_pt_bytes(c, fh.read())
    known = {k.lower() for k in load_provenance().get("sha256_all", [])}
    _finish(c, known)
    return c


def adopt_model(src: str, dest: Optional[str] = None, force: bool = False) -> str:
    """Copy (never move) a chosen file into models/. Refuses to overwrite unless force=True."""
    dest = dest or os.path.join(PROJECT_ROOT, "models", "ravan_custom", "ravan_model.pt")
    if not os.path.isfile(src):
        raise ModelNotFoundError(f"source not found: {src}")
    if os.path.exists(dest) and not force:
        raise ModelNotFoundError(f"{dest} already exists - refusing to overwrite (use --force-adopt if you really mean it)")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(src, dest)
    return dest
