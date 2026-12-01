"""Identify WHICH camera is which on Windows, without opening any of them.

OpenCV only knows indices. On a PC with an integrated webcam, an external USB webcam and virtual cameras (OBS, phone link, ...) the index
order can change when something is plugged in or a virtual camera starts, so "index 0" is not a safe way to say "the built-in webcam".
This module maps OpenCV indices to Windows device names (package ``cv2-enumerate-cameras``) and classifies each device using the USB
VID/PID and the Windows PnP *removal policy* (1 = built-in, 2/3 = removable). Nothing here opens a camera.

No serial / Arduino / servo imports (this module is used by the detection-only test).
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2

VIRTUAL_RE = re.compile(r"virtual|obs|ndi|droidcam|iriun|snap camera|phone link|cross device|manycam|xsplit|epoccam|smart connect|screen", re.I)
INTEGRATED_RE = re.compile(r"integrated|built-?in|internal|laptop|facetime|hd user facing|webcam", re.I)


class CameraSetupError(RuntimeError):
    pass


@dataclass
class CamDevice:
    name: str
    dshow_index: Optional[int] = None
    msmf_index: Optional[int] = None
    vid: Optional[int] = None
    pid: Optional[int] = None
    removal_policy: Optional[int] = None          # 1 = ExpectNoRemoval (built-in), 2/3 = removable (external USB)
    virtual: bool = False
    kind: str = "unknown"                         # integrated | external | virtual | unknown

    def index_for(self, backend: str) -> Optional[int]:
        return self.msmf_index if backend == "msmf" else self.dshow_index


def pnp_policies() -> Dict[str, int]:
    """{upper-case 'VID_xxxx&PID_yyyy': RemovalPolicy} from Windows PnP (read-only; does not open any camera)."""
    script = ("Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | ForEach-Object { "
              "[pscustomobject]@{ Id=$_.InstanceId; Policy=(Get-PnpDeviceProperty -InstanceId $_.InstanceId "
              "-KeyName DEVPKEY_Device_RemovalPolicy -ErrorAction SilentlyContinue).Data } } | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=20).stdout.strip()
        data = json.loads(out) if out else []
    except Exception:
        return {}
    data = data if isinstance(data, list) else [data]
    res: Dict[str, int] = {}
    for d in data:
        m = re.search(r"VID_([0-9A-F]{4})&PID_([0-9A-F]{4})", str(d.get("Id", "")), re.I)
        if m and d.get("Policy") is not None:
            res[f"VID_{m.group(1)}&PID_{m.group(2)}".upper()] = int(d["Policy"])
    return res


def classify(devs: List[CamDevice], policies: Dict[str, int]) -> List[CamDevice]:
    """Fill in removal_policy / virtual / kind. Pure function (unit-tested with fake devices)."""
    for d in devs:
        if d.vid is not None and d.pid is not None:
            d.removal_policy = policies.get(f"VID_{d.vid:04X}&PID_{d.pid:04X}")
        d.virtual = d.vid is None or bool(VIRTUAL_RE.search(d.name))
        if d.virtual:
            d.kind = "virtual"
        elif d.removal_policy == 1 or (d.removal_policy is None and INTEGRATED_RE.search(d.name)):
            d.kind = "integrated"
        elif d.removal_policy in (2, 3):
            d.kind = "external"
        else:
            d.kind = "unknown"
    return devs


def enumerate_devices() -> List[CamDevice]:
    """Every camera Windows exposes, with its OpenCV index per backend and a classification. Opens nothing."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError as exc:
        raise CameraSetupError("package 'cv2-enumerate-cameras' is needed to map OpenCV indices to device names "
                               "(pip install cv2-enumerate-cameras). Without it the integrated webcam cannot be identified safely; "
                               "set CAMERA_INDEX to a number yourself.") from exc
    devs: Dict[str, CamDevice] = {}
    for backend, attr in ((cv2.CAP_DSHOW, "dshow_index"), (cv2.CAP_MSMF, "msmf_index")):
        for c in enumerate_cameras(backend):
            key = f"{c.name}|{c.vid}|{c.pid}"
            d = devs.setdefault(key, CamDevice(name=c.name, vid=c.vid, pid=c.pid))
            setattr(d, attr, c.index)
    return classify(list(devs.values()), pnp_policies())


def listing(devs: List[CamDevice]) -> str:
    return "\n".join(f"    {d.name}  [{d.kind}]  DirectShow index {d.dshow_index}, MSMF index {d.msmf_index}" for d in devs) or "    (none)"


def choose_integrated(devs: List[CamDevice]) -> CamDevice:
    """The single integrated (built-in, non-virtual) camera. Refuses to guess when there is none or more than one."""
    cands = [d for d in devs if d.kind == "integrated"]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise CameraSetupError("no integrated camera could be identified. Cameras seen:\n" + listing(devs) + "\nSet CAMERA_INDEX to a number to choose explicitly.")
    raise CameraSetupError("several integrated cameras:\n" + listing(devs) + "\nSet CAMERA_INDEX to a number to choose explicitly.")


def choose_external(devs: List[CamDevice]) -> CamDevice:
    """The single external (removable USB, non-virtual) camera. Refuses to guess when there is none or more than one."""
    cands = [d for d in devs if d.kind == "external"]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise CameraSetupError("no external USB camera could be identified (is it plugged in?). Cameras seen:\n" + listing(devs)
                               + "\nSet CAMERA_INDEX to a number, or CAMERA_AUTO=\"integrated\" for the laptop webcam.")
    raise CameraSetupError("several external cameras:\n" + listing(devs) + "\nSet CAMERA_INDEX to a number to choose explicitly.")


def choose_kind(devs: List[CamDevice], kind: str) -> CamDevice:
    """``kind`` = 'external' | 'integrated' (the CAMERA_AUTO setting)."""
    return choose_external(devs) if kind == "external" else choose_integrated(devs)


def resolve_camera_index(backend: str, kind: str = "integrated") -> Tuple[int, CamDevice]:
    """CAMERA_INDEX = -1: the OpenCV index of the single ``kind`` camera ('external' | 'integrated') for ``backend`` ('msmf' | 'dshow' | 'any')."""
    dev = choose_kind(enumerate_devices(), kind)
    idx = dev.index_for("dshow" if backend == "any" else backend)
    if idx is None:
        raise CameraSetupError(f"the {kind} camera '{dev.name}' is not available through the '{backend}' backend")
    return idx, dev
