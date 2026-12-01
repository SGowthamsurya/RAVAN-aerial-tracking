"""Identify WHICH camera is which on the Raspberry Pi (Linux), without opening any of them.

Linux port of the PC's camera_discovery.py (which used Windows device names / PnP removal policy). Same policy: CAMERA_INDEX = -1 picks the
single USB webcam and REFUSES TO GUESS when there is none or more than one. On a Pi 5 /dev/video* also lists the CSI receiver and the ISP
(rp1-cfe, pispbe, hevc decoder ...), which are not webcams; a USB webcam is recognised by its kernel driver (uvcvideo) and only its capture
node (index 0) counts (each UVC camera also exposes a metadata node). Nothing here opens a camera.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Tuple


SYSFS = "/sys/class/video4linux"


class CameraSetupError(RuntimeError):
    pass


@dataclass
class CamDevice:
    name: str
    index: int                  # N of /dev/videoN (= the OpenCV index with the V4L2 backend)
    driver: str
    node_index: int             # 0 = the capture node of a UVC camera (1 = its metadata node)
    kind: str                   # usb | csi/isp | other


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def enumerate_devices() -> List[CamDevice]:
    devs: List[CamDevice] = []
    for d in sorted(glob.glob(os.path.join(SYSFS, "video*")), key=lambda p: int(p.rsplit("video", 1)[1] or 0)):
        n = int(d.rsplit("video", 1)[1])
        drv = os.path.basename(os.path.realpath(os.path.join(d, "device", "driver"))) if os.path.exists(os.path.join(d, "device", "driver")) else ""
        try:
            ni = int(_read(os.path.join(d, "index")) or 0)
        except ValueError:
            ni = 0
        kind = "usb" if drv == "uvcvideo" else ("csi/isp" if drv.startswith(("rp1-cfe", "pispbe", "bcm2835", "unicam", "rpivid", "rpi-hevc")) else "other")
        devs.append(CamDevice(_read(os.path.join(d, "name")) or f"video{n}", n, drv or "?", ni, kind))
    return devs


def listing(devs: List[CamDevice]) -> str:
    if not devs:
        return "  (no /dev/video* devices)"
    return "\n".join(f"  /dev/video{d.index:<3d} {d.kind:8s} driver={d.driver:10s} node={d.node_index}  '{d.name}'" for d in devs)


def resolve_camera_index(backend: str = "v4l2") -> Tuple[int, CamDevice]:
    """The /dev/videoN of the single USB webcam. Raises CameraSetupError (with the device list) instead of guessing."""
    devs = enumerate_devices()
    usb = [d for d in devs if d.kind == "usb" and d.node_index == 0]
    if len(usb) == 1:
        return usb[0].index, usb[0]
    if not usb:
        hint = ("no USB webcam found. For a Raspberry Pi camera module (CSI) set CAMERA_BACKEND = \"rpicam\"; "
                "for another device set CAMERA_INDEX to its /dev/videoN number.")
    else:
        hint = f"{len(usb)} USB webcams found: set CAMERA_INDEX to the /dev/videoN you want."
    raise CameraSetupError(hint + "\n" + listing(devs))
