"""Camera capture: a dedicated thread drains the camera as fast as it delivers and publishes only the NEWEST frame.

The old code called ``cap.read()`` inside the slow inference/serial loop, so the driver queue filled up and the program
processed frames that were already old. Here capture is decoupled: inference always gets the freshest frame and older
unprocessed frames are simply overwritten (``LatestSlot``), never queued.

Sources
    CvCameraSource  - USB camera through OpenCV (Windows: Media Foundation + MJPG by default; CAMERA_INDEX=-1 picks the CAMERA_AUTO camera, default the external USB webcam)
    FileSource      - video file / folder of images / single image (replay, tests, benchmarks)
    ListSource      - in-memory frames (mock camera for tests)
"""
from __future__ import annotations

import glob
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")     # faster MSMF start-up (must precede cv2 import)

import cv2
import numpy as np

import winutil
from camera_discovery import CameraSetupError, resolve_camera_index
from concurrency import LatestSlot, RateCounter, RollingStat
from config import Config

log = logging.getLogger("ravan.camera")

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXT = (".avi", ".mov", ".mp4", ".mkv", ".wmv")


class CameraError(RuntimeError):
    pass


@dataclass
class FramePacket:
    frame: np.ndarray          # BGR uint8, HxWx3, owned by the consumer after hand-off (never reused by the camera thread)
    seq: int
    t_capture: float           # time.perf_counter() when the driver returned the frame


# --------------------------------------------------------------------------- sources
class FrameSource:
    width: int = 0
    height: int = 0
    realtime: bool = True      # False: the source is not paced by hardware (files) and may be throttled by the thread

    def open(self) -> None: ...
    def read(self) -> Optional[np.ndarray]: ...
    def close(self) -> None: ...
    def describe(self) -> str:
        return type(self).__name__


class CvCameraSource(FrameSource):
    BACKENDS = {"dshow": getattr(cv2, "CAP_DSHOW", 700), "msmf": getattr(cv2, "CAP_MSMF", 1400), "any": cv2.CAP_ANY}

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 0.0
        self.fourcc = ""
        self.index = cfg.camera_index
        self.device_name = ""
        self._first: Optional[np.ndarray] = None

    # A camera that is busy or still being released (the previous run, the Windows camera frame server, a browser tab) usually opens
    # a moment later, so a single failed open must not abort the whole start-up. Identification failures are never retried.
    OPEN_ATTEMPTS = 3
    OPEN_RETRY_S = 1.5

    def open(self) -> None:
        c = self.cfg
        backend = self.BACKENDS[c.camera_backend]
        cap: Optional[cv2.VideoCapture] = None
        for attempt in range(1, self.OPEN_ATTEMPTS + 1):
            self.index = c.camera_index
            self.device_name = ""
            if c.camera_index < 0:                     # auto: the CAMERA_AUTO camera. Never opens any other camera to find it.
                try:                                   # (re-resolved every attempt: indices move when a device appears or disappears)
                    self.index, dev = resolve_camera_index(c.camera_backend, c.camera_auto)
                except CameraSetupError as exc:
                    raise CameraError(f"CAMERA_INDEX=-1 (auto) could not identify the {c.camera_auto} webcam: {exc}") from exc
                self.device_name = dev.name
                log.info("auto camera: '%s' -> OpenCV index %d [%s]", dev.name, self.index, c.camera_backend)
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                break
            cap.release()
            cap = None
            if attempt < self.OPEN_ATTEMPTS:
                log.warning("camera index %d did not open (attempt %d/%d), retrying in %.1f s", self.index, attempt, self.OPEN_ATTEMPTS,
                            self.OPEN_RETRY_S)
                time.sleep(self.OPEN_RETRY_S)
        if cap is None:
            raise CameraError(f"cannot open camera index {self.index} with backend '{c.camera_backend}' after {self.OPEN_ATTEMPTS} attempts "
                              f"(is it in use by another program? set CAMERA_INDEX to another camera number or try CAMERA_BACKEND=dshow)")
        # DirectShow wants the format set before the resolution
        if c.camera_fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*c.camera_fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.camera_height)
        cap.set(cv2.CAP_PROP_FPS, c.camera_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, c.camera_buffer_size)
        if c.camera_exposure != 0.0:                   # fixed exposure: auto-exposure lowers the frame rate (and adds latency) indoors
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, c.camera_exposure)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise CameraError("camera opened but returned no frame")
        self.cap = cap
        self.height, self.width = frame.shape[:2]
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)) if code else ""
        self.fourcc = text if text.isprintable() and text.strip() else "?"      # MSMF reports an empty / non-printable code
        if (self.width, self.height) != (c.camera_width, c.camera_height):
            # The old code silently stretched the frame to 1280x720. We keep the true geometry instead.
            log.warning("camera delivers %dx%d, requested %dx%d: using the real size (no stretching)",
                        self.width, self.height, c.camera_width, c.camera_height)
        self._first = frame

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        if self._first is not None:
            f, self._first = self._first, None
            return f
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self) -> str:
        name = f" '{self.device_name}'" if self.device_name else ""
        return (f"camera #{self.index}{name} [{self.cfg.camera_backend}] {self.width}x{self.height} "
                f"fourcc={self.fourcc} driver_fps={self.fps:.1f}")


class FileSource(FrameSource):
    """Video file, folder of images, or a single image. Images are letterboxed to the camera size so that the rest of
    the pipeline sees the geometry of the real camera."""

    def __init__(self, path: str, width: int, height: int, loop: bool = True, realtime: bool = True, fps: float = 30.0,
                 hold: int = 1) -> None:
        self.path, self.loop, self.realtime, self.fps = path, loop, realtime, fps
        self.hold = max(1, hold)                       # repeat each still image this many frames (lets a tracker lock on)
        self._held: Optional[np.ndarray] = None
        self._held_left = 0
        self.width, self.height = width, height
        self._cap: Optional[cv2.VideoCapture] = None
        self._images: List[str] = []
        self._i = 0

    def open(self) -> None:
        p = self.path
        if os.path.isdir(p):
            self._images = sorted(f for ext in IMAGE_EXT for f in glob.glob(os.path.join(p, "*" + ext)))
            self._images += sorted(f for ext in IMAGE_EXT for f in glob.glob(os.path.join(p, "*" + ext.upper())))
            self._images = sorted(set(self._images))
            if not self._images:
                raise CameraError(f"no images found in {p}")
        elif os.path.isfile(p):
            ext = os.path.splitext(p)[1].lower()
            if ext in IMAGE_EXT:
                self._images = [p]
            elif ext in VIDEO_EXT:
                self._cap = cv2.VideoCapture(p)
                if not self._cap.isOpened():
                    raise CameraError(f"cannot open video {p}")
                self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
                self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
                self.fps = self._cap.get(cv2.CAP_PROP_FPS) or self.fps
            else:
                raise CameraError(f"unsupported file type {ext}")
        else:
            raise CameraError(f"source not found: {p}")

    def read(self) -> Optional[np.ndarray]:
        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                if not self.loop:
                    return None
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            return frame if ok else None
        if self._held_left > 0 and self._held is not None:
            self._held_left -= 1
            return self._held.copy()
        if self._i >= len(self._images):
            if not self.loop:
                return None
            self._i = 0
        img = cv2.imread(self._images[self._i])
        self._i += 1
        if img is None:
            return self.read() if self._i < len(self._images) * 2 else None
        frame = letterbox_to(img, self.width, self.height)
        if self.hold > 1:
            self._held, self._held_left = frame, self.hold - 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def describe(self) -> str:
        return f"file:{self.path} {self.width}x{self.height}"


class ListSource(FrameSource):
    """In-memory frames (mock camera)."""

    def __init__(self, frames: Sequence[np.ndarray], fps: float = 30.0, loop: bool = True, hold: int = 1) -> None:
        if not frames:
            raise ValueError("ListSource needs at least one frame")
        self.frames, self.fps, self.loop = list(frames), fps, loop
        self.hold = max(1, hold)                       # each frame is delivered this many times in a row
        self.realtime = fps > 0
        self.height, self.width = frames[0].shape[:2]
        self._i = 0
        self._next = 0.0
        self.fail_after: Optional[int] = None          # fault injection: stop delivering after N frames
        self.delivered = 0

    def open(self) -> None:
        self._next = time.perf_counter()

    def read(self) -> Optional[np.ndarray]:
        if self.fail_after is not None and self.delivered >= self.fail_after:
            return None
        if self._i >= len(self.frames) * self.hold and not self.loop:
            return None
        now = time.perf_counter()
        if self.fps > 0:
            self._next += 1.0 / self.fps
            if self._next > now:
                time.sleep(self._next - now)
            else:
                self._next = now
        f = self.frames[(self._i // self.hold) % len(self.frames)].copy()
        self._i += 1
        self.delivered += 1
        return f

    def close(self) -> None:
        pass


def letterbox_to(img: np.ndarray, width: int, height: int, color: int = 114) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(width / w, height / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    out = np.full((height, width, 3), color, dtype=np.uint8)
    top, left = (height - nh) // 2, (width - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def make_source(cfg: Config, override: Optional[str] = None, realtime: bool = True) -> FrameSource:
    src = override or cfg.source
    if src == "camera":
        return CvCameraSource(cfg)
    return FileSource(src, cfg.camera_width, cfg.camera_height, loop=True, realtime=realtime)


# --------------------------------------------------------------------------- capture thread
class CameraCapture(threading.Thread):
    """Reads frames as fast as the source delivers and keeps only the newest in ``slot``."""

    def __init__(self, source: FrameSource, reconnect: bool = True, stall_timeout_s: float = 2.0,
                 reopen: Optional[Callable[[], FrameSource]] = None, pace_fps: float = 0.0) -> None:
        super().__init__(name="camera-capture", daemon=True)
        self.source = source
        self.pace_fps = pace_fps                         # >0: throttle a non-hardware source (files) to emulate a camera
        self._next_due = 0.0
        self.slot: LatestSlot[FramePacket] = LatestSlot()
        self.reconnect = reconnect
        self.stall_timeout_s = stall_timeout_s
        self._reopen = reopen
        self._halt = threading.Event()
        self.fps = RateCounter()
        self.read_ms = RollingStat(300)
        self.frames = 0
        self.failures = 0
        self.reconnects = 0
        self.last_frame_time = 0.0
        self.error: Optional[str] = None
        self.connected = threading.Event()

    def run(self) -> None:
        winutil.pin_thread("capture")
        consecutive_fail = 0
        self.connected.set()
        while not self._halt.is_set():
            if self.pace_fps > 0:
                now = time.perf_counter()
                self._next_due = max(self._next_due + 1.0 / self.pace_fps, now - 1.0 / self.pace_fps)
                while not self._halt.is_set():                      # short sleeps: Event.wait(timeout) is coarse on Windows
                    left = self._next_due - time.perf_counter()
                    if left <= 0:
                        break
                    time.sleep(min(left, 0.002))
            t0 = time.perf_counter()
            try:
                frame = self.source.read()
            except Exception as exc:                      # OpenCV can raise on a yanked device
                log.error("camera read raised: %s", exc)
                frame = None
            t1 = time.perf_counter()
            if frame is None:
                consecutive_fail += 1
                self.failures += 1
                if consecutive_fail == 1:
                    log.warning("camera returned no frame")
                if consecutive_fail >= 30 or (not self.source.realtime and consecutive_fail >= 1):
                    if not self._recover():
                        break
                    consecutive_fail = 0
                else:
                    time.sleep(0.01)
                continue
            consecutive_fail = 0
            self.frames += 1
            self.last_frame_time = t1
            self.read_ms.add((t1 - t0) * 1000.0)
            self.fps.tick(t1)
            self.slot.put(FramePacket(frame, self.frames, t1))
        self.slot.close()
        try:
            self.source.close()
        except Exception:                                  # pragma: no cover
            log.exception("error closing camera")

    def _recover(self) -> bool:
        self.connected.clear()
        if not self.reconnect or self._reopen is None:
            self.error = "camera stopped delivering frames"
            log.error(self.error)
            return False
        log.warning("camera lost - trying to reconnect")
        delay = 0.5
        while not self._halt.is_set():
            try:
                self.source.close()
            except Exception:
                pass
            try:
                self.source = self._reopen()
                self.source.open()
                self.reconnects += 1
                self.connected.set()
                log.info("camera reconnected")
                return True
            except Exception as exc:
                log.warning("reconnect failed: %s (retry in %.1fs)", exc, delay)
                if self._halt.wait(delay):
                    break
                delay = min(delay * 1.5, 5.0)
        return False

    def frame_age(self) -> float:
        """Seconds since the last frame arrived (inf before the first)."""
        return float("inf") if self.last_frame_time == 0 else time.perf_counter() - self.last_frame_time

    def stalled(self) -> bool:
        return self.is_alive() and self.frame_age() > self.stall_timeout_s

    def stop(self, timeout: float = 3.0) -> None:
        self._halt.set()
        self.slot.close()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
            if self.is_alive():
                log.error("camera thread did not stop within %.1fs", timeout)
