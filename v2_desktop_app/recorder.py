"""Run recorder: every processed camera frame -> MP4, plus a frame index that ties each video frame to the trace (``seq``, ``t_capture``).

Encoding runs on its own thread and never blocks the vision loop: if the encoder falls behind, frames are dropped and counted
(the index then shows exactly which ``seq`` values are in the video). Frames are referenced, not copied: the camera allocates a
fresh array for every frame and nothing downstream writes into it.
"""
from __future__ import annotations

import collections
import csv
import logging
import threading
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("ravan.record")


class VideoRecorder:
    def __init__(self, path: str, fps: float, size: Tuple[int, int], max_backlog: int = 90) -> None:
        self.path = path
        self.index_path = path.rsplit(".", 1)[0] + "_frames.csv"
        w, h = size
        self._writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"mp4v"), float(fps), (w, h))
        if not self._writer.isOpened():
            raise RuntimeError(f"cannot open video writer for {path}")
        self._index_file = open(self.index_path, "w", newline="", encoding="utf-8")   # noqa: SIM115 - closed in close()
        self._index = csv.writer(self._index_file)
        self._index.writerow(["frame", "seq", "t_capture"])
        self._q: Deque[Tuple[int, float, np.ndarray]] = collections.deque()
        self._max = max_backlog
        self._cv = threading.Condition()
        self._closing = False
        self.written = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()
        log.info("recording video to %s (index %s)", path, self.index_path)

    def put(self, seq: int, t_capture: float, frame: np.ndarray) -> None:
        with self._cv:
            if self._closing:
                return
            if len(self._q) >= self._max:
                self.dropped += 1
                return
            self._q.append((seq, t_capture, frame))
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self._closing:
                    self._cv.wait(0.5)
                if not self._q and self._closing:
                    return
                seq, t_cap, frame = self._q.popleft()
            self._writer.write(frame)
            self._index.writerow([self.written, seq, f"{t_cap:.4f}"])
            self.written += 1

    def close(self, timeout: float = 10.0) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify()
        self._thread.join(timeout)
        self._writer.release()
        self._index_file.close()
        log.info("video closed: %d frames written, %d dropped (%s)", self.written, self.dropped, self.path)


def open_recorder(out_dir: str, stamp: str, fps: float, size: Tuple[int, int]) -> Optional[VideoRecorder]:
    import os
    try:
        return VideoRecorder(os.path.join(out_dir, f"video_{stamp}.mp4"), fps, size)
    except Exception as exc:                                    # recording must never stop the run
        log.error("video recording disabled: %s", exc)
        return None
