"""Camera capture on a thread that always keeps only the newest frame (no queue lag)."""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)
MAX_CONSECUTIVE_FAILURES = 30


class LatestFrameCapture:
    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.error: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._seq = self._returned = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)

    def start(self) -> "LatestFrameCapture":
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.index}")
        # MJPG is required for >720p30 over USB 2; harmless otherwise.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (self.width, self.height):
            log.warning("camera negotiated %dx%d, requested %dx%d", *got, self.width, self.height)
        else:
            log.info("camera %d opened at %dx%d", self.index, *got)
        self._cap = cap
        self._thread.start()
        return self

    def _loop(self) -> None:
        assert self._cap is not None
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                failures += 1
                log.warning("camera read failed (%d/%d)", failures, MAX_CONSECUTIVE_FAILURES)
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    self.error = "camera stopped delivering frames"
                    log.error(self.error)
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.05)
                continue
            failures = 0
            with self._cond:
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """Block for a frame newer than the last one returned; None on timeout or camera failure."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._returned or self.error, timeout)
            if self.error or self._seq == self._returned:
                return None
            self._returned = self._seq
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
