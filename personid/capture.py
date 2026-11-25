"""Camera capture on a thread that always keeps only the newest frame (no queue lag)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)
MAX_CONSECUTIVE_FAILURES = 30
RECONNECT_TIMEOUT_S = 30.0  # how long to keep trying to get a camera back before giving up


class LatestFrameCapture:
    def __init__(self, index: int, width: int, height: int, fps: int, exposure_ms: float = 0.0, gain: int = 0,
                 digital_gain: float = 1.0, device: str = "") -> None:
        self.index, self.width, self.height, self.fps, self.device = index, width, height, fps, device
        self.fail_limit, self.retry_s, self.reconnect_timeout_s = MAX_CONSECUTIVE_FAILURES, 1.0, RECONNECT_TIMEOUT_S
        self.exposure_ms, self.gain, self.digital_gain = exposure_ms, gain, digital_gain
        self._exposure_set, self._orig_gain = False, 1.0
        self.error: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._seq = self._returned = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)

    @classmethod
    def from_config(cls, cam: Any) -> "LatestFrameCapture":
        return cls(cam.index, cam.width, cam.height, cam.fps, cam.exposure_ms, cam.gain, cam.digital_gain, cam.device)

    def _apply_exposure(self, cap: Any) -> bool:
        """Manual exposure on a UVC camera (AUTO_EXPOSURE: 1 = manual, 3 = automatic; EXPOSURE is in 100 us units).
        Returns whether the camera accepted it; _restore_exposure() undoes it."""
        self._orig_gain = float(cap.get(cv2.CAP_PROP_GAIN))
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_ms * 10)
        if self.gain:
            cap.set(cv2.CAP_PROP_GAIN, self.gain)
        got_ms = float(cap.get(cv2.CAP_PROP_EXPOSURE)) / 10
        if cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) != 1 or abs(got_ms - self.exposure_ms) > 0.5:
            log.warning("camera did not accept manual exposure (asked %.1f ms, got %.1f ms): left on automatic",
                        self.exposure_ms, got_ms)
            self._restore_exposure(cap)
            return False
        log.info("manual exposure %.1f ms, camera gain %.0f, digital gain x%.1f (camera returns to automatic on exit)",
                 got_ms, cap.get(cv2.CAP_PROP_GAIN), self.digital_gain)
        self._exposure_set = True
        return True

    def _restore_exposure(self, cap: Any) -> None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        cap.set(cv2.CAP_PROP_GAIN, self._orig_gain)
        self._exposure_set = False

    def _open(self) -> cv2.VideoCapture:
        # A /dev/v4l/by-id/... path survives the camera being re-plugged; a bare number does not (USB hands out new ones).
        cap = cv2.VideoCapture(self.device or self.index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device or self.index}")
        # MJPG is required for >720p30 over USB 2; harmless otherwise.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._exposure_set = False
        if self.exposure_ms > 0:
            self._apply_exposure(cap)
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (self.width, self.height):
            log.warning("camera negotiated %dx%d, requested %dx%d", *got, self.width, self.height)
        else:
            log.info("camera %s opened at %dx%d", self.device or self.index, *got)
        return cap

    def start(self) -> "LatestFrameCapture":
        self._cap = self._open()
        self._thread.start()
        return self

    def _reconnect(self) -> bool:
        """The camera stopped delivering (unplugged, bumped, USB reset). Keep trying to reopen it for a while."""
        log.warning("camera lost: trying to reconnect for up to %.0f s", self.reconnect_timeout_s)
        try:
            if self._cap is not None:
                self._cap.release()
        except cv2.error:
            pass
        deadline = time.monotonic() + self.reconnect_timeout_s
        while not self._stop.wait(self.retry_s) and time.monotonic() < deadline:
            try:
                self._cap = self._open()
                log.info("camera reconnected")
                return True
            except (RuntimeError, cv2.error) as exc:
                log.debug("reconnect attempt failed: %s", exc)
        return False

    def _loop(self) -> None:
        assert self._cap is not None
        failures = 0
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
            except cv2.error as exc:  # a corrupted MJPEG frame while the device is dropping: count it, never die
                log.debug("camera read raised: %s", exc)
                ok, frame = False, None
            if not ok:
                failures += 1
                if failures == 1 or failures % 10 == 0:
                    log.warning("camera read failed (%d/%d)", failures, self.fail_limit)
                if failures >= self.fail_limit:
                    if self._reconnect():
                        failures = 0
                        continue
                    self.error = f"camera stopped delivering frames and did not come back within {self.reconnect_timeout_s:.0f} s"
                    log.error(self.error)
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.05)
                continue
            failures = 0
            if self.digital_gain != 1.0:  # brighten a short exposure in software (saturating)
                frame = cv2.convertScaleAbs(frame, alpha=self.digital_gain)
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
            if self._exposure_set:  # leave the laptop camera the way we found it for other apps
                self._restore_exposure(self._cap)
            self._cap.release()
