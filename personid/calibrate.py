"""`personid calibrate-liveness`: measure how the liveness model scores YOUR real face versus a photo on a phone,
on THIS camera, then find the threshold that separates them (or say honestly that none does)."""
from __future__ import annotations

import logging
import time
from typing import Any

import cv2
import numpy as np

from .config import Config
from .enroll import _overlay
from .liveness import LivenessGate

log = logging.getLogger(__name__)
PHASES = [("real", "REAL: look at the camera normally. Move your head a little."),
          ("fake", "FAKE: hold a phone showing a photo of your face in front of the camera. Hide your own face.")]
MIN_SAMPLES = 15


class CalibrationAborted(Exception):
    pass


def summarize(scores: list[float]) -> str:
    a = np.asarray(scores)
    return (f"n={len(a)}  min {a.min():.2f}  p10 {np.percentile(a, 10):.2f}  median {np.median(a):.2f}  "
            f"p90 {np.percentile(a, 90):.2f}  max {a.max():.2f}")


def analyze(real: list[float], fake: list[float], current: float) -> dict[str, Any]:
    """Best live-score threshold for telling real-face samples from fake ones.
    If every fake scores below every real one, the threshold is the middle of that gap; otherwise the one with the
    best balanced accuracy (ties go to the stricter threshold)."""
    r, f = np.asarray(real, dtype=float), np.asarray(fake, dtype=float)

    def balanced(t: float) -> float:
        return float(((r >= t).mean() + (f < t).mean()) / 2)
    separable = bool(f.max() < r.min())
    threshold = float((f.max() + r.min()) / 2) if separable else max(sorted(set(r) | set(f)), key=lambda t: (balanced(t), t))
    return {"threshold": threshold, "separable": separable, "gap": float(r.min() - f.max()),
            "balanced": balanced(threshold), "real_pass": float((r >= threshold).mean()),
            "fake_blocked": float((f < threshold).mean()), "real_pass_now": float((r >= current).mean()),
            "fake_blocked_now": float((f < current).mean())}


def verdict_text(result: dict[str, Any], current: float) -> str:
    pct = lambda x: f"{x * 100:.0f}%"  # noqa: E731
    lines = [f"At your current threshold ({current:.2f}): {pct(result['real_pass_now'])} of real-face frames pass, "
             f"{pct(result['fake_blocked_now'])} of phone-photo frames are blocked."]
    if result["separable"]:
        lines.append(f"The scores separate cleanly (gap {result['gap']:.2f}). Put this in config.toml:\n\n"
                     f"[liveness]\nthreshold = {result['threshold']:.2f}\n\n"
                     f"At {result['threshold']:.2f}: {pct(result['real_pass'])} of real frames pass, "
                     f"{pct(result['fake_blocked'])} of phone frames are blocked.")
    else:
        lines.append(f"The scores OVERLAP: this liveness model cannot reliably tell your phone photo from your face on "
                     f"this camera. Best compromise, threshold = {result['threshold']:.2f}, lets {pct(result['real_pass'])} "
                     f"of real frames through and blocks {pct(result['fake_blocked'])} of phone frames. For real protection "
                     "use a depth camera (Phase 7).")
    return "\n".join(lines)


def _collect(cap: Any, pa: Any, gate: LivenessGate, prompt: str, seconds: float, countdown: int = 4) -> list[float]:
    scores: list[float] = []
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= countdown + seconds:
            return scores
        frame = cap.read(timeout=2.0)
        if frame is None:
            if cap.error:
                raise RuntimeError(cap.error)
            continue
        lines = [prompt]
        face = None
        if elapsed < countdown:
            lines.append(f"Get ready... {countdown - elapsed:.0f}")
        else:
            faces = [p.face for p in pa.get(frame) if p.face is not None and p.face.kps is not None]
            if len(faces) == 1:
                face, score = faces[0], gate.score(frame, faces[0])
                if score is not None:
                    scores.append(score)
                lines.append(f"live score {score:.2f}" if score is not None else "could not judge this frame")
            else:
                lines.append("need exactly ONE face in view")
            lines.append(f"{len(scores)} samples, {countdown + seconds - elapsed:.0f}s left")
        cv2.imshow("personid calibrate-liveness", _overlay(frame, lines + ["q = abort"], face, True, None))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise CalibrationAborted


def run_calibrate(cfg: Config, seconds: float) -> int:
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    from .capture import LatestFrameCapture

    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers, config=PersonConfig(**cfg.model.person))
    samples: dict[str, list[float]] = {}
    try:
        pa.prepare()
        gate = LivenessGate(True, cfg.liveness.threshold, cfg.model.providers)
        cap = LatestFrameCapture(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
        try:
            for key, prompt in PHASES:
                samples[key] = _collect(cap, pa, gate, prompt, seconds)
        except (CalibrationAborted, KeyboardInterrupt):
            log.warning("calibration aborted")
            return 1
        finally:
            cap.stop()
            cv2.destroyAllWindows()
    finally:
        pa.close()
    for key, label in (("real", "real face"), ("fake", "phone photo")):
        if len(samples.get(key, [])) < MIN_SAMPLES:
            log.error("only %d usable %s samples (need %d): keep exactly one face in view and try again",
                      len(samples.get(key, [])), label, MIN_SAMPLES)
            return 1
        print(f"{label:12} {summarize(samples[key])}")
    print()
    print(verdict_text(analyze(samples["real"], samples["fake"], cfg.liveness.threshold), cfg.liveness.threshold))
    return 0
