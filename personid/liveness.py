"""RGB liveness gate around insightface's Liveness addon."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

log = logging.getLogger(__name__)


class Verdict(NamedTuple):
    live: bool | None    # True live, False spoof, None no verdict (no checkable face, or the model could not judge)
    score: float | None  # the model's live probability when it produced one


class LivenessGate:
    def __init__(self, enabled: bool, threshold: float, providers: list[str]) -> None:
        self.threshold = threshold
        self._model = None
        if enabled:
            from insightface.addons.catalog import ensure_addon
            from insightface.addons.liveness import Liveness
            self._model = Liveness(ensure_addon("liveness"), threshold=threshold, providers=providers)

    @property
    def enabled(self) -> bool:
        return self._model is not None

    def score(self, image: np.ndarray, face: Any) -> float | None:
        """The model's live probability for one face, or None if it could not judge. Needs an enabled gate."""
        try:
            result = self._model.predict(image, face.kps)
        except (RuntimeError, ValueError, TypeError) as exc:
            log.warning("liveness failed: %s", exc)
            return None
        if result["status"] != "ok":
            log.debug("liveness input rejected: %s", result.get("reason"))
            return None
        return float(result["live_score"])

    def check(self, image: np.ndarray, face: Any) -> Verdict:
        """A disabled gate reports every face as live. Callers treat `live is not True` as not-live."""
        if self._model is None:
            return Verdict(True, None)
        score = self.score(image, face)
        return Verdict(None, None) if score is None else Verdict(score >= self.threshold, score)


def apply_liveness(frame: np.ndarray, persons: list, gate: LivenessGate,
                   trusted: Sequence[bool] | None = None, min_face_px: float = 0) -> list[Verdict]:
    """Judge each person's face. A face that is not positively live loses its embedding, so it can neither match
    nor teach the body model, unless its person (track) is `trusted`: already judged live over several recent
    frames, in which case this frame's failure or non-verdict is not allowed to erase the evidence. Faces narrower
    than `min_face_px` get no verdict: measured 2026-11-25, the model called the user's real face under 60 px a
    spoof on most frames, and those false spoofs switched off body evidence for the whole track."""
    verdicts: list[Verdict] = []
    for i, person in enumerate(persons):
        face = person.face
        if face is None or face.embedding is None or face.kps is None:
            verdicts.append(Verdict(None, None))
            continue
        small = min(face.bbox[2:] - face.bbox[:2]) < min_face_px
        verdict = Verdict(None, None) if small else gate.check(frame, face)
        if verdict.live is not True and not (trusted and trusted[i]):
            face.embedding = None
        verdicts.append(verdict)
    return verdicts
