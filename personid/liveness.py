"""RGB liveness gate around insightface's Liveness addon."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class LivenessGate:
    def __init__(self, enabled: bool, threshold: float, providers: list[str]) -> None:
        self._model = None
        if enabled:
            from insightface.addons.catalog import ensure_addon
            from insightface.addons.liveness import Liveness
            self._model = Liveness(ensure_addon("liveness"), threshold=threshold, providers=providers)

    @property
    def enabled(self) -> bool:
        return self._model is not None

    def check(self, image: np.ndarray, face: Any) -> bool | None:
        """True = live, False = spoof, None = could not judge (treated as not-live by callers).
        Disabled gate reports every face as live."""
        if self._model is None:
            return True
        try:
            result = self._model.predict(image, face.kps)
        except (RuntimeError, ValueError, TypeError) as exc:
            log.warning("liveness failed: %s", exc)
            return None
        if result["status"] != "ok":
            log.debug("liveness input rejected: %s", result.get("reason"))
            return None
        return bool(result["is_live"])


def apply_liveness(frame: np.ndarray, persons: list, gate: LivenessGate) -> list[bool | None]:
    """Judge each person's face. A face that is not positively live loses its embedding, so it
    can neither match nor teach the body model. Returns True live / False spoof / None no verdict."""
    verdicts: list[bool | None] = []
    for person in persons:
        face = person.face
        if face is None or face.embedding is None or face.kps is None:
            verdicts.append(None)
            continue
        verdict = gate.check(frame, face)
        if verdict is not True:
            face.embedding = None
        verdicts.append(verdict)
    return verdicts
