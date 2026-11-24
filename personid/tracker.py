"""Greedy IoU tracker; each track accumulates face/body identity votes."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class Track:
    id: int
    bbox: np.ndarray
    last_seen: float
    face_votes: Counter = field(default_factory=Counter)
    body_votes: Counter = field(default_factory=Counter)
    spoof_frames: int = 0   # frames where this track's face was judged NOT live
    live_frames: int = 0    # frames where it was judged live
    announced: str | None = None

    def observe(self, verdict: bool | None, kind: str | None, name: str | None) -> None:
        """One frame of evidence. verdict: True live / False spoof / None no verdict (no face or
        unjudgeable, which says nothing about spoofing). kind/name: the match, if any."""
        self.live_frames += verdict is True
        self.spoof_frames += verdict is False
        if name is not None:
            self.vote(kind, name)

    def vote(self, kind: str, name: str) -> None:
        (self.face_votes if kind == "face" else self.body_votes)[name] += 1

    def resolve(self, min_face: int, min_body: int) -> tuple[str, str] | None:
        """(name, 'face'|'body') once enough votes agree. Body evidence is trusted only after at
        least one live-face vote on this track (so a screen or photo with no detectable face cannot
        announce anyone) and only while live frames outnumber spoof frames."""
        body_ok = bool(self.face_votes) and self.spoof_frames <= self.live_frames
        for kind, votes, need in (("face", self.face_votes, min_face),
                                  ("body", self.body_votes if body_ok else None, min_body)):
            if votes:
                name, count = votes.most_common(1)[0]
                if count >= need:
                    return name, kind
        return None


class Tracker:
    def __init__(self, iou_min: float, max_age_s: float) -> None:
        self.iou_min, self.max_age_s = iou_min, max_age_s
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, boxes: list[np.ndarray], now: float) -> list[Track]:
        """Associate `boxes` to tracks; returns one Track per box, in order."""
        pairs = sorted(((iou(t.bbox, b), ti, bi) for ti, t in enumerate(self.tracks)
                        for bi, b in enumerate(boxes)), reverse=True)
        assigned: dict[int, Track] = {}
        used_tracks: set[int] = set()
        for score, ti, bi in pairs:
            if score < self.iou_min:
                break
            if ti in used_tracks or bi in assigned:
                continue
            used_tracks.add(ti)
            assigned[bi] = self.tracks[ti]
        result = []
        for bi, box in enumerate(boxes):
            track = assigned.get(bi)
            if track is None:
                track = Track(self._next_id, box, now)
                self._next_id += 1
                self.tracks.append(track)
            track.bbox, track.last_seen = box, now
            result.append(track)
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_age_s]
        return result
