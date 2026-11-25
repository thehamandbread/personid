"""Greedy IoU tracker; each track accumulates face/body identity votes."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np


FRESH_S = 1.0  # evidence this recent counts as "seen right now" for colouring the box
LIVE_TRUST_MIN = 2  # live verdicts in the recent window (and a strict majority) to trust a track
LEADER_MIN_VOTES = 2  # live face votes before a track's identity may be continued by non-live frames
TRUST_WINDOW_S = 5.0  # trust lapses this long after the last live verdict: unjudged frames cannot extend it forever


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
    live_score: float | None = None            # latest liveness probability, for the on-screen readout
    face_t: float = -1e9                       # when / how similar the latest live FACE match was
    face_sim: float | None = None
    body_t: float = -1e9                       # same for BODY matches
    body_sim: float | None = None
    near_miss: tuple[str, float] | None = None  # closest enrolled person to an unmatched face
    face_px: float | None = None               # width of the face last seen on this track, for the "too far" label
    last_zoom: float = -1e9                    # second-look bookkeeping (see zoom.py)
    zoom_misses: int = 0
    last_zoom_result: str = ""                 # what the latest second look found, for the trace file
    recent: deque = field(default_factory=lambda: deque(maxlen=10))  # last judged liveness verdicts (True/False)

    last_live_t: float = -1e9

    def trusted_at(self, now: float) -> bool:
        """Liveness is a property of a person over time, not of one frame. The model cannot judge turned heads or
        faces near the image edge and sometimes flips on real faces, so once a track has mostly passed (and passed
        recently), its unjudged or failed frames stop throwing the face away. A track that never passed is never
        trusted. Trust only protects the identity the track already earned: see vet_match."""
        live = sum(self.recent)
        return live >= LIVE_TRUST_MIN and len(self.recent) - live < live and now - self.last_live_t <= TRUST_WINDOW_S

    @property
    def leader(self) -> str | None:
        """The person this track earned through LIVE face matches (votes are only ever added on live frames), or
        None until that person has LEADER_MIN_VOTES of them."""
        top = self.face_votes.most_common(1)
        return top[0][0] if top and top[0][1] >= LEADER_MIN_VOTES else None

    def observe(self, verdict: bool | None, kind: str | None, name: str | None, now: float = 0.0,
                similarity: float | None = None, live_score: float | None = None) -> None:
        """One frame of evidence. verdict: True live / False spoof / None no verdict (no face or
        unjudgeable, which says nothing about spoofing). kind/name/similarity: the match, if any."""
        self.live_frames += verdict is True
        self.spoof_frames += verdict is False
        if verdict is not None:
            self.recent.append(verdict)
        if verdict is True:
            self.last_live_t = now
        if live_score is not None:
            self.live_score = live_score
        if name is not None:
            if kind != "face" or verdict is True:  # a frame that failed liveness may keep a person "seen now", never add a vote
                self.vote(kind, name)
            if kind == "face":
                self.face_t, self.face_sim = now, similarity
            else:
                self.body_t, self.body_sim = now, similarity

    def face_fresh(self, now: float, within: float = FRESH_S) -> bool:
        return now - self.face_t <= within

    def body_fresh(self, now: float, within: float = FRESH_S) -> bool:
        return now - self.body_t <= within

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


class Seen(NamedTuple):
    person_id: Any
    matched_by: str | None
    similarity: float | None


def vet_match(match: Any, live: bool | None, track: Track) -> Seen:
    """What a match may count for. A face match on a frame that did NOT pass liveness exists only because the track
    is trusted, and then it may only confirm the person the track already earned through live frames. Anything else
    (a stranger's track that passed once, then holds up an enrolled person's photo) is dropped."""
    if match.matched_by == "face" and live is not True and track.leader != str(match.person_id):
        return Seen(None, None, None)
    return Seen(match.person_id, match.matched_by, match.similarity)


class Tracker:
    def forget(self, name: str) -> None:
        """Drop everything the live tracks believe about `name` (the person was switched off in the dashboard)."""
        for track in self.tracks:
            track.face_votes.pop(name, None)
            track.body_votes.pop(name, None)
            if track.near_miss is not None and track.near_miss[0] == name:
                track.near_miss = None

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
