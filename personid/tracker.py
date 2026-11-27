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
    first_seen: float = 0.0                    # for "how long until named" and "unknown for 3 s" in the session log
    sharp: float | None = None                 # sharpness of the latest face (identity.sharpness), for "blurry" reasons
    unknown_logged: bool = False               # an "unknown" event was written for this track (once per track)
    named_logged: str | None = None            # the name this track was last logged as recognised
    outfit_t: float = -1e9                     # when this track last taught its owner's outfit
    face_sum: np.ndarray | None = None         # quality-weighted sum of this track's face embeddings (see face_average)
    face_n: int = 0

    def add_face(self, embedding: np.ndarray, weight: float) -> None:
        self.face_sum = embedding * weight if self.face_sum is None else self.face_sum + embedding * weight
        self.face_n += 1

    def face_average(self) -> np.ndarray | None:
        """The track's faces pooled into one: several blurry or small views of a face agree on who it is more often
        than any one of them does."""
        if self.face_sum is None:
            return None
        norm = float(np.linalg.norm(self.face_sum))
        return self.face_sum / norm if norm > 0 else None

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

    def resolve(self, min_face: int, min_body: int, min_body_only: int = 0) -> tuple[str, str] | None:
        """(name, 'face'|'body'|'outfit') once enough votes agree. Body evidence holds an identity that a live face
        earned on this track ('body'). On a track with no face vote it may name someone only with `min_body_only`
        votes ('outfit': 0 = never); body references are learned only from live face matches this run, so a screen
        or photo cannot teach one, but with no face there is no liveness check, so a video of today's outfit could
        trigger one: outfit arrivals are logged, never pushed (notify.py). Body evidence counts only while live frames
        outnumber spoof frames."""
        if self.face_votes:
            name, count = self.face_votes.most_common(1)[0]
            if count >= min_face:
                return name, "face"
        if self.body_votes and self.spoof_frames <= self.live_frames:
            name, count = self.body_votes.most_common(1)[0]
            if self.face_votes and count >= min_body:
                return name, "body"
            if not self.face_votes and min_body_only and count >= min_body_only:
                return name, "outfit"
        return None


class Seen(NamedTuple):
    person_id: Any
    matched_by: str | None
    similarity: float | None


def outfit_match(tracker: "Tracker", feature: np.ndarray | None, match: Seen, line: float) -> Seen:
    """When nothing matched, check the body against the outfits learned from live faces this run. Our own check, not
    PersonAnalysis's: its body line (0.85) and 4 kept samples almost never matched a person walking in, and this way the
    trace's body_sim column is exactly what is decided on."""
    if match.person_id is not None:
        return match
    best = tracker.closest_outfit(feature)
    return Seen(best[0], "outfit", best[1]) if best is not None and best[1] >= line else match


def vet_match(match: Any, live: bool | None, track: Track) -> Seen:
    """What a match may count for. A face match on a frame that did NOT pass liveness exists only because the track
    is trusted, and then it may only confirm the person the track already earned through live frames. Anything else
    (a stranger's track that passed once, then holds up an enrolled person's photo) is dropped."""
    if match.matched_by == "face" and live is not True and track.leader != str(match.person_id):
        return Seen(None, None, None)
    return Seen(match.person_id, match.matched_by, match.similarity)


OUTFIT_SAMPLES = 64     # body embeddings kept per person (this run only)
OUTFIT_EVERY_S = 0.5    # a face-confirmed track teaches at most one sample per this long: variety, not 20 copies a second
OUTFIT_SAME = 0.95      # a sample this alike to one already kept adds nothing (standing still at the desk)
OUTFIT_OVERLAP = 0.1    # no teaching while another person's box overlaps: the simple tracker can swap people who cross


class Tracker:
    def forget(self, name: str) -> None:
        """Drop everything the live tracks believe about `name` (the person was switched off in the dashboard)."""
        for track in self.tracks:
            track.face_votes.pop(name, None)
            track.body_votes.pop(name, None)
            if track.near_miss is not None and track.near_miss[0] == name:
                track.near_miss = None
        self.outfits.pop(name, None)

    def learn_outfit(self, name: str, feature: np.ndarray | None) -> None:
        """Keep a body embedding from a live face match: a copy of what PersonAnalysis learns, so the trace can say how
        close an unnamed body comes to it (PersonAnalysis only reports matches over the line)."""
        if feature is None:
            return
        kept = self.outfits.setdefault(name, deque(maxlen=OUTFIT_SAMPLES))
        if not kept or float((np.stack(kept) @ feature).max()) < OUTFIT_SAME:
            kept.append(feature)

    def teach_outfit(self, track: Track, feature: np.ndarray | None, resolved: tuple[str, str] | None,
                     tracks: list[Track], now: float) -> None:
        """A track that a live face confirmed teaches its owner's outfit from every angle and distance it shows, not just
        the close, frontal frames where the face matched: that is what lets a back view across the room be recognised."""
        if (resolved is None or resolved[1] != "face" or now - track.outfit_t < OUTFIT_EVERY_S
                or now - track.face_t > TRUST_WINDOW_S
                or any(other is not track and iou(other.bbox, track.bbox) > OUTFIT_OVERLAP for other in tracks)):
            return
        track.outfit_t = now
        self.learn_outfit(resolved[0], feature)

    def closest_outfit(self, feature: np.ndarray | None) -> tuple[str, float] | None:
        if feature is None or not self.outfits:
            return None
        return max(((n, float((np.stack(f) @ feature).max())) for n, f in self.outfits.items()), key=lambda x: x[1])

    def __init__(self, iou_min: float, max_age_s: float) -> None:
        self.iou_min, self.max_age_s = iou_min, max_age_s
        self.tracks: list[Track] = []
        self.outfits: dict[str, deque] = {}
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
                track = Track(self._next_id, box, now, first_seen=now)
                self._next_id += 1
                self.tracks.append(track)
            track.bbox, track.last_seen = box, now
            result.append(track)
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_age_s]
        return result
