"""Second look: crop and zoom at full resolution on people the first pass could not confirm by face.

The face detector sees the whole frame shrunk to about 640 px, so a face that is 25 px wide in a 1280 px frame is
only about 12 px to the detector. Cropping around the person first and detecting inside the crop upsamples it,
which extends the range at which a face can be found and recognized. Only worth the time for people the first
pass could not confirm, so it is rate-limited per person and backs off after misses.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from .config import ZoomCfg
from .liveness import Verdict, apply_liveness
from .tracker import vet_match


def second_look_target(person: Any, verdict: Verdict, match: Any, near: tuple[str, float] | None,
                       cfg: ZoomCfg) -> str | None:
    """'face' or 'body' (which region to zoom into), or None when no second look is needed."""
    if match.matched_by == "face" or verdict.live is False:  # already confirmed this frame, or a rejected spoof
        return None
    face = person.face
    if face is None:  # only a silhouette: look in the top of the body for a face
        return "body" if person.body_bbox is not None else None
    if min(face.bbox[2:] - face.bbox[:2]) >= cfg.max_face_px:  # enough pixels already
        return None
    if face.embedding is None:  # a face was found but was too small/blurry to recognise (or could not be judged)
        return "face"
    return "face" if near is not None and near[1] >= cfg.near_miss else None  # unmatched but resembles someone


class Zoom(NamedTuple):
    crop: np.ndarray
    x: int  # the crop's top-left corner in the full frame
    y: int
    allowed: tuple[float, float, float, float]  # where THIS person's own face can be, in full-frame coordinates


def zoom_region(frame: np.ndarray, person: Any, kind: str, cfg: ZoomCfg) -> Zoom | None:
    """The crop to re-examine, or None if it would be too small to contain anything new."""
    h, w = frame.shape[:2]
    if kind == "face":
        x1, y1, x2, y2 = (float(v) for v in person.face.bbox)
        pad_x, pad_y = (x2 - x1), (y2 - y1)  # a face-sized margin all round: landmarks need some context
        top, bottom, left, right = y1 - pad_y, y2 + pad_y, x1 - pad_x, x2 + pad_x
        allowed = (x1 - 0.25 * pad_x, y1 - 0.25 * pad_y, x2 + 0.25 * pad_x, y2 + 0.25 * pad_y)  # same spot, small drift
    else:
        x1, y1, x2, y2 = (float(v) for v in person.body_bbox)
        top, bottom, left, right = y1 - 0.05 * (y2 - y1), y1 + cfg.body_top * (y2 - y1), x1 - 0.1 * (x2 - x1), x2 + 0.1 * (x2 - x1)
        allowed = (x1, top, x2, bottom)  # the head of this body: inside its box, in its top part
    cx1, cy1, cx2, cy2 = max(0, int(left)), max(0, int(top)), min(w, int(right)), min(h, int(bottom))
    crop = frame[cy1:cy2, cx1:cx2]
    return Zoom(crop, cx1, cy1, allowed) if crop.size and min(crop.shape[:2]) >= cfg.min_crop_px else None


def _best_face(persons: list, zoom: Zoom) -> Any:
    """The largest face with an embedding whose centre lies where the person's own face can be. The crop's margin
    can also contain a NEIGHBOUR's face; crediting that to this person would label strangers as someone else."""
    def inside(p: Any) -> bool:
        x1, y1, x2, y2 = p.face.bbox
        cx, cy = zoom.x + (x1 + x2) / 2, zoom.y + (y1 + y2) / 2
        ax1, ay1, ax2, ay2 = zoom.allowed
        return ax1 <= cx <= ax2 and ay1 <= cy <= ay2
    usable = [p for p in persons if p.face is not None and p.face.embedding is not None and inside(p)]
    return max(usable, key=lambda p: float(np.prod(p.face.bbox[2:] - p.face.bbox[:2])), default=None)


def run_second_looks(pa: Any, gate: Any, frame: np.ndarray, now: float, items: list[tuple], cfg: ZoomCfg,
                     min_face_px: float = 0) -> int:
    """items: (track, person, verdict, match, near) per person. Gives qualifying people a zoomed second look and
    feeds any confirmed FACE match back into their track. Returns how many zooms ran. Body matches from a
    crop are ignored and pa.update() is never called here: a partial-body crop must not teach the body model."""
    todo = []
    for track, person, verdict, match, near in items:
        kind = second_look_target(person, verdict, match, near, cfg)
        wait = cfg.interval_s * (1 + min(track.zoom_misses, 3))  # at most 4x: a moving person must not wait seconds
        if kind is not None and now - track.last_zoom >= wait:
            todo.append((track.last_zoom, id(track), track, person, kind))
    todo.sort(key=lambda t: t[:2])  # the person looked at longest ago goes first
    ran = 0
    for _, _, track, person, kind in todo[:cfg.max_per_frame]:
        track.last_zoom = now  # set even if skipped below, so a too-small crop is not retried every frame
        zoom = zoom_region(frame, person, kind, cfg)
        found = _best_face(pa.get(zoom.crop), zoom) if zoom is not None else None
        if found is None:
            track.zoom_misses += 1
            track.last_zoom_result = "too_small" if zoom is None else "no_face"
            continue
        ran += 1
        if found.face.kps is not None:  # the liveness model needs the surroundings (screen edge, hand): not a tight crop
            found.face.kps = found.face.kps + np.array([zoom.x, zoom.y], dtype=found.face.kps.dtype)
        verdict = apply_liveness(frame, [found], gate, [track.trusted_at(now)], min_face_px)[0]
        match = vet_match(pa.match([found])[0], verdict.live, track)
        confirmed = match.matched_by == "face"
        track.last_zoom_result = "confirmed" if confirmed else "not_confirmed"
        track.observe(verdict.live, "face" if confirmed else None, str(match.person_id) if confirmed else None,
                      now, match.similarity if confirmed else None, verdict.score)
        track.zoom_misses = 0 if confirmed else track.zoom_misses + 1
    return ran
