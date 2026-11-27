"""`personid enroll` and `personid remove`: guided enrollment of one person.

Flow: guided poses (front, left, right, up, down, glasses off) -> a frame is saved only
if it has exactly one face that is big, sharp, confident, in the requested pose and not a near-duplicate ->
self-check (nearest-other-photo similarity) reports weak photos. New photos are staged in people/<name>/.new
and replace an existing set only if the new set turns out usable.

Pose is estimated from the detector's 5 landmarks (eyes, nose, mouth corners): `yaw` is the nose offset from
the eye midpoint in eye-distances (positive = nose toward the RIGHT edge of the image), `pitch` is how far the
nose sits between the eye line and the mouth line. Thresholds live in [enroll] and are untuned first guesses.
Liveness is only enforced on the front step: profile faces are outside what the liveness model was built for.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cli import crop_person
from .config import Config, EnrollCfg
from .identity import IMAGE_SUFFIXES, photo_embedding, sharpness, validate_name
from .liveness import LivenessGate
from .session import scrub_person

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Step:
    key: str
    prompt: str
    manual: bool = False  # waits for SPACE (or S to skip) before capturing


STEPS = [
    Step("front", "Look straight at the camera"),
    Step("left", "Turn your head toward the LEFT edge of the screen (about 3/4 view)"),
    Step("right", "Turn your head toward the RIGHT edge of the screen (about 3/4 view)"),
    Step("up", "Keep facing the camera, tilt your chin UP a little"),
    Step("down", "Keep facing the camera, tilt your chin DOWN a little"),
    Step("glasses_off", "Glasses OFF, look straight ahead. SPACE = ready, S = skip (no glasses)", manual=True),
]


MAX_FRAME_ERRORS = 30


class EnrollAborted(Exception):
    pass


@dataclass
class EnrollState:
    embeddings: list[np.ndarray] = field(default_factory=list)
    last_accept: float = -1e9
    front_pitches: list[float] = field(default_factory=list)

    @property
    def base_pitch(self) -> float | None:
        return float(np.median(self.front_pitches)) if self.front_pitches else None


def pose_metrics(kps: np.ndarray) -> tuple[float, float] | None:
    """(yaw, pitch) from 5 landmarks, or None if they are degenerate."""
    left_eye, right_eye, nose, left_mouth, right_mouth = np.asarray(kps, dtype=np.float64)
    eye_mid, mouth_mid = (left_eye + right_eye) / 2, (left_mouth + right_mouth) / 2
    eye_dist, vertical = right_eye[0] - left_eye[0], mouth_mid[1] - eye_mid[1]
    if eye_dist <= 1e-6 or vertical <= 1e-6:
        return None
    return float((nose[0] - eye_mid[0]) / eye_dist), float((nose[1] - eye_mid[1]) / vertical)


def pose_ok(key: str, yaw: float, pitch: float, base_pitch: float | None, cfg: EnrollCfg) -> bool:
    level = base_pitch is None or abs(pitch - base_pitch) <= cfg.pitch_delta / 2
    if key in ("front", "glasses_off"):
        return abs(yaw) <= cfg.yaw_front and level
    if key == "left":
        return -cfg.yaw_turn_max <= yaw <= -cfg.yaw_turn and level
    if key == "right":
        return cfg.yaw_turn <= yaw <= cfg.yaw_turn_max and level
    if base_pitch is None or abs(yaw) > cfg.yaw_turn:  # up/down need the front baseline
        return False
    return pitch <= base_pitch - cfg.pitch_delta if key == "up" else pitch >= base_pitch + cfg.pitch_delta


def evaluate(step: Step, frame: np.ndarray, persons: list, state: EnrollState, cfg: EnrollCfg, gate: LivenessGate,
             now: float) -> tuple[bool, str, Any]:
    """Decide whether this frame may be saved for `step`. Returns (accept, hint, face)."""
    faces = [p.face for p in persons if p.face is not None]
    if len(faces) != 1:
        return False, ("No face found" if not faces else "More than one face: only one person at a time"), None
    face = faces[0]
    if min(face.bbox[2:] - face.bbox[:2]) < cfg.min_face_px:
        return False, "Move closer to the camera", face
    if face.embedding is None or face.det_score < cfg.min_det_score or face.kps is None:
        return False, "Face not clear enough: improve lighting, face the camera", face
    metrics = pose_metrics(face.kps)
    if metrics is None:
        return False, "Face landmarks unusable", face
    if not pose_ok(step.key, *metrics, state.base_pitch, cfg):
        return False, step.prompt, face
    if sharpness(frame, face.bbox) < cfg.min_sharpness:
        return False, "Image is blurry: hold still", face
    if now - state.last_accept < cfg.min_interval_s:
        return False, "Hold that pose...", face
    if any(float(face.embedding @ e) > cfg.dup_similarity for e in state.embeddings):
        return False, "Too similar to an earlier photo: change your pose a little", face
    if step.key == "front" and gate.check(frame, face).live is not True:
        return False, "Liveness check failed: a real, well-lit face is required for the first photos", face
    return True, "Captured", face


def nearest_other(embeddings: list[np.ndarray]) -> list[float]:
    """Each embedding's highest cosine similarity to any OTHER embedding. Nearest-neighbour, not the
    centroid: a 3/4-turn photo should match the other turned photos, not the average of mostly-frontal ones."""
    return [max(float(emb @ other) for j, other in enumerate(embeddings) if j != i)
            for i, emb in enumerate(embeddings)]


def _overlay(frame: np.ndarray, lines: list[str], face: Any, ok: bool, metrics: tuple[float, float] | None) -> np.ndarray:
    preview = frame.copy()
    if face is not None:
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 200, 0) if ok else (0, 200, 255), 2)
    if metrics is not None:
        lines = lines + [f"yaw {metrics[0]:+.2f}  pitch {metrics[1]:.2f}"]
    for i, line in enumerate(lines):
        cv2.putText(preview, line, (15, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(preview, line, (15, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    scale = min(1.0, 1280 / preview.shape[1])
    return cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else preview


def _run_step(step: Step, index: int, total: int, cap: Any, pa: Any, gate: LivenessGate, cfg: Config,
              state: EnrollState, person_dir: Path, saved: list[Path]) -> int:
    ecfg = cfg.enroll
    got, deadline = 0, time.monotonic() + ecfg.step_timeout_s
    waiting = step.manual
    errors = 0
    while True:
        if waiting:  # the step's time limit only starts once the person presses SPACE
            deadline = time.monotonic() + ecfg.step_timeout_s
        if got >= ecfg.per_pose or time.monotonic() >= deadline:
            break
        frame = cap.read(timeout=2.0)
        if frame is None:
            if cap.error:
                raise RuntimeError(cap.error)
            continue
        header = [f"Step {index}/{total}: {step.key}  ({got}/{ecfg.per_pose})", step.prompt]
        ok, face, metrics = False, None, None
        if not waiting:
            try:
                persons = pa.get(frame)
            except (RuntimeError, ValueError):
                errors += 1
                log.exception("frame processing failed (%d/%d in a row)", errors, MAX_FRAME_ERRORS)
                if errors >= MAX_FRAME_ERRORS:
                    raise
                continue
            errors = 0
            ok, hint, face = evaluate(step, frame, persons, state, ecfg, gate, time.monotonic())
            metrics = pose_metrics(face.kps) if face is not None and face.kps is not None else None
            header[1] = "OK - hold still" if ok else hint
            if ok:
                path = person_dir / f"{len(saved) + 1:02d}_{step.key}.jpg"
                if not cv2.imwrite(str(path), crop_person(frame, face.bbox, pad=1.0), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"cannot write {path}")
                saved.append(path)
                state.embeddings.append(face.embedding)
                state.last_accept = time.monotonic()
                if step.key == "front" and metrics is not None:
                    state.front_pitches.append(metrics[1])
                got += 1
        cv2.imshow("personid enroll", _overlay(frame, header + ["q = abort, s = skip step"], face, ok, metrics))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise EnrollAborted
        if key == ord("s"):
            log.info("skipped step %s", step.key)
            break
        if waiting and key == ord(" "):
            waiting = False
    if got < ecfg.per_pose:
        log.warning("step %s: captured %d of %d photos", step.key, got, ecfg.per_pose)
    return got


def analyze_photos(pa: Any, name: str, files: list[Path], cfg: Config) -> dict[str, Any]:
    """Re-read the photos, confirm they register, and flag photos that look unlike the rest. Pure data (no printing):
    {person, total, accepted, weak: [file], photos: [{file, status ok|weak|n/a, score, note}], rejected, healthy}."""
    from insightface.app.person import PersonConfig
    weak_below = PersonConfig(**cfg.model.person).face_similarity_threshold + 0.05
    embeddings = [photo_embedding(pa, path) for path in files]
    pa.clear_references()
    registered = pa.register(name, [str(f) for f in files])
    usable = [(f, e) for f, e in zip(files, embeddings) if e is not None]
    scores = dict(zip((f for f, _ in usable), nearest_other([e for _, e in usable]))) if len(usable) > 1 else {}
    photos = []
    for path, emb in zip(files, embeddings):
        score = scores.get(path)
        if emb is None:
            record = ("weak", None, "no single clear face found in this photo")
        elif score is None:
            record = ("n/a", None, "need 2+ usable photos to compare")
        elif score < weak_below:
            record = ("weak", score, f"looks unlike every other photo (best match {score:.2f} < {weak_below:.2f})")
        else:
            record = ("ok", score, f"best match {score:.2f}")
        photos.append({"file": path.name, "status": record[0], "score": record[1], "note": record[2]})
    weak = [p["file"] for p in photos if p["status"] == "weak"]
    rejected = [{"file": files[r["index"]].name, "reason": r["reason"]} for r in registered.rejected]
    return {"person": name, "total": len(files), "accepted": registered.accepted, "weak": weak, "photos": photos,
            "rejected": rejected, "healthy": registered.accepted >= MIN_USABLE_PHOTOS and not weak}


def print_check(result: dict[str, Any]) -> None:
    name = result["person"]
    print(f"\nSelf-check for {name}: {result['accepted']}/{result['total']} photos accepted by the recognizer")
    for photo in result["photos"]:
        label = {"ok": "ok", "weak": "WEAK", "n/a": "n/a"}[photo["status"]]
        print(f"  {photo['file']:<22} {label}{': ' if photo['status'] == 'weak' else ' ('}{photo['note']}"
              f"{'' if photo['status'] == 'weak' else ')'}")
    for rejected in result["rejected"]:
        print(f"  recognizer rejected {rejected['file']}: {rejected['reason']}")
    if result["weak"]:
        print(f"\n{len(result['weak'])} weak photo(s): {', '.join(result['weak'])}. Delete them, or redo with "
              f"`personid enroll {name} --replace`.")
    if result["accepted"] < MIN_USABLE_PHOTOS:
        print("Fewer than 5 accepted photos: recognition will be unreliable. Re-run enrollment.")


def self_check(pa: Any, name: str, files: list[Path], cfg: Config) -> tuple[int, list[str]]:
    """analyze_photos + print. Returns (photos the recognizer accepted, names of weak photos)."""
    result = analyze_photos(pa, name, files, cfg)
    print_check(result)
    return result["accepted"], result["weak"]


MIN_USABLE_PHOTOS = 5


def run_enroll(cfg: Config, name: str, *, replace: bool, glasses_step: bool, per_pose: int | None) -> int:
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    from .capture import LatestFrameCapture

    validate_name(name)
    person_dir = cfg.people_dir / name
    person_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # face photos: owner-only when we create it
    person_dir.mkdir(mode=0o700, exist_ok=True)
    existing = [p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    if existing and not replace:
        raise RuntimeError(f"{person_dir} already has {len(existing)} photos; use --replace to redo enrollment")
    if per_pose is not None:
        from dataclasses import replace as dc_replace
        cfg = dc_replace(cfg, enroll=dc_replace(cfg.enroll, per_pose=per_pose))
    # New photos go to a staging folder; the old set is only replaced once the new one proves usable.
    staging = person_dir / ".new"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(mode=0o700)
    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers, config=PersonConfig(**cfg.model.person))
    try:
        pa.prepare()
        gate = LivenessGate(cfg.liveness.enabled, cfg.liveness.threshold, cfg.model.providers)
        if not gate.enabled:
            log.warning("liveness is OFF: enrollment will accept a photo or screen of a face")
        steps = [s for s in STEPS if glasses_step or not s.manual]
        cap = LatestFrameCapture.from_config(cfg.camera).start()
        state, saved = EnrollState(), []
        try:
            for i, step in enumerate(steps, 1):
                if step.key in ("up", "down") and state.base_pitch is None:
                    log.warning("skipping %s: no front photos to use as a pitch baseline", step.key)
                    continue
                _run_step(step, i, len(steps), cap, pa, gate, cfg, state, staging, saved)
        except (EnrollAborted, KeyboardInterrupt):  # q / Esc / Ctrl-C all mean: stop, keep what was captured
            log.warning("enrollment stopped with %d photo(s) captured", len(saved))
        finally:
            cap.stop()
            cv2.destroyAllWindows()
        if not saved:
            log.error("no photos captured; existing photos (if any) were left untouched")
            return 1
        accepted, weak = self_check(pa, name, saved, cfg)
        if existing and accepted < MIN_USABLE_PHOTOS:
            log.error("the new set is too small (%d usable); keeping the %d existing photos", accepted, len(existing))
            return 1
        for old in existing:
            old.unlink()
        for photo in saved:
            photo.replace(person_dir / photo.name)
        log.info("%d photos saved to %s", len(saved), person_dir)
        return 0 if accepted >= MIN_USABLE_PHOTOS and not weak else 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        pa.close()


@dataclass
class Candidate:
    quality: float
    yaw: float
    pitch: float
    embedding: np.ndarray
    jpeg: np.ndarray  # encoded crop (<= 512 px): ~100 KB instead of several MB of raw pixels
    bin: str = ""


MAX_CROP_PX = 512
VIDEO_DUP_SIMILARITY = 0.90  # neighbouring video frames of one pose are ~0.92-0.95 alike: keep only distinct ones
MAX_CANDIDATES = 2000  # about 200 MB of JPEG crops at most; past this keep the best half


def encode_crop(crop: np.ndarray) -> np.ndarray:
    """Shrink to at most MAX_CROP_PX on the long side and JPEG-encode (quality 95)."""
    scale = MAX_CROP_PX / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("could not JPEG-encode a crop")
    return buffer


def crop_clear_of(frame: np.ndarray, bbox: np.ndarray, others: list[np.ndarray],
                  pads: tuple[float, ...] = (1.0, 0.6, 0.3, 0.15)) -> np.ndarray | None:
    """Crop around `bbox` with as much padding as possible WITHOUT touching any other detected face.
    Returns None when even the tightest crop would include part of another face."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    for pad in pads:
        rx1, ry1 = max(0, int(x1 - (x2 - x1) * pad)), max(0, int(y1 - (y2 - y1) * pad))
        rx2, ry2 = min(w, int(x2 + (x2 - x1) * pad)), min(h, int(y2 + (y2 - y1) * pad))
        if all(min(rx2, o[2]) - max(rx1, o[0]) <= 0 or min(ry2, o[3]) - max(ry1, o[1]) <= 0 for o in others):
            return frame[ry1:ry2, rx1:rx2]
    return None


def dominant_cluster(cands: list["Candidate"], min_similarity: float) -> list["Candidate"]:
    """Keep only the most common person among candidates (no existing photos to anchor on).
    Medoid = the candidate with the most others at or above `min_similarity`; keep everyone close to it."""
    if len(cands) < 2:
        return list(cands)
    matrix = np.stack([c.embedding for c in cands])
    sims = matrix @ matrix.T
    medoid = int(np.argmax((sims >= min_similarity).sum(axis=1)))
    return [c for c, s in zip(cands, sims[medoid]) if s >= min_similarity]


def next_video_index(person_dir: Path) -> int:
    """One above the highest video_NN_* photo already there (a count would overwrite after deletions)."""
    numbers = [int(m.group(1)) for p in person_dir.glob("video_*.jpg") if (m := re.match(r"video_(\d+)_", p.name))]
    return max(numbers, default=0) + 1


def should_delete_video(requested: bool, healthy: bool, kept_from_video: int) -> bool:
    """Delete the source video only if asked, the whole folder is healthy AND this video itself produced enough
    photos (a folder of old photos must not justify deleting footage that yielded one or two)."""
    return requested and healthy and kept_from_video >= MIN_USABLE_PHOTOS


def without_known(cands: list[Candidate], anchors: list[np.ndarray], similarity: float) -> tuple[list[Candidate], int]:
    """Drop candidates that look like a photo the person already has (running the same video twice must not add the
    same frames again). Returns (new candidates, how many were dropped)."""
    if not anchors:
        return cands, 0
    fresh = [c for c in cands if all(float(c.embedding @ a) < similarity for a in anchors)]
    return fresh, len(cands) - len(fresh)


def pick_face(faces: list, anchors: list[np.ndarray], min_similarity: float) -> Any:
    """The face to harvest from one frame, or None.
    With anchors (embeddings of the person's existing photos): the face most similar to them, if similar
    enough and clearly ahead of any other face. Without anchors we cannot tell people apart, so only a
    frame with exactly one face counts."""
    if not anchors:
        return faces[0] if len(faces) == 1 else None
    scored = sorted(((max(float(f.embedding @ a) for a in anchors), i) for i, f in enumerate(faces)
                     if f.embedding is not None), reverse=True)
    if not scored or scored[0][0] < min_similarity:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.10:  # two similar faces: do not guess
        return None
    return faces[scored[0][1]]


def pose_bin(yaw: float, pitch: float, base_pitch: float, cfg: EnrollCfg) -> str:
    side = "left" if yaw <= -cfg.yaw_turn else "right" if yaw >= cfg.yaw_turn else "front"
    tilt = "up" if pitch <= base_pitch - cfg.pitch_delta else "down" if pitch >= base_pitch + cfg.pitch_delta else "level"
    return f"{side}-{tilt}"


def select_diverse(cands: list[Candidate], max_photos: int, cfg: EnrollCfg, per_bin: int = 2,
                   dup_similarity: float | None = None) -> list[Candidate]:
    """Best frames first, but spread over pose bins (round-robin) and never two near-identical faces."""
    dup_similarity = cfg.dup_similarity if dup_similarity is None else dup_similarity
    if not cands:
        return []
    front = [c.pitch for c in cands if abs(c.yaw) <= cfg.yaw_front] or [c.pitch for c in cands]
    base = float(np.median(front))
    bins: dict[str, list[Candidate]] = {}
    for c in sorted(cands, key=lambda c: c.quality, reverse=True):
        c.bin = pose_bin(c.yaw, c.pitch, base, cfg)
        bins.setdefault(c.bin, []).append(c)
    chosen: list[Candidate] = []
    for rank in range(max(len(v) for v in bins.values())):
        for name in sorted(bins):
            if rank >= per_bin or rank >= len(bins[name]) or len(chosen) >= max_photos:
                continue
            c = bins[name][rank]
            if all(float(c.embedding @ o.embedding) < dup_similarity for o in chosen):
                chosen.append(c)
    return chosen


def _harvest(pa: Any, video: Path, anchors: list[np.ndarray], cfg: Config, every_s: float,
             min_similarity: float) -> tuple[list[Candidate], int]:
    """Scan the video and return usable candidate frames of the person, plus how many frames were looked at."""
    ecfg = cfg.enroll
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video}")
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) * every_s))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cands: list[Candidate] = []
    index = looked = errors = 0
    try:
        while cap.grab():
            index += 1
            if (index - 1) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            looked += 1
            try:
                faces = [p.face for p in pa.get(frame) if p.face is not None]
            except (RuntimeError, ValueError):
                errors += 1
                log.exception("frame %d failed", index)
                if errors >= MAX_FRAME_ERRORS:
                    raise
                continue
            face = pick_face([f for f in faces if f.embedding is not None] if anchors else faces, anchors,
                             min_similarity)
            if face is None or face.embedding is None or face.kps is None or face.det_score < ecfg.min_det_score:
                continue
            metrics = pose_metrics(face.kps)
            if metrics is None or min(face.bbox[2:] - face.bbox[:2]) < ecfg.min_face_px:
                continue
            sharp = sharpness(frame, face.bbox)
            if sharp < ecfg.min_sharpness:
                continue
            crop = crop_clear_of(frame, face.bbox, [f.bbox for f in faces if f is not face])
            if crop is None:  # another face is too close to crop around
                continue
            cands.append(Candidate(min(sharp, 400.0) * face.det_score, metrics[0], metrics[1], face.embedding,
                                   encode_crop(crop)))
            if len(cands) >= MAX_CANDIDATES:  # bound memory on long videos: keep the best half
                cands = sorted(cands, key=lambda c: c.quality, reverse=True)[:MAX_CANDIDATES // 2]
            if looked % 40 == 0:
                done = f"progress {min(99, int(100 * index / total))}%: " if total > 0 else ""
                log.info("%sscanned %d frames, %d usable so far", done, looked, len(cands))
    finally:
        cap.release()
    return cands, looked


def run_add_video(cfg: Config, name: str, video: Path, max_photos: int, every_s: float,
                  min_similarity: float | None, delete_video: bool = False, as_json: bool = False) -> int:
    """Harvest sharp, pose-diverse photos of `name` from a video into people/<name>/ and self-check them.
    `as_json` prints one JSON object (for the dashboard) instead of the text report; progress goes to the log."""
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    validate_name(name)
    if not video.is_file():
        raise RuntimeError(f"video not found: {video}")
    if max_photos < 1 or every_s <= 0:
        raise ValueError("--max-photos must be at least 1 and --every above 0")
    person_dir = cfg.people_dir / name
    person_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    person_dir.mkdir(mode=0o700, exist_ok=True)
    existing = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    pconf = PersonConfig(**cfg.model.person)
    min_similarity = pconf.face_similarity_threshold + 0.10 if min_similarity is None else min_similarity
    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers, config=pconf)
    try:
        pa.prepare()
        anchors = [e for e in (photo_embedding(pa, p) for p in existing) if e is not None]
        if existing and not anchors:
            raise RuntimeError(f"none of the {len(existing)} photos in {person_dir} has one clear face, so I can't "
                               "tell which person in the video is you. Add a clear photo first.")
        cands, looked = _harvest(pa, video, anchors, cfg, every_s, min_similarity)
        if not anchors:
            # Nobody to compare against: assume the most common face in the video is the person.
            log.warning("no existing photos to tell who is who: guessing that the most common face in the video is "
                        "%s. Add one clear photo of them first for a reliable result.", name)
            before = len(cands)
            cands = dominant_cluster(cands, pconf.face_similarity_threshold + 0.05)
            if len(cands) < before:
                log.warning("dropped %d of %d usable frames that looked like a different person",
                            before - len(cands), before)
        cands, known = without_known(cands, anchors, VIDEO_DUP_SIMILARITY)
        if known:
            log.info("skipped %d frame(s) that look like photos %s already has", known, name)
        chosen = select_diverse(cands, max_photos, cfg.enroll, dup_similarity=VIDEO_DUP_SIMILARITY)
        kept, dropped = [], 0
        for c in chosen:  # final safety check: the saved crop must hold exactly one face, and it must be them
            faces = [p.face for p in pa.get(cv2.imdecode(c.jpeg, cv2.IMREAD_COLOR)) if p.face is not None]
            if len(faces) == 1 and faces[0].embedding is not None and (
                    not anchors or max(float(faces[0].embedding @ a) for a in anchors) >= min_similarity):
                kept.append(c)
            else:
                dropped += 1
        for i, c in enumerate(kept, next_video_index(person_dir)):
            (person_dir / f"video_{i:02d}_{c.bin}.jpg").write_bytes(c.jpeg.tobytes())
        bins = sorted({c.bin for c in kept})
        summary = {"scanned": looked, "usable": len(cands), "saved": len(kept), "dropped": dropped, "bins": bins,
                   "already_have": known, "video_deleted": False, "check": None}
        if not as_json:
            print(f"Scanned {looked} frames: {len(cands)} usable frames of {name}; saved {len(kept)} photos "
                  f"({dropped} dropped: crop did not hold exactly one matching face; {known} skipped: already had "
                  f"similar photos). Pose bins: "
                  f"{', '.join(bins) or 'none'}")
        if not kept:
            if known and not chosen:
                log.warning("nothing new to add: every usable frame looks like a photo %s already has", name)
            else:
                log.error("no usable frames; try a longer or better-lit video, or lower --min-similarity")
            if as_json:
                print(json.dumps(summary))
            return 1
        files = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        result = analyze_photos(pa, name, files, cfg)
        healthy = result["healthy"]
        summary["check"] = result
        if not as_json:
            print_check(result)
        if should_delete_video(delete_video, healthy, len(kept)):
            try:
                video.unlink()
                summary["video_deleted"] = True
                log.info("deleted %s (%d photos extracted and checked)", video, len(kept))
            except OSError as exc:
                log.error("photos are saved, but could not delete %s: %s", video, exc)
        elif delete_video:
            log.warning("kept %s: it yielded %d photo(s) and the folder %s healthy; need %d good photos from it "
                        "to delete it", video, len(kept), "is" if healthy else "is not", MIN_USABLE_PHOTOS)
        if as_json:
            print(json.dumps(summary))
        return 0 if healthy else 1
    finally:
        pa.close()


def run_check(cfg: Config, name: str, as_json: bool = False) -> int:
    """Self-check the photos already in people/<name>/ (e.g. uploaded ones). Exit 0 only if healthy.
    `as_json` prints one JSON object (for the dashboard) instead of the text report."""
    from insightface.app import PersonAnalysis
    from insightface.app.person import PersonConfig

    validate_name(name)
    person_dir = cfg.people_dir / name
    files = sorted(p for p in person_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES) if person_dir.is_dir() else []
    if not files:
        raise RuntimeError(f"no .jpg/.jpeg/.png photos in {person_dir}")
    pa = PersonAnalysis(name=cfg.model.package, providers=cfg.model.providers, config=PersonConfig(**cfg.model.person))
    try:
        result = analyze_photos(pa, name, files, cfg)
    finally:
        pa.close()
    if as_json:
        print(json.dumps(result))
    else:
        print_check(result)
    return 0 if result["healthy"] else 1


def _scrub_events(path: Path, name: str) -> int:
    """Drop `name`'s lines from events.jsonl (temp file + replace). Returns how many were dropped."""
    if not path.is_file():
        return 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
            if name in (event.get("person"), event.get("resembles")):  # "resembles": an unknown that looked like them
                dropped += 1
                if event.get("resembles") == name and event.get("snapshot"):  # probably their face: goes with the line
                    (path.parent / "snapshots" / Path(event["snapshot"]).name).unlink(missing_ok=True)
                continue
        except ValueError:
            pass  # not JSON: keep it rather than lose data we do not understand
        kept.append(line)
    if dropped:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        tmp.replace(path)
    return dropped


def remove_person(cfg: Config, name: str, confirmed: bool) -> int:
    """Delete people/<name>/ and that person's event snapshots and event log lines."""
    validate_name(name)
    person_dir = (cfg.people_dir / name).resolve()
    if person_dir.parent != cfg.people_dir.resolve() or not person_dir.is_dir():
        raise RuntimeError(f"no enrolled person {name!r} under {cfg.people_dir}")
    snapshots = []
    snap_dir = cfg.events_dir / "snapshots"
    if snap_dir.is_dir():  # file names are <timestamp>_<name>_<track>.jpg
        snapshots = [p for p in snap_dir.glob("*.jpg") if p.stem.partition("_")[2].rpartition("_")[0] == name]
    if not confirmed:
        answer = input(f"Delete {person_dir} and {len(snapshots)} event snapshot(s) of {name}? [y/N] ")
        if answer.strip().lower() != "y":
            log.info("nothing deleted")
            return 1
    shutil.rmtree(person_dir)
    for path in snapshots:
        path.unlink()
    dropped = _scrub_events(cfg.events_dir / "events.jsonl", name)
    sessions = scrub_person(cfg.events_dir, name)
    log.info("removed %s, %d snapshot(s), %d event log line(s), and them from %d session summary(ies)", person_dir,
             len(snapshots), dropped, sessions)
    log.warning("restart any running `personid run` (it still has %s in memory); recorded clips/ and session "
                "traces (events/sessions/*.trace.csv) that show them are not touched", name)
    return 0
