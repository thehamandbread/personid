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
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cli import crop_person
from .config import Config, EnrollCfg
from .identity import IMAGE_SUFFIXES, validate_name
from .liveness import LivenessGate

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


def sharpness(frame: np.ndarray, bbox: np.ndarray) -> float:
    """Variance of the Laplacian on the face, resized to 112x112 so it does not depend on face size."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    face = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    grey = cv2.cvtColor(cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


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
    if step.key == "front" and gate.check(frame, face) is not True:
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


def self_check(pa: Any, name: str, files: list[Path], cfg: Config) -> tuple[int, list[str]]:
    """Re-read the saved photos, confirm they register, and flag photos that look unlike the rest.
    Returns (photos the recognizer accepted, names of weak photos)."""
    from insightface.app.person import PersonConfig
    weak_below = PersonConfig(**cfg.model.person).face_similarity_threshold + 0.05
    embeddings: list[np.ndarray | None] = []
    for path in files:
        image = cv2.imread(str(path))
        faces = [p.face for p in pa.get(image)] if image is not None else []
        faces = [f for f in faces if f is not None and f.embedding is not None]
        embeddings.append(faces[0].embedding if len(faces) == 1 else None)
    pa.clear_references()
    registered = pa.register(name, [str(f) for f in files])
    usable = [(f, e) for f, e in zip(files, embeddings) if e is not None]
    scores = dict(zip((f for f, _ in usable), nearest_other([e for _, e in usable]))) if len(usable) > 1 else {}
    print(f"\nSelf-check for {name}: {registered.accepted}/{len(files)} photos accepted by the recognizer")
    weak = []
    for path, emb in zip(files, embeddings):
        score = scores.get(path)
        if emb is None:
            status = "WEAK: no single clear face found in this photo"
        elif score is None:
            status = "n/a (need 2+ usable photos)"
        elif score < weak_below:
            status = f"WEAK: looks unlike every other photo (best match {score:.2f} < {weak_below:.2f})"
        else:
            status = f"ok (best match {score:.2f})"
        if status.startswith("WEAK"):
            weak.append(path.name)
        print(f"  {path.name:<22} {status}")
    for rejected in registered.rejected:
        print(f"  recognizer rejected {files[rejected['index']].name}: {rejected['reason']}")
    if weak:
        print(f"\n{len(weak)} weak photo(s): {', '.join(weak)}. Delete them, or redo with `personid enroll "
              f"{name} --replace`.")
    if registered.accepted < 5:
        print("Fewer than 5 accepted photos: recognition will be unreliable. Re-run enrollment.")
    return registered.accepted, weak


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
        cap = LatestFrameCapture(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
        state, saved = EnrollState(), []
        try:
            for i, step in enumerate(steps, 1):
                if step.key in ("up", "down") and state.base_pitch is None:
                    log.warning("skipping %s: no front photos to use as a pitch baseline", step.key)
                    continue
                _run_step(step, i, len(steps), cap, pa, gate, cfg, state, staging, saved)
        except EnrollAborted:
            log.warning("enrollment aborted with %d photo(s) captured", len(saved))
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


def _scrub_events(path: Path, name: str) -> int:
    """Drop `name`'s lines from events.jsonl (temp file + replace). Returns how many were dropped."""
    if not path.is_file():
        return 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line).get("person") == name:
                dropped += 1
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
    log.info("removed %s, %d snapshot(s) and %d event log line(s)", person_dir, len(snapshots), dropped)
    log.warning("restart any running `personid run` (it still has %s in memory); recorded clips/ that show them "
                "are not touched", name)
    return 0
