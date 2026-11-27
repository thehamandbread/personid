"""Enrolled people on disk: people/<name>/*.jpg (the folder name is the person's id)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def validate_name(name: str) -> str:
    """Folder-safe person name: no slashes, not empty, not hidden, and not starting with '-' (it would be read as an option)."""
    if not name.strip() or "/" in name or "\\" in name or name.startswith((".", "-")):
        raise ValueError(f"invalid person name {name!r}: no slashes, not empty, not starting with '.' or '-'")
    return name


def list_people(people_dir: Path) -> list[str]:
    """Names of the people folders under `people_dir` (hidden folders such as the enrollment staging one are skipped)."""
    if not people_dir.is_dir():
        return []
    return sorted(p.name for p in people_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def sharpness(frame: np.ndarray, bbox: np.ndarray) -> float:
    """Variance of the Laplacian on the face, resized to 112x112 so it does not depend on face size."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    face = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    grey = cv2.cvtColor(cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


MAX_PHOTO_SIDE = 1280  # phone photos are shrunk to about camera resolution first: faster, and what the camera sees


def photo_embedding(pa: Any, path: Path) -> np.ndarray | None:
    """Embedding of the ONE face in a photo, or None (unreadable, no face, several faces, or too unclear)."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    scale = MAX_PHOTO_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = [p.face for p in pa.get(image) if p.face is not None]
    return faces[0].embedding if len(faces) == 1 and faces[0].embedding is not None else None


BLUR_FACE_PX = 80            # blurred copies are made at this face width (a face across the room)...
BLUR_LENGTHS = (6, 12)       # ...smeared this many pixels (8% and 15% of the face, like walking past the camera)...
BLUR_ANGLES = (0, 45, 90, 135)  # ...in these directions. Measured 2026-11-25 on the user's own video frames: a 36 px face
# with 6 px of blur went from 0% to 71% recognised, 60 px / 9 px from 3% to 82%, sharp faces unchanged; stranger faces'
# best similarity rose from about 0.08 to at most 0.18 (the match line is 0.45).


def line_kernel(length: int, angle: float) -> np.ndarray:
    """Motion blur: a straight smear `length` pixels long at `angle` degrees."""
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1
    turn = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, turn, (length, length))
    return kernel / kernel.sum()


def blurred_copies(image: np.ndarray, face_bbox: np.ndarray) -> list[np.ndarray]:
    """The photo shrunk so the face is BLUR_FACE_PX wide, then motion-blurred in each length and direction. In memory
    only: they are extra references for blurry, far-away faces, never files in people/."""
    scale = BLUR_FACE_PX / max(1.0, float(face_bbox[2] - face_bbox[0]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    return [cv2.filter2D(small, -1, line_kernel(n, a)) for n in BLUR_LENGTHS for a in BLUR_ANGLES]


def _read_photo(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is not None and (scale := MAX_PHOTO_SIDE / max(image.shape[:2])) < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def _one_face(pa: Any, image: np.ndarray) -> Any:
    faces = [p.face for p in pa.get(image) if p.face is not None]
    return faces[0] if len(faces) == 1 and faces[0].embedding is not None else None


def load_people_and_refs(pa: Any, people_dir: Path, only: set[str] | None = None,
                         blur: bool = False) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """load_people and load_reference_embeddings in one pass. With `blur`, motion-blurred copies of every photo are
    added to both the recogniser and the reference table (see BLUR_LENGTHS for why).
    Returns (name -> photos accepted, name -> (n, d) reference embeddings)."""
    loaded: dict[str, int] = {}
    refs: dict[str, np.ndarray] = {}
    for person_dir in (people_dir / n for n in list_people(people_dir) if only is None or n in only):
        name = person_dir.name
        photos = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not photos:
            log.warning("%s: folder has no photos", name)
            continue
        copies: list[np.ndarray] = []
        embeddings: list[np.ndarray] = []
        for path in photos:
            image = _read_photo(path)
            face = None if image is None else _one_face(pa, image)
            if face is None:
                continue  # the recogniser rejects it too, and says why below
            embeddings.append(face.embedding)
            for copy in (blurred_copies(image, face.bbox) if blur else []):
                if (smeared := _one_face(pa, copy)) is not None:
                    copies.append(copy)
                    embeddings.append(smeared.embedding)
        # shortcut: each copy is detected twice (here for our table, again inside register), about 9 s per launch for
        # 18 photos; cache the embeddings per photo file if start-up time starts to matter
        result = pa.register(name, [str(p) for p in photos] + copies)
        bad = [r for r in result.rejected if r["index"] < len(photos)]
        for rejected in bad:
            log.warning("%s: photo %s rejected: %s", name, photos[rejected["index"]].name, rejected["reason"])
        if len(photos) - len(bad):
            loaded[name] = len(photos) - len(bad)
            log.info("%s: %d/%d photos registered%s", name, loaded[name], len(photos),
                     f" (+{result.accepted - loaded[name]} motion-blurred copies)" if copies else "")
        else:
            log.error("%s: no usable photos", name)
        if embeddings:
            refs[name] = np.stack(embeddings)
    return loaded, refs


def closest_reference(refs: dict[str, np.ndarray], embedding: np.ndarray) -> tuple[str, float] | None:
    """(name, cosine similarity) of the enrolled person this face most resembles, or None if nobody is enrolled."""
    best: tuple[str, float] | None = None
    for name, matrix in refs.items():
        similarity = float((matrix @ embedding).max())
        if best is None or similarity > best[1]:
            best = (name, similarity)
    return best
