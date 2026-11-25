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


def load_people(pa: Any, people_dir: Path, only: set[str] | None = None) -> dict[str, int]:
    """Register people/<name>/ photos with `pa` (a PersonAnalysis); `only` limits it to those names.
    Returns name -> photos accepted."""
    loaded: dict[str, int] = {}
    if not people_dir.is_dir():
        log.warning("people dir %s does not exist", people_dir)
        return loaded
    for person_dir in (people_dir / n for n in list_people(people_dir) if only is None or n in only):
        photos = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not photos:
            log.warning("%s: folder has no photos", person_dir.name)
            continue
        result = pa.register(person_dir.name, [str(p) for p in photos])
        for rejected in result.rejected:
            log.warning("%s: photo %s rejected: %s", person_dir.name, photos[rejected["index"]].name,
                        rejected["reason"])
        if result.accepted:
            loaded[person_dir.name] = result.accepted
            log.info("%s: %d/%d photos registered", person_dir.name, result.accepted, len(photos))
        else:
            log.error("%s: no usable photos", person_dir.name)
    return loaded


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


def load_reference_embeddings(pa: Any, people_dir: Path, only: set[str] | None = None) -> dict[str, np.ndarray]:
    """name -> (n, d) face embeddings of each person's photos that show exactly one clear face.
    PersonAnalysis only reports matches above its threshold; this lets us also say who an unmatched face
    most resembles (for the percentage readout and for deciding to take a second look)."""
    refs: dict[str, np.ndarray] = {}
    if not people_dir.is_dir():
        return refs
    for person_dir in (people_dir / n for n in list_people(people_dir) if only is None or n in only):
        photos = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        embeddings = [e for e in (photo_embedding(pa, p) for p in photos) if e is not None]
        if embeddings:
            refs[person_dir.name] = np.stack(embeddings)
    return refs


def closest_reference(refs: dict[str, np.ndarray], embedding: np.ndarray) -> tuple[str, float] | None:
    """(name, cosine similarity) of the enrolled person this face most resembles, or None if nobody is enrolled."""
    best: tuple[str, float] | None = None
    for name, matrix in refs.items():
        similarity = float((matrix @ embedding).max())
        if best is None or similarity > best[1]:
            best = (name, similarity)
    return best
