"""Enrolled people on disk: people/<name>/*.jpg (the folder name is the person's id)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def validate_name(name: str) -> str:
    """Folder-safe person name: no slashes, not empty, not hidden."""
    if not name.strip() or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"invalid person name {name!r}: no slashes, not empty, not starting with '.'")
    return name


def load_people(pa: Any, people_dir: Path) -> dict[str, int]:
    """Register every people/<name>/ folder's photos with `pa` (a PersonAnalysis). Returns name -> photos accepted."""
    loaded: dict[str, int] = {}
    if not people_dir.is_dir():
        log.warning("people dir %s does not exist", people_dir)
        return loaded
    for person_dir in sorted(p for p in people_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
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
