"""People folders as the dashboard sees them: listing, safe uploads, thumbnails, deletes.
Nothing here trusts a client-supplied name or path: names are validated, files get generated names, every path is
checked to stay directly inside the person's folder."""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

import cv2

from ..identity import list_people, validate_name

PHOTO_EXT = {".jpg", ".jpeg", ".png"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
VIDEO_DIR, CHECK_CACHE, THUMB_DIR = "videos", ".check.json", ".thumbs"


def person_path(people_dir: Path, name: str) -> Path:
    """people/<name> for a valid name, else ValueError. The folder need not exist yet."""
    validate_name(name)
    path = people_dir / name
    if path.resolve().parent != people_dir.resolve():
        raise ValueError(f"invalid person name {name!r}")
    return path


def clean_stem(filename: str) -> str:
    """A readable, harmless stem from a client file name (letters, digits, . _ - only)."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename or "file").stem)[:50].strip("._")
    return stem or "file"


def _unique(directory: Path, stem: str, ext: str) -> Path:
    for _ in range(100):
        path = directory / f"{stem}_{secrets.token_hex(3)}{ext}"
        if not path.exists():
            return path
    raise RuntimeError("could not find a free file name")


def _readable_video(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read() if cap.isOpened() else (False, None)
        return bool(ok)
    finally:
        cap.release()


def save_upload(storage: Any, person_dir: Path) -> dict[str, Any]:
    """Save one uploaded file (a werkzeug FileStorage) and verify it really is a photo or video.
    Returns {kind: photo|video|skipped, path, original, note}."""
    original = storage.filename or ""
    ext = Path(original).suffix.lower()
    if ext in PHOTO_EXT:
        kind, directory = "photo", person_dir
    elif ext in VIDEO_EXT:
        kind, directory = "video", person_dir / VIDEO_DIR
    else:
        return {"kind": "skipped", "path": None, "original": original, "note": f"{ext or 'this file type'} is not supported"}
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = _unique(directory, clean_stem(original), ".jpg" if ext == ".jpeg" else ext)
    storage.save(path)  # streams to disk: multi-GB videos never sit in memory
    path.chmod(0o600)
    readable = (cv2.imread(str(path)) is not None) if kind == "photo" else _readable_video(path)
    if not readable:
        path.unlink(missing_ok=True)
        return {"kind": "skipped", "path": None, "original": original, "note": f"{kind} could not be read: file is damaged or not really a {kind}"}
    return {"kind": kind, "path": path, "original": original, "note": ""}


def _files(directory: Path, extensions: set[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted((p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in extensions), key=lambda p: p.name)


def read_check_cache(person_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((person_dir / CHECK_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_check_cache(person_dir: Path, result: dict[str, Any]) -> None:
    if person_dir.is_dir():
        (person_dir / CHECK_CACHE).write_text(json.dumps(result), encoding="utf-8")


def list_media(person_dir: Path) -> dict[str, Any]:
    """Photos (with the status from the last check) and stored videos for one person."""
    cache = {p["file"]: p for p in read_check_cache(person_dir).get("photos", [])}
    photos = [{"file": p.name, "size": p.stat().st_size, "status": cache.get(p.name, {}).get("status", "unchecked"),
               "note": cache.get(p.name, {}).get("note", "")} for p in _files(person_dir, PHOTO_EXT)]
    videos = [{"file": p.name, "size": p.stat().st_size} for p in _files(person_dir / VIDEO_DIR, VIDEO_EXT)]
    return {"photos": photos, "videos": videos}


def people_summary(people_dir: Path, enabled: set[str]) -> list[dict[str, Any]]:
    out = []
    for name in list_people(people_dir):
        media = list_media(people_dir / name)
        out.append({"name": name, "photos": len(media["photos"]), "videos": len(media["videos"]),
                    "weak": sum(p["status"] == "weak" for p in media["photos"]), "enabled": name in enabled,
                    "thumb": media["photos"][0]["file"] if media["photos"] else ""})
    return out


def media_file(person_dir: Path, kind: str, filename: str) -> Path:
    """Resolve `filename` inside the person's photo or video folder, or raise FileNotFoundError. Only a bare file
    name is accepted: anything with a path in it is refused."""
    directory, extensions = (person_dir, PHOTO_EXT) if kind == "photo" else (person_dir / VIDEO_DIR, VIDEO_EXT)
    if kind not in ("photo", "video") or filename != Path(filename).name or filename.startswith("."):
        raise FileNotFoundError(filename)
    path = directory / filename
    if path.suffix.lower() not in extensions or not path.is_file():
        raise FileNotFoundError(filename)
    return path


def thumbnail(person_dir: Path, filename: str, px: int = 96) -> bytes:
    """A small JPEG of a photo, cached under .thumbs/ (12-megapixel phone photos are too heavy for a grid)."""
    source = media_file(person_dir, "photo", filename)
    cache = person_dir / THUMB_DIR / f"{source.name}.{px}.jpg"
    if cache.is_file() and cache.stat().st_mtime >= source.stat().st_mtime:
        return cache.read_bytes()
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(filename)
    scale = px / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("could not encode thumbnail")
    cache.parent.mkdir(mode=0o700, exist_ok=True)
    cache.write_bytes(buffer.tobytes())
    return buffer.tobytes()


def delete_media(person_dir: Path, kind: str, filename: str) -> None:
    media_file(person_dir, kind, filename).unlink()
    (person_dir / THUMB_DIR / f"{filename}.96.jpg").unlink(missing_ok=True)
