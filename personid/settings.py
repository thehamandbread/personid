"""dashboard.json: what the dashboard changes (camera choice, which people to look for), layered over config.toml,
plus the live sync that lets a running `personid run` follow those changes without a restart."""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .identity import list_people, load_people_and_refs, validate_name

log = logging.getLogger(__name__)
SETTINGS_FILE = "dashboard.json"
CAMERA_INTS = ("index", "width", "height", "fps")


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    camera: dict[str, Any] = field(default_factory=dict)  # any of: index, device, width, height, fps
    enabled: list[str] | None = None                      # names to look for; None = everyone enrolled
    refresh: dict[str, int] = field(default_factory=dict)  # per person, bumped when their files change: a running engine reloads just them


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "index" else 1):
        raise SettingsError(f"camera.{key} must be a whole number >= {0 if key == 'index' else 1}, got {value!r}")
    return value


def parse_settings(raw: Any) -> Settings:
    if not isinstance(raw, dict):
        raise SettingsError("settings must be a JSON object")
    camera_raw = raw.get("camera", {})
    if not isinstance(camera_raw, dict):
        raise SettingsError("camera must be an object")
    unknown = set(camera_raw) - {*CAMERA_INTS, "device"}
    if unknown:
        raise SettingsError(f"unknown camera settings: {sorted(unknown)}")
    camera: dict[str, Any] = {k: _positive_int(camera_raw[k], k) for k in CAMERA_INTS if k in camera_raw}
    if "device" in camera_raw:
        device = camera_raw["device"]
        if not isinstance(device, str) or (device and not device.startswith("/dev/")):
            raise SettingsError(f"camera.device must be empty or a /dev/ path, got {device!r}")
        camera["device"] = device
    enabled = raw.get("enabled")
    if enabled is not None:
        if not isinstance(enabled, list) or not all(isinstance(n, str) for n in enabled):
            raise SettingsError("enabled must be a list of names or null")
        try:
            enabled = [validate_name(n) for n in enabled]
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
    refresh = raw.get("refresh", {})
    if isinstance(refresh, int) and not isinstance(refresh, bool):
        refresh = {}  # older files had one global counter; it only ever meant "reload", which a restart already does
    if not isinstance(refresh, dict) or not all(isinstance(v, int) and not isinstance(v, bool) for v in refresh.values()):
        raise SettingsError("refresh must map person names to whole numbers")
    try:
        refresh = {validate_name(n): v for n, v in refresh.items()}
    except ValueError as exc:
        raise SettingsError(str(exc)) from exc
    return Settings(camera, enabled, refresh)


def load_settings(path: Path | None) -> Settings:
    """Defaults when the file does not exist; SettingsError when it exists but is unusable."""
    if path is None or not path.is_file():
        return Settings()
    try:
        return parse_settings(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        if isinstance(exc, SettingsError):
            raise SettingsError(f"{path}: {exc}") from exc
        raise SettingsError(f"{path}: cannot read ({exc})") from exc


def save_settings(path: Path, settings: Settings) -> None:
    """Atomic write (temp file + replace) so a running engine never reads half a file; owner-only."""
    parse_settings({"camera": settings.camera, "enabled": settings.enabled, "refresh": settings.refresh})  # validate
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # unique: two writers never share one
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"camera": settings.camera, "enabled": settings.enabled, "refresh": settings.refresh}, handle, indent=2)
    tmp.replace(path)


def apply_settings(cfg: Config, settings: Settings) -> Config:
    """config.toml with the dashboard's camera choice on top. Choosing an `index` without a `device` clears any
    device path from the file, so the dashboard's pick always wins."""
    if not settings.camera:
        return cfg
    camera = dict(settings.camera)
    if "index" in camera and "device" not in camera:
        camera["device"] = ""
    return replace(cfg, camera=replace(cfg.camera, **camera))


def enabled_set(settings: Settings, available: list[str]) -> set[str]:
    return set(available) if settings.enabled is None else set(settings.enabled) & set(available)


class PeopleSync:
    """Keeps the people loaded into the recogniser equal to the enabled ones. `refs` (the "who does this resemble"
    table) is shared with the live loop and updated in place."""

    def __init__(self, pa: Any, people_dir: Path, settings_path: Path | None, blur: bool = False) -> None:
        self.pa, self.people_dir, self.path, self.blur = pa, people_dir, settings_path, blur
        self.loaded: dict[str, int] = {}
        self.refs: dict[str, np.ndarray] = {}
        self._mtime: tuple[int, int, int] | None = None
        self._refresh: dict[str, int] = {}

    def _stamp(self) -> tuple[int, int, int] | None:
        """Changes whenever the file is replaced: time, inode and size, so two saves within one clock tick are both seen."""
        try:
            st = self.path.stat() if self.path else None
        except FileNotFoundError:
            return None
        return None if st is None else (st.st_mtime_ns, st.st_ino, st.st_size)

    def initial(self) -> dict[str, int]:
        settings = load_settings(self.path)
        self._mtime, self._refresh = self._stamp(), dict(settings.refresh)
        self._load(enabled_set(settings, list_people(self.people_dir)))
        return self.loaded

    def _load(self, names: set[str]) -> None:
        if names:
            # shortcut: runs inside the detection loop, which pauses while it does (about 0.5 s per photo with blurred
            # copies); move to a background thread if adding photos during detection becomes common
            log.info("loading %s (detection pauses while photos load)", ", ".join(sorted(names)))
            loaded, refs = load_people_and_refs(self.pa, self.people_dir, only=names, blur=self.blur)
            self.loaded.update(loaded)
            self.refs.update(refs)

    def _unload(self, name: str) -> None:
        self.pa.remove_person(name)
        self.loaded.pop(name, None)
        self.refs.pop(name, None)

    def poll(self) -> tuple[list[str], list[str]]:
        """Apply a changed settings file. Returns (added, removed): names newly looked for / no longer looked for.
        A per-person `refresh` bump also reloads just that person's photos quietly. A broken file keeps the current set (detection
        must not stop because a file is half-written or hand-edited)."""
        stamp = self._stamp()
        if stamp == self._mtime:
            return [], []
        self._mtime = stamp
        try:
            settings = load_settings(self.path)
        except SettingsError as exc:
            log.error("ignoring unusable settings: %s", exc)
            return [], []
        want = enabled_set(settings, list_people(self.people_dir))
        previously = set(self.loaded)
        removed = sorted(previously - want)  # no longer looked for: the caller must forget what it believes about them
        touched = {n for n, v in settings.refresh.items() if self._refresh.get(n, 0) != v}  # their files changed on disk
        self._refresh = dict(settings.refresh)
        for name in sorted(set(removed) | (touched & previously)):  # reload the touched ones quietly, only them
            self._unload(name)
        self._load(want - set(self.loaded))
        return sorted(set(self.loaded) - previously), removed
