"""Per-camera tuning, learned automatically from each session's trace (camera_profiles.json next to dashboard.json).

Ground truth is the user's own walk-ins: tracks that a face later confirmed. From their frames we learn
- the face width this camera needs: the smallest width at which most faces would match (`near_sim`, measured before the
  liveness check, so the floor we set cannot hide the evidence that would lower it), used for the liveness floor and
  the "too far" label;
- the outfit line: how alike the outfit looks on a new track before it is named. Only genuine data exists (no strangers
  are recorded), so the line is clamped to OUTFIT_RANGE: never below 0.65, whatever the data says.
A value moves STEP of the way towards each session's measurement, so one odd session cannot swing it."""
from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from .config import Config, DisplayCfg, LivenessCfg, TrackerCfg

log = logging.getLogger(__name__)
PROFILE_FILE = "camera_profiles.json"
FACE_RANGE = (40, 100)
OUTFIT_RANGE = (0.65, 0.80)
STEP = 0.25
MIN_ROWS = 10        # face rows per 10 px band before the band counts
MIN_OUTFIT_ROWS = 30


def camera_key(cfg: Config) -> str:
    cam = cfg.camera
    return f"{cam.device or f'index {cam.index}'} {cam.width}x{cam.height}"


def measure(trace: Path, face_line: float) -> dict[str, float]:
    """What one session's trace says about this camera (empty when it holds too little of the user's own frames)."""
    rows: dict[str, list[dict]] = defaultdict(list)
    with trace.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["track"]].append(row)
    bands: dict[int, list[bool]] = defaultdict(list)
    outfit: list[float] = []
    for track_rows in rows.values():
        if not any(r["resolved"].endswith("/face") for r in track_rows):
            continue  # never confirmed by face: we do not know who it was
        named = False
        for r in track_rows:
            if r["face_px"] and r["near_sim"]:
                bands[int(r["face_px"]) // 10 * 10].append(float(r["near_sim"]) >= face_line)
            named = named or bool(r["resolved"])
            if not named and r["body_sim"] and r["matched_by"] != "face":
                outfit.append(float(r["body_sim"]))
    out: dict[str, float] = {}
    good = [band for band, hits in sorted(bands.items()) if len(hits) >= MIN_ROWS and sum(hits) * 2 >= len(hits)]
    if good:
        out["face_px"] = min(max(good[0], FACE_RANGE[0]), FACE_RANGE[1])
    if len(outfit) >= MIN_OUTFIT_ROWS:
        out["outfit_similarity"] = min(max(sorted(outfit)[len(outfit) // 4], OUTFIT_RANGE[0]), OUTFIT_RANGE[1])
    return out


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def learn(path: Path, key: str, trace: Path, cfg: Config, face_line: float) -> dict[str, Any] | None:
    """Fold one session into the camera's profile. Returns the new profile, or None if the trace taught nothing."""
    try:
        seen = measure(trace, face_line)
    except (OSError, KeyError, ValueError) as exc:
        log.warning("could not learn camera settings from %s: %s", trace, exc)
        return None
    if not seen:
        return None
    profiles = _load(path)
    old = profiles.get(key, {})
    start = {"face_px": cfg.liveness.min_face_px, "outfit_similarity": cfg.tracker.outfit_similarity}
    new = dict(old)
    for name, value in seen.items():
        before = float(old.get(name, start[name]))
        new[name] = before + (value - before) * STEP
    new["face_px"] = round(new.get("face_px", start["face_px"]))
    new["outfit_similarity"] = round(new.get("outfit_similarity", start["outfit_similarity"]), 3)
    new["sessions"] = int(old.get("sessions", 0)) + 1
    profiles[key] = new
    try:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(profiles, indent=1), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        log.error("could not save %s: %s", path, exc)
        return None
    log.info("camera %s: now needs faces >= %d px, outfit >= %.2f (from %d sessions)", key, new["face_px"],
             new["outfit_similarity"], new["sessions"])
    return new


def _default(cls: type, name: str) -> Any:
    return next(f.default for f in fields(cls) if f.name == name)


def apply(cfg: Config, path: Path) -> tuple[Config, dict[str, Any] | None]:
    """The config with this camera's learned values. A value set in config.toml (different from the built-in default)
    always wins. shortcut: a config value set to exactly the default counts as unset."""
    profile = _load(path).get(camera_key(cfg))
    if not profile:
        return cfg, None
    face, outfit = profile.get("face_px"), profile.get("outfit_similarity")
    if face is not None and cfg.liveness.min_face_px == _default(LivenessCfg, "min_face_px"):
        cfg = replace(cfg, liveness=replace(cfg.liveness, min_face_px=int(face)))
    if face is not None and cfg.display.far_face_px == _default(DisplayCfg, "far_face_px"):
        cfg = replace(cfg, display=replace(cfg.display, far_face_px=int(face)))
    if outfit is not None and cfg.tracker.outfit_similarity == _default(TrackerCfg, "outfit_similarity"):
        cfg = replace(cfg, tracker=replace(cfg.tracker, outfit_similarity=float(outfit)))
    return cfg, profile
