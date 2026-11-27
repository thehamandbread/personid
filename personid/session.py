"""One `personid run` = one session: events/sessions/<id>.json says what ran (camera, people, settings), when, how it
ended and how it went (visits, unknown sightings and why, how often people were named). The always-on trace sits next
to it as <id>.trace.csv, and every events.jsonl line carries the session id."""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
SESSION_ID = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}(-\d+)?")
MAX_NAME = 80


def clean_name(name: str) -> str:
    """A session name as typed: one line, at most MAX_NAME characters."""
    return " ".join(str(name).split())[:MAX_NAME]


def _now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _median(counts: Counter) -> int | None:
    total, seen = sum(counts.values()), 0
    for value in sorted(counts):
        seen += counts[value]
        if seen * 2 >= total:
            return value
    return None


class Session:
    def __init__(self, events_dir: Path, name: str = "", info: dict[str, Any] | None = None) -> None:
        folder = events_dir / "sessions"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        base, n = time.strftime("%Y-%m-%d_%H%M%S"), 1
        self.id = base
        while (folder / f"{self.id}.json").exists():  # two runs in the same second
            self.id, n = f"{base}-{n}", n + 1
        self.path = folder / f"{self.id}.json"
        self.trace_path = folder / f"{self.id}.trace.csv"
        self.started = time.monotonic()
        self.data: dict[str, Any] = {"id": self.id, "name": clean_name(name) or time.strftime("%a %d %b %Y, %H:%M"),
                                     "started": _now_iso(), "ended": None, **(info or {})}
        self.person_frames = 0
        self.named: Counter = Counter()    # person-frames named, by how (face / body / outfit)
        self.face_px: Counter = Counter()  # face widths seen, for the median
        self.visits: dict[str, dict[str, float]] = {}
        self.unknown: Counter = Counter()  # unknown sightings by kind of reason
        self.write()

    def frame(self, resolved: list[tuple[str, str] | None], face_px: list[float | None]) -> None:
        """One frame's tracks: whether each was named (and how) and its face width, if a face was seen."""
        self.person_frames += len(resolved)
        self.named.update(r[1] for r in resolved if r)
        self.face_px.update(int(px) for px in face_px if px is not None)

    def arrival(self, name: str) -> None:
        self.visits.setdefault(name, {"visits": 0, "seconds": 0.0})["visits"] += 1

    def departure(self, name: str, seconds: float) -> None:
        self.visits.setdefault(name, {"visits": 1, "seconds": 0.0})["seconds"] += seconds

    def unknown_seen(self, kind: str) -> None:
        self.unknown[kind] += 1

    def summary(self, fps: float) -> dict[str, Any]:
        named = sum(self.named.values())
        return {"visits": {n: {"visits": v["visits"], "seconds": round(v["seconds"])} for n, v in sorted(self.visits.items())},
                "unknown": dict(self.unknown.most_common()),
                "named_pct": round(100 * named / self.person_frames) if self.person_frames else None,
                "named_by": {k: round(100 * v / named) for k, v in self.named.most_common()} if named else {},
                "median_face_px": _median(self.face_px), "fps": round(fps, 1)}

    def finish(self, reason: str, frames: int, fps: float) -> dict[str, Any]:
        try:  # the dashboard may have renamed the session, or marked it Keep, while it ran
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.data["name"] = saved.get("name") or self.data["name"]
            if saved.get("keep"):
                self.data["keep"] = True
        except (OSError, ValueError):
            pass
        summary = self.summary(fps)
        self.data.update(ended=_now_iso(), duration_s=round(time.monotonic() - self.started), frames=frames,
                         exit=reason, summary=summary)
        self.write()
        return summary

    def write(self) -> None:
        try:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            tmp.replace(self.path)  # atomic: the dashboard never reads half a file
        except OSError as exc:
            log.error("could not write %s: %s", self.path, exc)


def list_sessions(events_dir: Path, limit: int = 100) -> list[dict[str, Any]]:
    """Newest first. A file that cannot be read is skipped (it is being replaced, or was hand-edited)."""
    out = []
    def order(path: Path) -> tuple[str, int]:  # "<time>-2" is newer than "<time>-1" and "<time>" (same second)
        return path.stem[:17], int(path.stem[18:] or 0) if path.stem[18:].isdigit() else 0
    for path in sorted((events_dir / "sessions").glob("*.json"), key=order, reverse=True)[:limit]:
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def update_session(events_dir: Path, session_id: str, name: str | None = None, keep: bool | None = None) -> dict[str, Any]:
    """Rename a session and/or mark it Keep (exempt from the automatic clean-up). Raises FileNotFoundError for an
    unknown id and ValueError for an empty name."""
    if not SESSION_ID.fullmatch(session_id):
        raise FileNotFoundError(session_id)
    path = events_dir / "sessions" / f"{session_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if name is not None:
        data["name"] = clean_name(name)
        if not data["name"]:
            raise ValueError("a session needs a name")
    if keep is not None:
        data["keep"] = bool(keep)
    tmp = path.with_suffix(".json.rename")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)
    return data


def purge_old(events_dir: Path, days: float, now: float | None = None) -> int:
    """Delete sessions, their traces, event lines and snapshots older than `days`, except sessions marked Keep (and
    everything belonging to them). Event lines from before sessions existed go by their own date. Returns how many
    files were deleted. Runs at each launch; 0 days = keep everything."""
    if days <= 0:
        return 0
    cutoff = (time.time() if now is None else now) - days * 86400
    folder, removed = events_dir / "sessions", 0
    kept: set[str] = set()
    for path in folder.glob("*.json"):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("keep"):
                kept.add(path.stem)
                continue
        except (OSError, ValueError):
            pass  # unreadable: judged by its age like any other
        old = [p for p in (path, folder / f"{path.stem}.trace.csv") if p.exists() and p.stat().st_mtime < cutoff]
        if path in old:  # the session file is written last (at exit), so its age is the session's age
            for p in old:
                p.unlink()
                removed += 1
    for path in folder.glob("*.trace.csv"):  # a trace whose session file is gone (killed run, or deleted by hand)
        if path.name[:-len(".trace.csv")] not in kept and not path.with_name(path.name[:-len(".trace.csv")] + ".json").exists() \
                and path.stat().st_mtime < cutoff:
            path.unlink()
            removed += 1
    log_path, keep_lines, referenced = events_dir / "events.jsonl", [], set()
    if log_path.is_file():
        dropped = 0
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
                young = dt.datetime.fromisoformat(event["ts"]).timestamp() >= cutoff
            except (ValueError, KeyError, TypeError):
                keep_lines.append(line)  # cannot tell its age: keep rather than lose it
                continue
            if young or event.get("session") in kept:
                keep_lines.append(line)
                if event.get("snapshot"):
                    referenced.add(event["snapshot"])
            else:
                dropped += 1
        if dropped:
            tmp = log_path.with_suffix(".jsonl.purge")
            tmp.write_text("".join(f"{line}\n" for line in keep_lines), encoding="utf-8")
            tmp.replace(log_path)
    for path in (events_dir / "snapshots").glob("*.jpg"):
        if path.name not in referenced and path.stat().st_mtime < cutoff:
            path.unlink()
            removed += 1
    return removed


def scrub_person(events_dir: Path, name: str) -> int:
    """Remove `name` from every session file's people list and visit summary. Returns how many files changed."""
    changed = 0
    for path in (events_dir / "sessions").glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        before = json.dumps(data)
        if name in data.get("people", []):
            data["people"].remove(name)
        (data.get("summary") or {}).get("visits", {}).pop(name, None)
        if json.dumps(data) != before:
            tmp = path.with_suffix(".json.scrub")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(path)
            changed += 1
    return changed
