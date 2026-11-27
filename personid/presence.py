"""Who is here right now: arrivals, departures, and a small JSON file other commands can read.

A person is "here" from the first frame a track resolves to them until they have not been seen for
`timeout_s`. Only the transition absent -> here is an arrival (so a track lost and recreated 5 seconds later
is not a second arrival), and here -> absent is a departure.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)
PRESENCE_FILE = "presence.json"
STALE_AFTER_S = 30.0  # `personid here` calls the data stale if the running process has not refreshed it this long


def _now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


class Presence:
    def __init__(self, timeout_s: float, path: Path | None, heartbeat_s: float = 10.0) -> None:
        self.timeout_s, self.path, self.heartbeat_s = timeout_s, path, heartbeat_s
        self._last_seen: dict[str, float] = {}  # name -> monotonic time last seen; membership means "here"
        self._since: dict[str, str] = {}
        self._arrived: dict[str, float] = {}     # name -> monotonic arrival time
        self.last_visit: dict[str, float] = {}   # name -> seconds from arrival to last seen, for the latest departure
        self._last_write = -1e12

    def update(self, seen: set[str], now: float) -> tuple[list[str], list[str]]:
        """Record who was visible this frame. Returns (arrived, left), each sorted."""
        arrived = sorted(n for n in seen if n not in self._last_seen)
        for name in arrived:
            self._since[name] = _now_iso()
            self._arrived[name] = now
        for name in seen:
            self._last_seen[name] = now
        left = sorted(n for n, t in self._last_seen.items() if n not in seen and now - t > self.timeout_s)
        for name in left:
            self.last_visit[name] = self._last_seen[name] - self._arrived.pop(name, self._last_seen[name])
            del self._last_seen[name], self._since[name]
        if arrived or left or now - self._last_write >= self.heartbeat_s:
            self._write(now, running=True)
        return arrived, left

    def forget(self, name: str) -> None:
        """Remove `name` from "here" without a departure (they were switched off, not seen leaving)."""
        if self._last_seen.pop(name, None) is not None:
            self._since.pop(name, None)
            self._arrived.pop(name, None)
            self._write(self._last_write, running=True)

    def open_visits(self) -> dict[str, float]:
        """Seconds from arrival to last seen for everyone still here (at exit: visits that never got a departure)."""
        return {n: t - self._arrived.get(n, t) for n, t in self._last_seen.items()}

    def here(self) -> list[str]:
        return sorted(self._last_seen)

    def stop(self) -> None:
        self._last_seen.clear()
        self._since.clear()
        self._arrived.clear()
        self._write(self._last_write, running=False)

    def _write(self, now: float, running: bool) -> None:
        self._last_write = now
        if self.path is None:
            return
        payload = {"running": running, "updated": _now_iso(),
                   "here": [{"name": n, "since": self._since[n]} for n in self.here()]}
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.path)  # atomic: a reader never sees half a file
        except OSError as exc:
            log.error("could not write %s: %s", self.path, exc)  # retried at the next heartbeat, not every frame


def describe_presence(path: Path, now: dt.datetime | None = None) -> tuple[str, bool]:
    """Text for `personid here` and whether the data is current."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"No presence data at {path}. Start `personid run` first.", False
    now = now or dt.datetime.now().astimezone()
    age = (now - dt.datetime.fromisoformat(data["updated"])).total_seconds()
    people = [f"{p['name']} (since {dt.datetime.fromisoformat(p['since']):%H:%M})" for p in data["here"]]
    if not data.get("running") or age > STALE_AFTER_S:
        last = ", ".join(people) or "nobody"
        return f"personid is not running (last update {int(age)} s ago). Last known: {last}.", False
    return (f"Here now ({len(people)}): " + ", ".join(people)) if people else "Nobody is here.", True
