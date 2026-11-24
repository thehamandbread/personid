"""Arrival events: local jsonl log + snapshot, and an ntfy push with per-person cooldown."""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

from .config import NotifyCfg

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, cfg: NotifyCfg, events_dir: Path) -> None:
        self.cfg = cfg
        self.events_dir = events_dir
        (events_dir / "snapshots").mkdir(mode=0o700, parents=True, exist_ok=True)  # faces: owner-only
        self._purge()
        self._last_push: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ntfy")
        if not cfg.topic:
            log.warning("notify.topic is empty: phone notifications are OFF (events are still logged)")

    def _purge(self) -> None:
        if self.cfg.retention_days <= 0:
            return
        cutoff = time.time() - self.cfg.retention_days * 86400
        for path in (self.events_dir / "snapshots").glob("*.jpg"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    log.info("deleted old snapshot %s", path.name)
            except OSError as exc:
                log.error("could not delete %s: %s", path, exc)

    def arrival(self, name: str, track_id: int, matched_by: str, image: np.ndarray) -> None:
        """`image` should already be cropped to the arriving person (no bystanders)."""
        now = dt.datetime.now().astimezone()
        snapshot = self.events_dir / "snapshots" / f"{now:%Y%m%d-%H%M%S}_{name}_{track_id}.jpg"
        if not cv2.imwrite(str(snapshot), image):
            log.error("could not write snapshot %s", snapshot)
            snapshot = None
        event = {"ts": now.isoformat(timespec="seconds"), "person": name, "track": track_id,
                 "matched_by": matched_by, "snapshot": snapshot.name if snapshot else None}
        with (self.events_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
        log.info("ARRIVAL %s (track %d, by %s)", name, track_id, matched_by)
        self._push(name, snapshot)

    def _push(self, name: str, snapshot: Path | None) -> None:
        if not self.cfg.topic:
            return
        mono = time.monotonic()
        if mono - self._last_push.get(name, -1e12) < self.cfg.cooldown_s:
            log.info("push for %s suppressed by cooldown", name)
            return
        self._last_push[name] = mono
        attach = snapshot if self.cfg.snapshot_push else None
        self._pool.submit(self._send, name, attach)

    def _send(self, name: str, attach: Path | None) -> None:
        url = f"{self.cfg.server.rstrip('/')}/{self.cfg.topic}"
        message = f"{self.cfg.aliases.get(name, name)} is here"
        try:
            if attach is None:
                response = requests.post(url, data=message.encode("utf-8"), timeout=10)
            else:
                # shortcut: header text is latin-1 only; non-latin names become '?' (Phase 5: RFC 2047).
                headers = {"Filename": "snapshot.jpg",
                           "Message": message.encode("latin-1", "replace").decode("latin-1")}
                with attach.open("rb") as handle:
                    response = requests.put(url, data=handle, headers=headers, timeout=20)
            response.raise_for_status()
        except Exception:  # runs in a pool thread: anything uncaught would vanish silently
            log.exception("ntfy push for %s failed", name)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
