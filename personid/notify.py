"""Arrival/departure events: local jsonl log + snapshot, and an ntfy push with cooldown, retry and rate-limit handling."""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

from .config import NotifyCfg
from .session import purge_old

log = logging.getLogger(__name__)
RETRY_DELAYS = (1.0, 3.0)    # seconds to wait before the 2nd and 3rd attempt
MAX_RETRY_AFTER = 30.0       # a server asking for a longer wait than this: drop the push instead of stalling the queue


def header_value(text: str) -> str:
    """HTTP header values are ASCII: anything else becomes ONE RFC 2047 encoded word (ntfy decodes it).
    Built by hand because email.header folds long values onto two lines, which `requests` rejects."""
    if text.isascii():
        return text
    return "=?UTF-8?B?" + base64.b64encode(text.encode("utf-8")).decode("ascii") + "?="


class Notifier:
    def __init__(self, cfg: NotifyCfg, events_dir: Path, sleep: Callable[[float], None] | None = None,
                 session: str | None = None) -> None:
        self.cfg = cfg
        self.events_dir = events_dir
        self.session = session  # every event line names the run it came from (see session.py)
        self._stop = threading.Event()  # set by close(): retries stop waiting and give up
        self._sleep = sleep or self._stop.wait
        (events_dir / "snapshots").mkdir(mode=0o700, parents=True, exist_ok=True)  # faces: owner-only
        self._purge()
        self._last_push: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ntfy")
        if not cfg.topic:
            log.warning("notify.topic is empty: phone notifications are OFF (events are still logged)")

    def _purge(self) -> None:
        try:
            removed = purge_old(self.events_dir, self.cfg.retention_days)
        except OSError as exc:  # clean-up trouble must not stop detection
            log.error("could not clean up old logs: %s", exc)
            return
        if removed:
            log.info("deleted %d log file(s) older than %g days (sessions marked Keep are kept)", removed, self.cfg.retention_days)

    def record(self, event: str, **fields: object) -> None:
        """One line in events.jsonl. Fields naming an enrolled person go under "person" (`personid remove` scrubs by it)."""
        line = {"ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "event": event}
        if self.session:
            line["session"] = self.session
        line.update(fields)
        try:
            with (self.events_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line) + "\n")
        except OSError as exc:  # a full disk must not stop detection
            log.error("could not write the event log: %s", exc)

    def _snapshot(self, label: str, track_id: int, image: np.ndarray) -> Path | None:
        snapshot = self.events_dir / "snapshots" / f"{dt.datetime.now():%Y%m%d-%H%M%S}_{label}_{track_id}.jpg"
        if image.size == 0 or not cv2.imwrite(str(snapshot), image):
            log.error("could not write snapshot %s", snapshot)
            return None
        return snapshot

    def arrival(self, name: str, track_id: int, matched_by: str, image: np.ndarray,
                here_now: Sequence[str] = (), details: dict | None = None) -> None:
        """`image` should already be cropped to the arriving person (no bystanders). `here_now` lists everyone
        present (including `name`) and is added to the push as the "who's here" summary. `details`: how sure, how
        long it took (see cli.track_details), added to the event line."""
        snapshot = self._snapshot(name, track_id, image)
        self.record("arrival", person=name, track=track_id, matched_by=matched_by,
                    snapshot=snapshot.name if snapshot else None, **(details or {}))
        log.info("ARRIVAL %s (track %d, by %s); here now: %s", name, track_id, matched_by, ", ".join(here_now) or name)
        if matched_by != "outfit":  # no face, so no liveness check: a phone video of someone's back must not buzz a phone
            self._push(name, snapshot, here_now)

    def unknown(self, track_id: int, image: np.ndarray, reason: str, **details: object) -> None:
        """Someone the camera kept seeing but could not name, and why. The snapshot label starts with "-", which no
        person name can, so `personid remove` never mistakes it for a person's snapshot."""
        snapshot = self._snapshot("-unknown", track_id, image)
        self.record("unknown", track=track_id, reason=reason, snapshot=snapshot.name if snapshot else None, **details)
        log.info("UNKNOWN track %d: %s", track_id, reason)

    def departure(self, name: str, visit_s: float | None = None) -> None:
        """Logged locally only: nobody wants a phone buzz for every departure."""
        self.record("departure", person=name, **({} if visit_s is None else {"visit_s": round(visit_s)}))
        log.info("DEPARTURE %s", name)

    def message(self, name: str, here_now: Sequence[str] = ()) -> str:
        label = self.cfg.aliases.get(name, name)
        others = [self.cfg.aliases.get(n, n) for n in here_now if n != name]
        return f"{label} is here" + (f" (also here: {', '.join(others)})" if others else "")

    def _push(self, name: str, snapshot: Path | None, here_now: Sequence[str]) -> None:
        if not self.cfg.topic:
            return
        mono = time.monotonic()
        if mono - self._last_push.get(name, -1e12) < self.cfg.cooldown_s:
            log.info("push for %s suppressed by cooldown", name)
            return
        attach = snapshot if self.cfg.snapshot_push else None
        self._pool.submit(self._send, name, self.message(name, here_now), attach)

    def _send(self, name: str, message: str, attach: Path | None) -> bool:
        url = f"{self.cfg.server.rstrip('/')}/{self.cfg.topic}"

        def request() -> requests.Response:
            if attach is None:
                return requests.post(url, data=message.encode("utf-8"), timeout=(5, 10))
            headers = {"Filename": "snapshot.jpg", "Message": header_value(message)}
            with attach.open("rb") as handle:  # reopened per attempt: a retry needs a fresh file position
                return requests.put(url, data=handle, headers=headers, timeout=(5, 20))
        try:
            delivered = self.deliver(request, name)
            if delivered:  # a failed or dropped push must not silence the person for the cooldown period
                self._last_push[name] = time.monotonic()
            return delivered
        except Exception:  # runs in a pool thread: anything uncaught would vanish silently
            log.exception("ntfy push for %s failed", name)
            return False

    def deliver(self, request: Callable[[], requests.Response], label: str) -> bool:
        """Run `request`, retrying network errors, HTTP 5xx and HTTP 429 (honouring Retry-After).
        Other 4xx answers (bad topic, auth) are not retried: they would fail the same way every time."""
        attempts = len(RETRY_DELAYS) + 1
        for attempt in range(attempts):
            wait: float | None = RETRY_DELAYS[attempt] if attempt < len(RETRY_DELAYS) else None
            try:
                response = request()
            except (requests.ConnectionError, requests.Timeout) as exc:
                reason = f"network error: {exc}"
            else:
                if response.ok:
                    return True
                if response.status_code == 429:
                    asked = _retry_after(response)
                    if asked is not None and asked > MAX_RETRY_AFTER:
                        log.error("ntfy rate limit for %s: server asks for %.0f s, dropping this push", label, asked)
                        return False
                    wait = None if wait is None else (asked if asked is not None else wait)
                    reason = "rate limited (HTTP 429)"
                elif response.status_code >= 500:
                    reason = f"server error (HTTP {response.status_code})"
                else:
                    log.error("ntfy rejected the push for %s (HTTP %d): not retrying", label, response.status_code)
                    return False
            if wait is None:
                log.error("ntfy push for %s failed after %d attempts: %s", label, attempts, reason)
                return False
            log.warning("ntfy push for %s: %s; retrying in %.0f s", label, reason, wait)
            self._sleep(wait)
            if self._stop.is_set():
                log.warning("ntfy push for %s abandoned: shutting down", label)
                return False
        return False

    def close(self) -> None:
        """Stop retrying and drop queued pushes; only a request already on the wire (<= 15 s) is waited for."""
        self._stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)


def _retry_after(response: requests.Response) -> float | None:
    try:
        return max(0.0, float(response.headers.get("Retry-After", "")))
    except ValueError:
        return None  # missing, or an HTTP-date form we do not parse: fall back to the normal backoff
