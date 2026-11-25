"""Subprocess management for the dashboard. The detection engine is one long-running process with its own native
video window; jobs are short sequential commands whose stdout ends in a JSON result and whose stderr is progress.
Running them as subprocesses keeps GPU or camera crashes out of the dashboard and reuses the tested CLI commands."""
from __future__ import annotations

import json
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PROGRESS_RE = re.compile(r"progress (\d+)%")
LOG_LINES = 300


class Busy(RuntimeError):
    pass


class Managed:
    """One subprocess: stderr lines are kept (last LOG_LINES), stdout is collected, stop() is graceful."""

    def __init__(self, cmd: list[str], cwd: Path) -> None:
        self.cmd, self.cwd = cmd, cwd
        self.lines: deque[str] = deque(maxlen=LOG_LINES)
        self.stdout: list[str] = []
        self.proc: subprocess.Popen | None = None
        self._threads: list[threading.Thread] = []

    def start(self) -> "Managed":
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     bufsize=1, start_new_session=True)
        for stream, sink in ((self.proc.stderr, self.lines.append), (self.proc.stdout, self.stdout.append)):
            thread = threading.Thread(target=self._pump, args=(stream, sink), daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    @staticmethod
    def _pump(stream: Any, sink: Callable[[str], None]) -> None:
        for line in stream:
            sink(line.rstrip("\n"))

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def exit_code(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def wait(self, timeout: float | None = None) -> int | None:
        if self.proc is None:
            return None
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        for thread in self._threads:
            thread.join(timeout=2)
        return code

    def stop(self, grace: float = 10.0) -> int | None:
        """SIGINT (the clean shutdown path: camera restored, presence written), then terminate, then kill."""
        if not self.running:
            return self.exit_code
        for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            try:
                self.proc.send_signal(sig)
            except ProcessLookupError:
                break
            if self.wait(wait) is not None:
                break
        return self.exit_code


@dataclass(frozen=True)
class Step:
    label: str
    cmd: list[str]
    person: str = ""


@dataclass
class Job:
    id: int
    label: str
    steps: list[Step]
    state: str = "queued"  # queued | running | done | failed | cancelled
    percent: int = 0
    step: int = 0
    lines: deque = field(default_factory=lambda: deque(maxlen=LOG_LINES))
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    started: float = 0.0
    ended: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "state": self.state, "percent": self.percent,
                "step": self.step + 1, "steps": len(self.steps), "step_label": self.steps[min(self.step, len(self.steps) - 1)].label,
                "lines": list(self.lines)[-80:], "results": self.results, "error": self.error,
                "seconds": round((self.ended or time.time()) - self.started, 1) if self.started else 0.0}


def parse_result(stdout: list[str]) -> dict[str, Any] | None:
    """The last line of stdout that is a JSON object, or None."""
    for line in reversed(stdout):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


class JobRunner:
    """Runs one job at a time, its steps in order. A step that prints a JSON result counts as having worked even if its
    exit code is 1 (that means 'photos are not healthy', not 'crashed'); a step with no result is a failure."""

    def __init__(self, cwd: Path, on_done: Callable[[Job], None] | None = None) -> None:
        self.cwd, self.on_done = cwd, on_done
        self.job: Job | None = None
        self._ids = 0
        self._lock = threading.Lock()
        self._current: Managed | None = None
        self._cancel = threading.Event()

    def submit(self, label: str, steps: list[Step]) -> Job:
        with self._lock:
            if self.job is not None and self.job.state in ("queued", "running"):
                raise Busy("another job is still running")
            self._ids += 1
            self.job = Job(self._ids, label, steps)
            self._cancel.clear()
        threading.Thread(target=self._run, args=(self.job,), daemon=True, name=f"job-{self._ids}").start()
        return self.job

    def busy_with(self) -> set[str]:
        job = self.job
        return {s.person for s in job.steps} if job is not None and job.state in ("queued", "running") else set()

    def cancel(self) -> bool:
        job = self.job
        if job is None or job.state not in ("queued", "running"):
            return False
        self._cancel.set()
        if self._current is not None:
            self._current.stop(grace=3.0)
        return True

    def _run(self, job: Job) -> None:
        job.state, job.started = "running", time.time()
        try:
            for index, step in enumerate(job.steps):
                if self._cancel.is_set():  # cancelled between steps: do not start the next one
                    job.state = "cancelled"
                    return
                job.step = index
                job.lines.append(f"== {step.label}")
                managed = self._current = Managed(step.cmd, self.cwd).start()
                while managed.running and not self._cancel.is_set():
                    for line in list(managed.lines)[-5:]:
                        match = PROGRESS_RE.search(line)
                        if match:
                            job.percent = int((index + int(match.group(1)) / 100) / len(job.steps) * 100)
                    time.sleep(0.2)
                if self._cancel.is_set():
                    managed.stop(grace=3.0)  # never report "cancelled" while the step is still running and writing files
                    job.lines.extend(managed.lines)
                    job.state = "cancelled"
                    return
                managed.wait(30)
                job.lines.extend(managed.lines)
                result = parse_result(managed.stdout)
                if result is None:
                    tail = [ln for ln in managed.lines if ln.strip()][-3:]
                    job.state, job.error = "failed", f"{step.label} failed: " + (" | ".join(tail) or f"exit code {managed.exit_code}")
                    return
                result["person"] = result.get("person") or step.person
                job.results.append(result)
                job.percent = int((index + 1) / len(job.steps) * 100)
            job.state = "done"
        except Exception as exc:  # a bug here must show up in the job, not kill the worker thread silently
            job.state, job.error = "failed", f"internal error: {exc}"
        finally:
            job.ended = time.time()
            self._current = None
            if self.on_done is not None:
                try:
                    self.on_done(job)
                except Exception as exc:  # never let a bookkeeping bug hide the job's own outcome
                    job.lines.append(f"(after-job bookkeeping failed: {exc})")
