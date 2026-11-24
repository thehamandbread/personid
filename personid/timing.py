"""Per-stage wall-clock timing. NULL_TIMER is a no-op so the live loop pays nothing."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import ContextManager, Iterator


class StageTimer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)  # stage -> milliseconds

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append((time.perf_counter() - start) * 1000.0)

    def clear(self) -> None:
        self.samples.clear()


class _NullTimer:
    def stage(self, name: str) -> ContextManager[None]:
        return nullcontext()


NULL_TIMER = _NullTimer()
