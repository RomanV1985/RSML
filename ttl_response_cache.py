from __future__ import annotations

import threading
import time
from typing import Any


class TtlResponseCache:

    def __init__(self, ttl_sec: float, max_keys: int) -> None:
        self.ttl_sec = ttl_sec
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}

    def _drop_dead(self, now: float) -> None:
        dead_keys = [k for (k, (until, _)) in self._store.items() if until <= now]
        for k in dead_keys:
            del self._store[k]

    def get(self, key: str) -> dict[str, Any] | None:
        if self.ttl_sec <= 0:
            return None
        now = time.time()
        with self._lock:
            self._drop_dead(now)
            hit = self._store.get(key)
            if not hit:
                return None
            until, body = hit
            if until <= now:
                del self._store[key]
                return None
            return dict(body)

    def set(self, key: str, body: dict[str, Any]) -> None:
        if self.ttl_sec <= 0:
            return
        now = time.time()
        until = now + self.ttl_sec
        with self._lock:
            self._drop_dead(now)
            while len(self._store) >= self.max_keys and self._store:
                self._store.pop(next(iter(self._store)))
            self._store[key] = (until, dict(body))
