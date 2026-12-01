"""Small concurrency / statistics helpers shared by the pipeline.

* ``LatestSlot``  - single-item mailbox. ``put`` never blocks and overwrites an unconsumed item (stale data is dropped,
  not queued: the pipeline optimises latency, not completeness). ``get`` blocks until something *newer* than the last
  item the caller saw is available.
* ``RollingStat`` - fixed-size window of samples with mean / percentiles (no unbounded growth).
* ``RateCounter`` - events per second over a sliding window.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from typing import Deque, Generic, Optional, Tuple, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._item: Optional[T] = None
        self._seq = 0
        self._consumed_seq = 0
        self._closed = False
        self.dropped = 0              # items overwritten before anyone read them
        self.total = 0

    def put(self, item: T) -> int:
        with self._cv:
            if self._item is not None and self._seq > self._consumed_seq:
                self.dropped += 1
            self._seq += 1
            self.total += 1
            self._item = item
            self._cv.notify_all()
            return self._seq

    def get(self, last_seq: int = 0, timeout: Optional[float] = None) -> Optional[Tuple[int, T]]:
        """Newest item whose sequence number is > ``last_seq``; ``None`` on timeout or when closed with nothing new."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while self._seq <= last_seq and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cv.wait(remaining)
            if self._seq <= last_seq or self._item is None:
                return None
            self._consumed_seq = self._seq
            return self._seq, self._item

    def peek(self) -> Optional[Tuple[int, T]]:
        with self._cv:
            return None if self._item is None else (self._seq, self._item)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed


class RollingStat:
    """Window of the last ``n`` samples. Thread-safe enough for single-writer / many-reader diagnostics."""

    def __init__(self, n: int = 600) -> None:
        self._d: Deque[float] = collections.deque(maxlen=n)

    def add(self, v: float) -> None:
        self._d.append(v)

    def __len__(self) -> int:
        return len(self._d)

    def values(self) -> list:
        return list(self._d)

    @property
    def mean(self) -> float:
        d = list(self._d)
        return sum(d) / len(d) if d else float("nan")

    @property
    def last(self) -> float:
        return self._d[-1] if self._d else float("nan")

    def percentile(self, q: float) -> float:
        d = sorted(self._d)
        if not d:
            return float("nan")
        k = (len(d) - 1) * q / 100.0
        lo, hi = math.floor(k), math.ceil(k)
        return d[lo] if lo == hi else d[lo] + (d[hi] - d[lo]) * (k - lo)

    @property
    def max(self) -> float:
        return max(self._d) if self._d else float("nan")

    def summary(self) -> dict:
        return {"n": len(self._d), "mean": self.mean, "p50": self.percentile(50), "p95": self.percentile(95),
                "p99": self.percentile(99), "max": self.max}


class RateCounter:
    """Events per second over the last ``window`` seconds."""

    def __init__(self, window: float = 2.0) -> None:
        self._t: Deque[float] = collections.deque()
        self._window = window
        self.total = 0

    def tick(self, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        self._t.append(now)
        self.total += 1
        cutoff = now - self._window
        while self._t and self._t[0] < cutoff:
            self._t.popleft()

    def rate(self, now: Optional[float] = None) -> float:
        now = time.perf_counter() if now is None else now
        cutoff = now - self._window
        while self._t and self._t[0] < cutoff:
            self._t.popleft()
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0
