"""
In-process metrics store.

Tracks:
  - Request counters (total, cache hits, cache misses, errors, rejected, rate-limited)
  - Per-request latency samples → P50 / P95 / P99
  - Total tokens generated (for throughput monitoring)
  - Fallback activations (how often the router fell back to a secondary model)
"""

import asyncio
import logging
from collections import Counter, deque
from typing import Any

logger = logging.getLogger(__name__)


class GatewayMetrics:
    def __init__(self, max_samples: int = 10_000) -> None:
        self._lock = asyncio.Lock()
        self._counters: Counter = Counter()
        # Bounded ring buffer: percentiles describe the most recent 10,000 requests
        self._latency_samples: deque[float] = deque(maxlen=max_samples)

    # ------------------------------------------------------------------
    # Writers
    # ------------------------------------------------------------------

    async def increment(self, name: str, by: int = 1) -> None:
        async with self._lock:
            self._counters[name] += by

    async def record_latency(self, seconds: float) -> None:
        async with self._lock:
            self._latency_samples.append(seconds)
            self._counters["completed_requests"] += 1

    # ------------------------------------------------------------------
    # Readers
    # ------------------------------------------------------------------

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            counters = dict(self._counters)
            samples = sorted(self._latency_samples)

        n = len(samples)
        avg = sum(samples) / n if n else 0.0

        def percentile(p: float) -> float:
            if not samples:
                return 0.0
            idx = min(int(p / 100 * n), n - 1)
            return round(samples[idx], 4)

        total = counters.get("total_requests", 0)
        hits = counters.get("cache_hits", 0)
        hit_rate = round(hits / total, 4) if total else 0.0

        return {
            "counters": counters,
            "cache_hit_rate": hit_rate,
            "latency_seconds": {
                "p50": percentile(50),
                "p95": percentile(95),
                "p99": percentile(99),
                "avg": round(avg, 4),
                "samples": n,
            },
        }


metrics = GatewayMetrics()
