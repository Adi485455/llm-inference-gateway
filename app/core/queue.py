"""
Bounded request queue with backpressure.

The gateway enforces two limits:
  1. max_concurrent_requests – at most N vLLM calls are in-flight at once.
  2. max_queue_depth         – at most M additional requests may wait.

When both limits are saturated the caller receives HTTP 429 immediately,
keeping latency stable under load instead of letting the queue grow
without bound and causing timeouts across the board.
"""

import asyncio
import logging

from app.core.config import settings

logger = logging.getLogger(__name__)


class BoundedQueue:
    """
    A thin wrapper around asyncio.Semaphore that adds an explicit queue-depth
    counter so we can apply backpressure before the event loop starts
    accumulating thousands of coroutines.
    """

    def __init__(self, max_concurrent: int, max_queue: int) -> None:
        self._sem = asyncio.Semaphore(max_concurrent)
        self._max_queue = max_queue
        self._waiting = 0
        self._lock = asyncio.Lock()

    @property
    def waiting(self) -> int:
        return self._waiting

    @property
    def max_queue(self) -> int:
        return self._max_queue

    async def acquire(self) -> bool:
        """
        Try to enter the queue.

        Returns True  → caller acquired a slot and must call release().
        Returns False → queue is full; caller should respond with 429.
        """
        async with self._lock:
            if self._waiting >= self._max_queue:
                logger.warning(
                    "Queue full (%d/%d waiting) – rejecting request",
                    self._waiting,
                    self._max_queue,
                )
                return False
            self._waiting += 1

        # Block here until a semaphore slot is free (bounded by the caller's
        # asyncio.wait_for timeout, so we never wait forever).
        await self._sem.acquire()

        async with self._lock:
            self._waiting -= 1

        return True

    def release(self) -> None:
        self._sem.release()


def per_replica_limits(
    max_concurrent: int,
    max_queue: int,
    replica_count: int,
) -> tuple[int, int]:
    """Divide cluster-wide concurrency and queue limits evenly across replicas."""
    replicas = max(1, replica_count)
    return max(1, max_concurrent // replicas), max(1, max_queue // replicas)


_per_replica_concurrent, _per_replica_queue = per_replica_limits(
    settings.max_concurrent_requests,
    settings.max_queue_depth,
    settings.replica_count,
)

# Module-level singleton used by the chat route
request_queue = BoundedQueue(
    max_concurrent=_per_replica_concurrent,
    max_queue=_per_replica_queue,
)
