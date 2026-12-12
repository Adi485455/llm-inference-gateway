"""
Tests for app/core/queue.py (BoundedQueue)

Tests the two-stage admission control:
  1. Semaphore: at most N in-flight calls
  2. Queue depth: at most M waiting; beyond that → backpressure (False)
"""
import asyncio
import pytest
from app.core.queue import BoundedQueue


class TestBoundedQueueBasic:
    async def test_acquire_and_release_within_limit(self):
        q = BoundedQueue(max_concurrent=3, max_queue=10)
        result = await q.acquire()
        assert result is True
        q.release()

    async def test_waiting_starts_at_zero(self):
        q = BoundedQueue(max_concurrent=3, max_queue=10)
        assert q.waiting == 0

    async def test_max_queue_exposed(self):
        q = BoundedQueue(max_concurrent=5, max_queue=25)
        assert q.max_queue == 25

    async def test_multiple_sequential_acquires(self):
        q = BoundedQueue(max_concurrent=3, max_queue=10)
        for _ in range(3):
            assert await q.acquire() is True
        for _ in range(3):
            q.release()

    async def test_release_allows_next_acquire(self):
        q = BoundedQueue(max_concurrent=1, max_queue=5)
        await q.acquire()
        q.release()
        # After releasing, should be acquirable again
        result = await q.acquire()
        assert result is True
        q.release()


class TestBoundedQueueBackpressure:
    async def test_backpressure_when_queue_full(self):
        """
        When max_concurrent=1 and max_queue=1:
          - 1st acquire: takes the semaphore slot
          - 2nd acquire: starts waiting (queue depth = 1 = max)
          - 3rd acquire: queue is full → returns False immediately
        """
        q = BoundedQueue(max_concurrent=1, max_queue=1)

        # Take the only concurrency slot
        held = await q.acquire()
        assert held is True

        # Start a background task that will wait for the slot
        waiting_acquired = asyncio.Future()

        async def waiter():
            r = await q.acquire()
            waiting_acquired.set_result(r)

        task = asyncio.create_task(waiter())

        # Give the event loop a moment so the waiter increments _waiting
        await asyncio.sleep(0.02)

        # Now queue is full (1 waiting, max_queue=1) → should get False
        backpressure = await q.acquire()
        assert backpressure is False

        # Clean up: release slot so waiter finishes
        q.release()
        result = await waiting_acquired
        assert result is True
        q.release()
        await task

    async def test_zero_queue_depth_always_backpressures(self):
        """
        max_queue=0 means: if the semaphore is taken, the very next
        request is immediately rejected.
        """
        q = BoundedQueue(max_concurrent=1, max_queue=0)
        await q.acquire()

        result = await q.acquire()
        assert result is False

        q.release()

    async def test_concurrent_acquires_respect_semaphore(self):
        """Only max_concurrent tasks run simultaneously."""
        max_c = 3
        q = BoundedQueue(max_concurrent=max_c, max_queue=20)
        in_flight = 0
        max_seen = 0

        async def task():
            nonlocal in_flight, max_seen
            ok = await q.acquire()
            assert ok is True
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            q.release()

        await asyncio.gather(*[task() for _ in range(10)])
        assert max_seen <= max_c
