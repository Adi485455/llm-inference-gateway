"""
Per-provider circuit breaker.

A circuit breaker prevents the router from repeatedly calling a provider that
is known to be failing. It has three states:

  CLOSED   – normal; all requests pass through.
  OPEN     – too many consecutive errors; requests are blocked immediately.
             After `recovery_timeout` seconds the breaker moves to HALF_OPEN.
  HALF_OPEN – one "probe" request is allowed through.
             Success → CLOSED (reset failure count).
             Failure → OPEN again (reset timer).

Why this matters for the project
─────────────────────────────────
Without a circuit breaker, every request in the router's fallback chain
waits for the full provider timeout before giving up. With a circuit breaker,
a known-failing provider is skipped instantly — keeping P95 latency stable
even when one backend is down.

This is the textbook pattern used in production microservices (Martin Fowler,
Netflix Hystrix, resilience4j). Knowing it and having implemented it is a
strong interview talking point.

Design choices
──────────────
• In-memory (not Redis): state is per-process which is correct for single-node.
  For multi-process deployments, Redis INCR + EXPIRE per provider key would
  make the state shared — that's the Phase 3 upgrade.
• asyncio.Lock for thread-safety inside the async event loop.
• Conservative recovery: half-open → open on ANY failure (not just threshold).
"""

import asyncio
import logging
import time
from enum import Enum

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """
    Async circuit breaker for a single LLM provider.

    Args
    ────
    name              – Provider name (used in logs and metrics).
    failure_threshold – Consecutive failures before opening the circuit.
    recovery_timeout  – Seconds to wait in OPEN before trying HALF_OPEN.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._state == CircuitState.OPEN

    async def can_attempt(self) -> bool:
        """
        Returns True if the caller is allowed to attempt a request.

        CLOSED    → always True
        HALF_OPEN → True (one probe allowed)
        OPEN      → True only if recovery_timeout has elapsed (→ HALF_OPEN)
                    False otherwise
        """
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                elapsed = time.monotonic() - (self._opened_at or 0)
                if elapsed >= self.recovery_timeout:
                    logger.info(
                        "CircuitBreaker[%s] OPEN → HALF_OPEN after %.0fs",
                        self.name,
                        elapsed,
                    )
                    self._state = CircuitState.HALF_OPEN
                    return True
                return False

            # HALF_OPEN: allow the probe
            return True

    async def record_success(self) -> None:
        """Call after a successful provider call → reset to CLOSED."""
        async with self._lock:
            if self._state != CircuitState.CLOSED:
                logger.info(
                    "CircuitBreaker[%s] %s → CLOSED (success)",
                    self.name,
                    self._state.value,
                )
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None

    async def record_failure(self) -> None:
        """Call after a failed provider call → may open the circuit."""
        async with self._lock:
            self._failure_count += 1

            if self._state == CircuitState.HALF_OPEN:
                # Any failure in half-open → back to open
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "CircuitBreaker[%s] HALF_OPEN → OPEN (probe failed)",
                    self.name,
                )
                return

            if (
                self._state == CircuitState.CLOSED
                and self._failure_count >= self.failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "CircuitBreaker[%s] CLOSED → OPEN after %d consecutive failures",
                    self.name,
                    self._failure_count,
                )

    def snapshot(self) -> dict:
        """Return current state for the metrics endpoint."""
        return {
            "state": self._state.value,
            "failure_count": self._failure_count,
            "opened_at": self._opened_at,
        }


# ---------------------------------------------------------------------------
# Registry — one breaker per provider alias
# ---------------------------------------------------------------------------

_breakers: dict[str, CircuitBreaker] = {}


def get_breaker(alias: str) -> CircuitBreaker:
    """Get or create the circuit breaker for a provider alias."""
    if alias not in _breakers:
        _breakers[alias] = CircuitBreaker(
            name=alias,
            failure_threshold=5,
            recovery_timeout=30.0,
        )
    return _breakers[alias]


def all_breaker_snapshots() -> dict[str, dict]:
    return {alias: cb.snapshot() for alias, cb in _breakers.items()}
