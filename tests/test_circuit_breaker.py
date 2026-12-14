"""
Tests for app/core/circuit_breaker.py and its integration with app/services/router.py.

Covers:
  - CLOSED -> OPEN transition at failure_threshold
  - OPEN rejects attempts before recovery_timeout
  - OPEN -> HALF_OPEN transition after recovery_timeout
  - HALF_OPEN -> CLOSED on probe success
  - HALF_OPEN -> OPEN on probe failure
  - Success resets consecutive failure count in CLOSED
  - Router skips OPEN breaker immediately without calling provider
  - Router trips breaker on consecutive LLMProviderError failures
"""
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

import app.services.router as router_module
from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    all_breaker_snapshots,
    get_breaker,
)
from app.services.llm_provider import LLMProviderError, ProviderResponse
from app.services.router import ModelProfile


@pytest.fixture(autouse=True)
def local_breaker_mode():
    """Force local fallback in unit tests so live Redis keys never leak between runs."""
    offline_redis = AsyncMock()
    offline_redis.eval = AsyncMock(side_effect=ConnectionError("offline unit test"))
    with patch("app.core.circuit_breaker.redis_client", offline_redis):
        yield


class TestCircuitBreakerUnit:
    async def test_starts_closed(self):
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=10.0)
        assert cb.state == CircuitState.CLOSED
        assert cb.is_open is False
        assert await cb.can_attempt() is True

    async def test_trips_open_after_threshold(self):
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=10.0)
        await cb.record_failure()
        await cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        await cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.is_open is True
        assert await cb.can_attempt() is False

    async def test_success_resets_failure_count(self):
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=10.0)
        await cb.record_failure()
        await cb.record_failure()
        await cb.record_success()
        assert cb.snapshot()["failure_count"] == 0
        # Need 3 fresh failures to open again
        await cb.record_failure()
        await cb.record_failure()
        assert cb.state == CircuitState.CLOSED

    async def test_open_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.05)
        await cb.record_failure()
        await cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert await cb.can_attempt() is False

        await asyncio.sleep(0.06)
        assert await cb.can_attempt() is True
        assert cb.state == CircuitState.HALF_OPEN

    async def test_half_open_probe_success_closes_circuit(self):
        cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.02)
        await cb.record_failure()
        await cb.record_failure()
        await asyncio.sleep(0.03)
        assert await cb.can_attempt() is True
        assert cb.state == CircuitState.HALF_OPEN

        await cb.record_success()
        assert cb.state == CircuitState.CLOSED
        assert cb.snapshot()["failure_count"] == 0

    async def test_half_open_probe_failure_reopens_circuit(self):
        cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=0.02)
        await cb.record_failure()
        await cb.record_failure()
        await asyncio.sleep(0.03)
        assert await cb.can_attempt() is True

        await cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert await cb.can_attempt() is False

    async def test_snapshot_contains_expected_fields(self):
        cb = get_breaker("snap_test")
        snap = cb.snapshot()
        assert snap["state"] == "closed"
        assert snap["failure_count"] == 0
        assert "snap_test" in all_breaker_snapshots()


class TestRouterCircuitBreakerIntegration:
    async def test_router_skips_open_breaker_without_calling_provider(self):
        fast_provider = AsyncMock()
        fast_provider.generate = AsyncMock(
            side_effect=LLMProviderError("should not be called")
        )
        balanced_provider = AsyncMock()
        balanced_provider.generate = AsyncMock(
            return_value=ProviderResponse(
                text="from balanced", model="llama3-70b-8192",
                prompt_tokens=10, completion_tokens=10, total_tokens=20,
            )
        )
        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, fast_provider),
            "balanced": ModelProfile("balanced", "Balanced", "llama3-70b", 8000, 0.59, balanced_provider),
        }

        # Trip fast's circuit breaker manually
        fast_breaker = get_breaker("fast")
        for _ in range(fast_breaker.failure_threshold):
            await fast_breaker.record_failure()
        assert fast_breaker.is_open is True

        with patch("app.services.router.get_registry", return_value=registry):
            result = await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
            )

        assert result.tier_used == "balanced"
        assert result.fallback_count == 1
        fast_provider.generate.assert_not_awaited()
        balanced_provider.generate.assert_awaited_once()

    async def test_router_trips_breaker_after_repeated_failures(self):
        fast_provider = AsyncMock()
        fast_provider.generate = AsyncMock(side_effect=LLMProviderError("503"))
        balanced_provider = AsyncMock()
        balanced_provider.generate = AsyncMock(
            return_value=ProviderResponse(text="ok", model="llama3-70b", total_tokens=10)
        )
        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, fast_provider),
            "balanced": ModelProfile("balanced", "Balanced", "llama3-70b", 8000, 0.59, balanced_provider),
        }

        with patch("app.services.router.get_registry", return_value=registry):
            for _ in range(5):
                await router_module.route(
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.7,
                    max_tokens=100,
                )

        assert get_breaker("fast").is_open is True
        assert fast_provider.generate.await_count == 5

        # 6th call skips fast completely
        with patch("app.services.router.get_registry", return_value=registry):
            await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
            )
        assert fast_provider.generate.await_count == 5
