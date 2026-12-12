"""
Tests for app/core/rate_limiter.py

Redis calls are mocked so tests run without a live Redis.
Tests verify:
  - consume_tokens within budget → accepted=True, correct usage
  - consume_tokens over budget → accepted=False
  - Graceful fail-open when Redis raises an exception
  - preflight_check delegates correctly
  - get_current_usage reads without consuming
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.core.rate_limiter as rl_module
from app.core.rate_limiter import (
    RateLimitResult,
    consume_tokens,
    get_current_usage,
    preflight_check,
    reserve_tokens,
    settle_tokens,
)


class TestRateLimitResult:
    def test_tokens_remaining_calculation(self):
        r = RateLimitResult(accepted=True, tokens_used=3000, tokens_limit=10000, reset_in_seconds=3600)
        assert r.tokens_remaining == 7000

    def test_tokens_remaining_never_negative(self):
        r = RateLimitResult(accepted=False, tokens_used=15000, tokens_limit=10000, reset_in_seconds=3600)
        assert r.tokens_remaining == 0

    def test_pct_used_calculation(self):
        r = RateLimitResult(accepted=True, tokens_used=8000, tokens_limit=10000, reset_in_seconds=3600)
        assert r.pct_used == pytest.approx(0.8)

    def test_warning_true_at_threshold(self):
        r = RateLimitResult(accepted=True, tokens_used=8000, tokens_limit=10000, reset_in_seconds=3600)
        # Default threshold is 0.80
        assert r.warning is True

    def test_warning_false_below_threshold(self):
        r = RateLimitResult(accepted=True, tokens_used=7999, tokens_limit=10000, reset_in_seconds=3600)
        assert r.warning is False

    def test_zero_limit_pct_used_is_zero(self):
        r = RateLimitResult(accepted=True, tokens_used=0, tokens_limit=0, reset_in_seconds=0)
        assert r.pct_used == 0.0

    def test_reset_at_is_in_future(self):
        import time
        r = RateLimitResult(accepted=True, tokens_used=0, tokens_limit=1000, reset_in_seconds=3600)
        assert r.reset_at > time.time()


class TestConsumeTokens:
    async def test_accepted_within_budget(self, mock_redis):
        # eval returns [used=500, accepted=1, ttl=86400]
        mock_redis.eval = AsyncMock(return_value=[500, 1, 86400])
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await consume_tokens("test-api-key", 500)
        assert result.accepted is True
        assert result.tokens_used == 500

    async def test_rejected_over_budget(self, mock_redis):
        # eval returns [used=10000, accepted=0, ttl=3600] (over limit)
        mock_redis.eval = AsyncMock(return_value=[10000, 0, 3600])
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await consume_tokens("test-api-key", 500)
        assert result.accepted is False

    async def test_fail_open_on_redis_error(self, mock_redis):
        """When Redis fails, request is ALLOWED (fail-open policy)."""
        mock_redis.eval = AsyncMock(side_effect=Exception("Redis down"))
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await consume_tokens("test-api-key", 100)
        assert result.accepted is True  # fail-open

    async def test_uses_lua_eval_for_atomicity(self, mock_redis):
        """Verifies the atomic Lua path is used (not GET + INCRBY)."""
        mock_redis.eval = AsyncMock(return_value=[100, 1, 86400])
        with patch.object(rl_module, "redis_client", mock_redis):
            await consume_tokens("key", 100)
        mock_redis.eval.assert_awaited_once()
        # Should NOT call GET or INCRBY separately
        assert not hasattr(mock_redis, "incrby") or not mock_redis.incrby.called

    async def test_key_is_hashed(self, mock_redis):
        """The raw API key must never reach Redis as a key."""
        mock_redis.eval = AsyncMock(return_value=[100, 1, 86400])
        with patch.object(rl_module, "redis_client", mock_redis):
            await consume_tokens("my-secret-api-key", 100)
        called_key = mock_redis.eval.call_args[0][2]  # KEYS[1] = 3rd positional arg
        assert "my-secret-api-key" not in called_key
        assert called_key.startswith("llm_gateway:rl:")

    async def test_tokens_remaining_reported_correctly(self, mock_redis):
        mock_redis.eval = AsyncMock(return_value=[2500, 1, 86000])
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await consume_tokens("key", 2500)
        # limit=10000 (from env), used=2500
        assert result.tokens_remaining == 10000 - 2500


class TestPreflightCheck:
    async def test_delegates_to_consume_tokens(self, mock_redis):
        mock_redis.eval = AsyncMock(return_value=[300, 1, 86400])
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await preflight_check("key", 300)
        assert result.accepted is True


class TestGetCurrentUsage:
    async def test_returns_usage_without_consuming(self, mock_redis):
        pipe = MagicMock()
        pipe.get = MagicMock(return_value=pipe)
        pipe.ttl = MagicMock(return_value=pipe)
        pipe.execute = AsyncMock(return_value=[b"5000", 43200])
        mock_redis.pipeline = MagicMock(return_value=pipe)

        with patch.object(rl_module, "redis_client", mock_redis):
            result = await get_current_usage("key")

        assert result.tokens_used == 5000
        assert result.tokens_remaining == 10000 - 5000
        # eval (consume) must NOT be called
        mock_redis.eval.assert_not_awaited()

    async def test_returns_zero_usage_on_redis_error(self, mock_redis):
        mock_redis.pipeline = MagicMock(side_effect=Exception("pipe error"))
        with patch.object(rl_module, "redis_client", mock_redis):
            result = await get_current_usage("key")
        assert result.tokens_used == 0
        assert result.accepted is True


class TestReserveAndSettle:
    async def test_reserve_captures_key_and_reserved_tokens(self, mock_redis):
        mock_redis.eval = AsyncMock(return_value=[500, 1, 86400])
        with patch.object(rl_module, "redis_client", mock_redis):
            res = await reserve_tokens("my-key", 500)
        assert res.accepted is True
        assert res.reserved_tokens == 500
        assert res.failed_open is False
        assert res.key.startswith("llm_gateway:rl:")

    async def test_reserve_fail_open_marks_flag(self, mock_redis):
        mock_redis.eval = AsyncMock(side_effect=Exception("Redis down"))
        with patch.object(rl_module, "redis_client", mock_redis):
            res = await reserve_tokens("my-key", 500)
        assert res.accepted is True
        assert res.failed_open is True

    async def test_settle_skips_when_failed_open(self, mock_redis):
        res = RateLimitResult(
            accepted=True, tokens_used=0, tokens_limit=10000, reset_in_seconds=86400,
            key="llm_gateway:rl:abc", reserved_tokens=500, failed_open=True,
        )
        with patch.object(rl_module, "redis_client", mock_redis):
            settled = await settle_tokens(res, 100)
        mock_redis.eval.assert_not_awaited()
        assert settled is res

    async def test_settle_refunds_full_amount_when_actual_is_zero(self, mock_redis):
        mock_redis.eval = AsyncMock(return_value=0)
        res = RateLimitResult(
            accepted=True, tokens_used=500, tokens_limit=10000, reset_in_seconds=86400,
            key="llm_gateway:rl:abc", reserved_tokens=500, failed_open=False,
        )
        with patch.object(rl_module, "redis_client", mock_redis):
            settled = await settle_tokens(res, 0)
        # ARGV[1] = reserved - actual = 500 - 0 = 500
        call_args = mock_redis.eval.call_args[0]
        assert call_args[2] == "llm_gateway:rl:abc"
        assert call_args[3] == 500
        assert settled.tokens_used == 0

    async def test_settle_partial_refund_when_actual_less_than_reserved(self, mock_redis):
        mock_redis.eval = AsyncMock(return_value=120)
        res = RateLimitResult(
            accepted=True, tokens_used=500, tokens_limit=10000, reset_in_seconds=86400,
            key="llm_gateway:rl:abc", reserved_tokens=500, failed_open=False,
        )
        with patch.object(rl_module, "redis_client", mock_redis):
            settled = await settle_tokens(res, 120)
        # ARGV[1] = 500 - 120 = 380
        assert mock_redis.eval.call_args[0][3] == 380
        assert settled.tokens_used == 120
        assert settled.tokens_remaining == 10000 - 120

    async def test_settle_skips_redis_when_exact_match(self, mock_redis):
        res = RateLimitResult(
            accepted=True, tokens_used=500, tokens_limit=10000, reset_in_seconds=86400,
            key="llm_gateway:rl:abc", reserved_tokens=500, failed_open=False,
        )
        with patch.object(rl_module, "redis_client", mock_redis):
            settled = await settle_tokens(res, 500)
        mock_redis.eval.assert_not_awaited()
        assert settled is res
