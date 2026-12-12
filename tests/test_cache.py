"""
Tests for app/services/cache.py

Covers:
  - Cache key determinism and sensitivity to parameter changes
  - Redis GET/SET happy path (mocked Redis)
  - Graceful degradation when Redis raises exceptions
"""
import pytest
from unittest.mock import AsyncMock, patch
from app.services.cache import generate_cache_key, get_cached_response, set_cached_response


class TestGenerateCacheKey:
    def test_same_inputs_produce_same_key(self):
        messages = [{"role": "user", "content": "What is Redis?"}]
        k1 = generate_cache_key("llama3-8b", messages, 0.7, 256)
        k2 = generate_cache_key("llama3-8b", messages, 0.7, 256)
        assert k1 == k2

    def test_key_has_expected_prefix(self):
        key = generate_cache_key("m", [{"role": "user", "content": "hi"}], 0.7, 100)
        assert key.startswith("llm_gateway:cache:")

    def test_different_model_different_key(self):
        messages = [{"role": "user", "content": "hi"}]
        k1 = generate_cache_key("llama3-8b", messages, 0.7, 256)
        k2 = generate_cache_key("llama3-70b", messages, 0.7, 256)
        assert k1 != k2

    def test_different_message_different_key(self):
        k1 = generate_cache_key("m", [{"role": "user", "content": "hello"}], 0.7, 256)
        k2 = generate_cache_key("m", [{"role": "user", "content": "world"}], 0.7, 256)
        assert k1 != k2

    def test_different_temperature_different_key(self):
        messages = [{"role": "user", "content": "hi"}]
        k1 = generate_cache_key("m", messages, 0.0, 256)
        k2 = generate_cache_key("m", messages, 1.0, 256)
        assert k1 != k2

    def test_different_max_tokens_different_key(self):
        messages = [{"role": "user", "content": "hi"}]
        k1 = generate_cache_key("m", messages, 0.7, 256)
        k2 = generate_cache_key("m", messages, 0.7, 512)
        assert k1 != k2

    def test_key_is_string(self):
        key = generate_cache_key("m", [{"role": "user", "content": "hi"}], 0.7, 100)
        assert isinstance(key, str)

    def test_key_contains_sha256_hex(self):
        key = generate_cache_key("m", [{"role": "user", "content": "hi"}], 0.7, 100)
        # SHA-256 hex is 64 chars; key ends with it
        hex_part = key.split(":")[-1]
        assert len(hex_part) == 64
        assert all(c in "0123456789abcdef" for c in hex_part)

    def test_system_prompt_changes_key(self):
        """A different system prompt must produce a different cache key."""
        msgs_a = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "hi"},
        ]
        msgs_b = [
            {"role": "system", "content": "Be verbose."},
            {"role": "user", "content": "hi"},
        ]
        k1 = generate_cache_key("m", msgs_a, 0.7, 256)
        k2 = generate_cache_key("m", msgs_b, 0.7, 256)
        assert k1 != k2


class TestCacheRedisOperations:
    async def test_get_returns_none_on_cache_miss(self, mock_redis):
        mock_redis.get = AsyncMock(return_value=None)
        with patch("app.services.cache.redis_client", mock_redis):
            result = await get_cached_response("some-key")
        assert result is None

    async def test_get_returns_string_on_cache_hit(self, mock_redis):
        mock_redis.get = AsyncMock(return_value="cached response text")
        with patch("app.services.cache.redis_client", mock_redis):
            result = await get_cached_response("some-key")
        assert result == "cached response text"

    async def test_set_calls_redis_set_with_ttl(self, mock_redis):
        with patch("app.services.cache.redis_client", mock_redis):
            await set_cached_response("some-key", "my response")
        mock_redis.set.assert_awaited_once()
        call_args = mock_redis.set.call_args
        assert call_args[0][0] == "some-key"
        assert call_args[0][1] == "my response"
        assert "ex" in call_args[1]  # TTL kwarg

    async def test_get_gracefully_handles_redis_error(self, mock_redis):
        """Cache miss on Redis error — should not raise."""
        mock_redis.get = AsyncMock(side_effect=Exception("Redis connection refused"))
        with patch("app.services.cache.redis_client", mock_redis):
            result = await get_cached_response("some-key")
        assert result is None

    async def test_set_gracefully_handles_redis_error(self, mock_redis):
        """Should not raise when Redis SET fails."""
        mock_redis.set = AsyncMock(side_effect=Exception("Redis write failed"))
        with patch("app.services.cache.redis_client", mock_redis):
            # Must not raise
            await set_cached_response("some-key", "response")
