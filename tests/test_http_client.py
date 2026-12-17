"""
Tests for Step 3: Shared httpx.AsyncClient in lifespan and llm_provider.py.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import app.services.router as router_module
from app.main import app, lifespan
from app.services.llm_provider import (
    GroqProvider,
    LLMProviderError,
    _post,
    vLLMProvider,
)
from app.services.router import ModelProfile


class TestLifespanHttpClient:
    async def test_lifespan_creates_and_closes_shared_http_client(self):
        with patch("app.main.redis_client") as mock_redis:
            mock_redis.aclose = AsyncMock()
            async with lifespan(app):
                client = app.state.http
                assert isinstance(client, httpx.AsyncClient)
                assert client.is_closed is False
                assert client.timeout.connect == 5.0
                assert client.timeout.read == 60.0

            assert client.is_closed is True
            mock_redis.aclose.assert_awaited_once()


class TestSharedClientInProviders:
    async def test_post_uses_provided_client(self):
        mock_resp = MagicMock()
        mock_resp.is_error = False
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post = AsyncMock(return_value=mock_resp)

        data = await _post(mock_client, "http://example.com/v1/chat/completions", {}, {"model": "m"})
        assert data["choices"][0]["message"]["content"] == "hello"
        mock_client.post.assert_awaited_once()

    async def test_post_translates_timeout_to_provider_error(self):
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))

        with pytest.raises(LLMProviderError, match="timed out"):
            await _post(mock_client, "http://example.com", {}, {})

    async def test_groq_provider_requires_client(self):
        provider = GroqProvider(model="openai/gpt-oss-20b")
        with pytest.raises(LLMProviderError, match="Shared HTTP client"):
            await provider.generate([{"role": "user", "content": "hi"}], client=None)

    async def test_vllm_provider_forwards_client(self):
        mock_resp = MagicMock()
        mock_resp.is_error = False
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "vllm reply"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post = AsyncMock(return_value=mock_resp)

        with patch("app.services.llm_provider.settings.vllm_base_url", "http://localhost:8001/v1"):
            provider = vLLMProvider()
            res = await provider.generate([{"role": "user", "content": "hi"}], client=mock_client)

        assert res.text == "vllm reply"
        assert res.total_tokens == 7
        mock_client.post.assert_awaited_once()

    async def test_router_forwards_http_client_to_provider(self):
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        fake_provider = AsyncMock()
        fake_provider.generate = AsyncMock(
            return_value=MagicMock(text="ok", model="fast-model", total_tokens=10)
        )
        registry = {
            "fast": ModelProfile("fast", "Fast", "fast-model", 8000, 0.05, fake_provider)
        }

        with patch("app.services.router.get_registry", return_value=registry):
            await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
                http_client=mock_client,
            )

        assert fake_provider.generate.call_args.kwargs["client"] is mock_client
