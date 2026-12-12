"""
HTTP endpoint tests for app/api/routes/chat.py and app/api/routes/health.py

Uses FastAPI dependency overrides and patches to avoid real network/Redis calls.
"""
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

from app.services.llm_provider import ProviderResponse, LLMProviderError
from app.services.router import RoutingResult
from app.core.security import verify_api_key
from app.core.rate_limiter import RateLimitResult


# ---------------------------------------------------------------------------
# Shared fixtures for this module
# ---------------------------------------------------------------------------

@pytest.fixture
def rl_ok() -> RateLimitResult:
    """A passing rate-limit result with plenty of budget remaining."""
    return RateLimitResult(
        accepted=True, tokens_used=100, tokens_limit=10000, reset_in_seconds=86400,
    )


@pytest.fixture
def rl_exceeded() -> RateLimitResult:
    """A failing rate-limit result (budget exhausted)."""
    return RateLimitResult(
        accepted=False, tokens_used=10000, tokens_limit=10000, reset_in_seconds=3600,
    )


@pytest.fixture
def routing_result(mock_provider_response) -> RoutingResult:
    return RoutingResult(
        response=mock_provider_response,
        tier_used="fast",
        fallback_count=0,
    )


@pytest.fixture
def app_client():
    """
    FastAPI TestClient with:
      • verify_api_key dependency overridden (no real key needed)
    """
    import os
    os.environ.setdefault("GATEWAY_API_KEY", "test-secret-key-for-tests")
    os.environ.setdefault("GROQ_API_KEY", "fake-groq-key-for-tests")

    from app.main import app

    # Override the auth dependency to always pass
    app.dependency_overrides[verify_api_key] = lambda: "test-secret-key-for-tests"
    yield app
    app.dependency_overrides.clear()


HEADERS = {"X-API-Key": "test-secret-key-for-tests", "Content-Type": "application/json"}


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    async def test_health_returns_200(self, app_client):
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    async def test_health_no_auth_required(self, app_client):
        """Health endpoint must be publicly accessible."""
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# /v1/chat/completions
# ---------------------------------------------------------------------------

class TestChatEndpoint:
    async def test_successful_completion(self, app_client, rl_ok, routing_result):
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_result)),
            patch("app.api.routes.chat.consume_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "What is asyncio?"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert "response" in body
        assert body["cached"] is False
        assert "rate_limit" in body
        assert "latency_ms" in body

    async def test_cache_hit_returns_cached_field(self, app_client, rl_ok):
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value="cached answer")),
        ):
            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "What is asyncio?"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert body["cached"] is True
        assert body["response"] == "cached answer"

    async def test_rate_limit_exceeded_returns_429(self, app_client, rl_exceeded):
        with patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_exceeded)):
            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi"},
                )

        assert resp.status_code == 429
        body = resp.json()
        assert "token_budget_exceeded" in body["detail"]["error"]

    async def test_queue_full_returns_429(self, app_client, rl_ok):
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
        ):
            mock_q.acquire = AsyncMock(return_value=False)  # queue full
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi"},
                )

        assert resp.status_code == 429

    async def test_provider_error_returns_502(self, app_client, rl_ok):
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(side_effect=LLMProviderError("backend down"))),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi"},
                )

        assert resp.status_code == 502

    async def test_response_includes_rate_limit_headers(self, app_client, rl_ok, routing_result):
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_result)),
            patch("app.api.routes.chat.consume_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "What is Redis?"},
                )

        assert "x-ratelimit-limit" in resp.headers
        assert "x-ratelimit-remaining" in resp.headers
        assert "x-ratelimit-reset" in resp.headers

    async def test_model_hint_passed_to_router(self, app_client, rl_ok, routing_result):
        """The `model` field in the request is forwarded to the router."""
        captured = {}

        async def fake_route(messages, temperature, max_tokens, model_hint=None, http_client=None):
            captured["hint"] = model_hint
            return routing_result

        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", fake_route),
            patch("app.api.routes.chat.consume_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi", "model": "balanced"},
                )

        assert captured["hint"] == "balanced"

    async def test_messages_list_accepted(self, app_client, rl_ok, routing_result):
        """The OpenAI-style messages[] list should be accepted."""
        with (
            patch("app.api.routes.chat.preflight_check", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_result)),
            patch("app.api.routes.chat.consume_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={
                        "messages": [
                            {"role": "system", "content": "Be concise."},
                            {"role": "user", "content": "What is Redis?"},
                        ]
                    },
                )

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# /admin/metrics
# ---------------------------------------------------------------------------

class TestMetricsEndpoint:
    async def test_metrics_returns_200(self, app_client):
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            resp = await client.get("/admin/metrics", headers=HEADERS)
        assert resp.status_code == 200
        body = resp.json()
        assert "counters" in body
        assert "latency_seconds" in body
        assert "cache_hit_rate" in body
        assert "queue" in body


# ---------------------------------------------------------------------------
# /admin/my-usage
# ---------------------------------------------------------------------------

class TestMyUsageEndpoint:
    async def test_my_usage_returns_budget_info(self, app_client):
        from app.core.rate_limiter import RateLimitResult
        mock_rl = RateLimitResult(
            accepted=True, tokens_used=2500, tokens_limit=10000, reset_in_seconds=43200
        )
        with patch("app.api.routes.metrics.get_current_usage", AsyncMock(return_value=mock_rl)):
            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.get("/admin/my-usage", headers=HEADERS)

        assert resp.status_code == 200
        body = resp.json()
        assert body["token_budget"]["used"] == 2500
        assert body["token_budget"]["remaining"] == 7500
