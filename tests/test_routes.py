"""
HTTP endpoint tests for app/api/routes/chat.py, health.py, and metrics.py.

Includes Step 5 token accounting tests:
  - Cache hit skips reservation completely
  - Success reserves estimated tokens and settles actual tokens
  - Provider error (502) and timeout (504) settle with 0 (full refund)
  - Concurrent requests near the limit never exceed the budget
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.rate_limiter import RateLimitResult
from app.core.security import TenantContext, verify_admin_key, verify_api_key
from app.services.llm_provider import LLMProviderError, ProviderResponse
from app.services.router import RoutingResult

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rl_ok() -> RateLimitResult:
    return RateLimitResult(
        accepted=True, tokens_used=100, tokens_limit=10000, reset_in_seconds=86400,
        key="llm_gateway:rl:test", reserved_tokens=100, failed_open=False,
    )


@pytest.fixture
def rl_exceeded() -> RateLimitResult:
    return RateLimitResult(
        accepted=False, tokens_used=10000, tokens_limit=10000, reset_in_seconds=3600,
        key="llm_gateway:rl:test", reserved_tokens=0, failed_open=False,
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
    from app.main import app

    app.dependency_overrides[verify_api_key] = lambda: TenantContext(
        tenant_id="test-tenant",
        budget=10_000,
        allowed_tiers=["fast", "balanced", "powerful"],
        key_hash="test-hash",
    )
    app.dependency_overrides[verify_admin_key] = lambda: "test-admin-secret-key"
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


# ---------------------------------------------------------------------------
# /v1/chat/completions
# ---------------------------------------------------------------------------

class TestChatEndpoint:
    async def test_successful_completion_reserves_and_settles_actual(self, app_client, rl_ok, routing_result):
        settle_mock = AsyncMock(return_value=rl_ok)
        reserve_mock = AsyncMock(return_value=rl_ok)
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", reserve_mock),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_result)),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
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
        assert body["cached"] is False
        assert "rate_limit" in body
        assert "latency_ms" in body
        reserve_mock.assert_awaited_once()
        # routing_result.response.total_tokens == 40
        assert settle_mock.call_args[0][1] == 40

    async def test_cache_hit_does_not_reserve_tokens(self, app_client, rl_ok):
        reserve_mock = AsyncMock(return_value=rl_ok)
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value="cached answer")),
            patch("app.api.routes.chat.reserve_tokens", reserve_mock),
            patch("app.api.routes.chat.get_current_usage", AsyncMock(return_value=rl_ok)),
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
        reserve_mock.assert_not_awaited()

    async def test_rate_limit_exceeded_returns_429(self, app_client, rl_exceeded):
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_exceeded)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi"},
                )

        assert resp.status_code == 429
        assert "token_budget_exceeded" in resp.json()["detail"]["error"]

    async def test_queue_full_refunds_reserved_tokens(self, app_client, rl_ok):
        settle_mock = AsyncMock(return_value=rl_ok)
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
            patch("app.api.routes.chat.request_queue") as mock_q,
        ):
            mock_q.acquire = AsyncMock(return_value=False)
            mock_q.max_queue = 50
            mock_q.waiting = 50

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hi"},
                )

        assert resp.status_code == 429
        # Full refund: actual_tokens = 0
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 0

    async def test_provider_error_returns_502_and_refunds_tokens(self, app_client, rl_ok):
        settle_mock = AsyncMock(return_value=rl_ok)
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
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
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 0

    async def test_timeout_returns_504_and_refunds_tokens(self, app_client, rl_ok):
        settle_mock = AsyncMock(return_value=rl_ok)
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(side_effect=TimeoutError())),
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

        assert resp.status_code == 504
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 0

    async def test_cancellation_or_disconnect_still_settles_reservation(self, app_client, rl_ok):
        """Real asyncio task cancellation (e.g. client disconnect) must still settle with 0 (refund)."""
        from fastapi import Response as FastAPIResponse
        from starlette.requests import Request as StarletteRequest

        from app.api.routes.chat import chat_completion
        from app.schemas.chat import ChatRequest

        settled_calls: list[int] = []
        started = asyncio.Event()

        async def slow_route(*args, **kwargs):
            started.set()
            await asyncio.sleep(5.0)
            return None  # pragma: no cover

        async def slow_settle(reservation, actual):
            # Yield once to prove asyncio.shield lets settlement finish even after cancel
            await asyncio.sleep(0.01)
            settled_calls.append(actual)
            return rl_ok

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [],
            "app": app_client,
        }
        raw_req = StarletteRequest(scope)
        resp_obj = FastAPIResponse()

        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", slow_settle),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", slow_route),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            task = asyncio.create_task(
                chat_completion(
                    request=ChatRequest(message="hi"),
                    raw_request=raw_req,
                    response=resp_obj,
                    tenant=TenantContext(
                        tenant_id="test-tenant",
                        budget=10_000,
                        allowed_tiers=["fast", "balanced", "powerful"],
                        key_hash="test-hash",
                    ),
                )
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # Give shielded settlement task a tick to finish if needed
        await asyncio.sleep(0.02)
        assert settled_calls == [0]
        mock_q.release.assert_called_once()

    async def test_missing_usage_charges_estimate_not_zero(self, app_client, rl_ok):
        """Successful response with usage=None (or total_tokens=0) must charge an estimate, never 0."""
        settle_mock = AsyncMock(return_value=rl_ok)
        no_usage_resp = RoutingResult(
            response=ProviderResponse(
                text="This is a generated answer of reasonable length.",
                model="llama3-8b-8192",
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
            ),
            tier_used="fast",
            fallback_count=0,
        )

        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=no_usage_resp)),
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
                    json={"message": "Explain token estimation briefly."},
                )

        assert resp.status_code == 200
        settle_mock.assert_awaited_once()
        charged = settle_mock.call_args[0][1]
        assert charged > 0

    async def test_concurrent_requests_near_budget_limit(self, app_client, routing_result):
        """
        Simulate 5 concurrent requests against an atomic budget of 1,050 tokens
        where each request estimates ~520 tokens (allows at most 2 concurrent
        reservations, rejects the other 3 with 429, and settles actual 40 tokens).
        """
        lock = asyncio.Lock()
        state = {"used": 0, "limit": 1050}

        async def atomic_reserve(
            tenant_id: str, estimated: int, budget: int | None = None
        ) -> RateLimitResult:
            async with lock:
                if state["used"] + estimated > state["limit"]:
                    return RateLimitResult(
                        accepted=False, tokens_used=state["used"], tokens_limit=state["limit"],
                        reset_in_seconds=86400, key="llm_gateway:rl:concurrent",
                        reserved_tokens=0, failed_open=False,
                    )
                state["used"] += estimated
                return RateLimitResult(
                    accepted=True, tokens_used=state["used"], tokens_limit=state["limit"],
                    reset_in_seconds=86400, key="llm_gateway:rl:concurrent",
                    reserved_tokens=estimated, failed_open=False,
                )

        async def atomic_settle(reservation: RateLimitResult, actual: int) -> RateLimitResult:
            async with lock:
                refund = reservation.reserved_tokens - actual
                state["used"] -= refund
                return RateLimitResult(
                    accepted=True, tokens_used=state["used"], tokens_limit=state["limit"],
                    reset_in_seconds=86400, key=reservation.key,
                    reserved_tokens=actual, failed_open=False,
                )

        async def slow_llm_route(*args, **kwargs):
            await asyncio.sleep(0.03)
            return routing_result

        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", atomic_reserve),
            patch("app.api.routes.chat.settle_tokens", atomic_settle),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", slow_llm_route),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.max_queue = 50
            mock_q.waiting = 0

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                responses = await asyncio.gather(*[
                    client.post(
                        "/v1/chat/completions",
                        headers=HEADERS,
                        json={"message": f"unique prompt {i}", "max_tokens": 500},
                    )
                    for i in range(5)
                ])

        statuses = sorted(r.status_code for r in responses)
        assert statuses == [200, 200, 429, 429, 429]
        # 2 succeeded * 40 actual tokens each = 80 total used
        assert state["used"] == 80

    async def test_response_includes_rate_limit_headers(self, app_client, rl_ok, routing_result):
        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_result)),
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
        captured = {}

        async def fake_route(
            messages, temperature, max_tokens, model_hint=None, http_client=None, allowed_tiers=None
        ):
            captured["hint"] = model_hint
            return routing_result

        with (
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", fake_route),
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


# ---------------------------------------------------------------------------
# /admin/metrics & /admin/my-usage
# ---------------------------------------------------------------------------

class TestAdminEndpoints:
    async def test_metrics_returns_200(self, app_client):
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            resp = await client.get("/admin/metrics", headers=HEADERS)
        assert resp.status_code == 200
        body = resp.json()
        assert "counters" in body
        assert "latency_seconds" in body
        assert "cache_hit_rate" in body
        assert "queue" in body

    async def test_my_usage_returns_budget_info(self, app_client):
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
