"""
Tests for Phase 2 observability features:
  - RequestIDMiddleware (X-Request-ID header + ContextVar)
  - RequestIDFilter (injects request_id into LogRecord)
  - Prometheus /metrics endpoint
  - /admin/metrics circuit_breakers field
"""
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.middleware import RequestIDFilter, _request_id_ctx
from app.core.rate_limiter import RateLimitResult
from app.core.security import TenantContext, verify_admin_key, verify_api_key, verify_metrics_key
from app.services.llm_provider import ProviderResponse
from app.services.router import RoutingResult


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
    app.dependency_overrides[verify_metrics_key] = lambda: "test-metrics-secret-key"
    yield app
    app.dependency_overrides.clear()


HEADERS = {"X-API-Key": "test-secret-key-for-tests", "Content-Type": "application/json"}


class TestRequestIDMiddlewareAndLogging:
    async def test_health_returns_x_request_id_header(self, app_client):
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            r1 = await client.get("/health")
            r2 = await client.get("/health")

        assert "x-request-id" in r1.headers
        assert len(r1.headers["x-request-id"]) == 8
        assert r1.headers["x-request-id"] != r2.headers["x-request-id"]

    def test_request_id_filter_injects_context_value(self):
        filt = RequestIDFilter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="hello", args=(), exc_info=None,
        )
        token = _request_id_ctx.set("deadbeef")
        try:
            assert filt.filter(record) is True
            assert record.request_id == "deadbeef"
        finally:
            _request_id_ctx.reset(token)

        # Outside request context, falls back to "-"
        record2 = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="hello", args=(), exc_info=None,
        )
        assert filt.filter(record2) is True
        assert record2.request_id == "-"


class TestPrometheusMetricsEndpoint:
    async def test_prometheus_metrics_endpoint_returns_text_format(self, app_client):
        async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
            resp = await client.get("/metrics")

        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
        body = resp.text
        assert "gateway_requests_total" in body
        assert "gateway_request_duration_seconds" in body
        assert "gateway_queue_depth" in body

    async def test_chat_request_updates_prometheus_and_admin_metrics(self, app_client):
        rl_ok = RateLimitResult(accepted=True, tokens_used=40, tokens_limit=10000, reset_in_seconds=86400)
        routing_res = RoutingResult(
            response=ProviderResponse(
                text="ok", model="llama3-8b-8192",
                prompt_tokens=10, completion_tokens=10, total_tokens=20,
            ),
            tier_used="fast",
            fallback_count=0,
        )
        with (
            patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
            patch("app.api.routes.chat.request_queue") as mock_q,
            patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_res)),
            patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
            patch("app.api.routes.chat.set_cached_response", AsyncMock()),
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.waiting = 0
            mock_q.max_queue = 50

            async with AsyncClient(transport=ASGITransport(app=app_client), base_url="http://test") as client:
                chat_resp = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"message": "hello prometheus"},
                )
                assert chat_resp.status_code == 200
                assert "x-request-id" in chat_resp.headers

                prom_resp = await client.get("/metrics")
                assert prom_resp.status_code == 200
                assert 'gateway_requests_total{cached="false",status="200",tier="fast"}' in prom_resp.text

                admin_resp = await client.get("/admin/metrics", headers=HEADERS)
                assert admin_resp.status_code == 200
                assert "circuit_breakers" in admin_resp.json()
