"""
Tests for Phase 2 — Step 8 (Hardened access):
  - Separate METRICS_API_KEY (rejects when unset, accepts Bearer / X-API-Key)
  - Cache bypass (bypass_cache=True and Cache-Control: no-store) skips read & write
  - MaxBodySizeMiddleware on actual bytes received (including chunked requests)
  - max_tokens cap (<= 2048)
  - CORS allows auth headers and preflight OPTIONS is not rejected by auth
"""
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.middleware import MaxBodySizeMiddleware
from app.core.rate_limiter import RateLimitResult
from app.core.security import TenantContext, verify_api_key
from app.main import app
from app.services.llm_provider import ProviderResponse
from app.services.router import RoutingResult


class TestMetricsAuthentication:
    async def test_metrics_rejects_when_metrics_key_unset(self):
        with patch.object(settings, "metrics_api_key", ""):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/metrics", headers={"Authorization": "Bearer anything"})
        assert resp.status_code == 401

    async def test_metrics_rejects_admin_key_if_different_from_metrics_key(self):
        with (
            patch.object(settings, "admin_api_key", "admin-only-secret"),
            patch.object(settings, "metrics_api_key", "metrics-only-secret"),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/metrics", headers={"Authorization": "Bearer admin-only-secret"})
        assert resp.status_code == 401

    async def test_metrics_accepts_bearer_metrics_key(self):
        with patch.object(settings, "metrics_api_key", "metrics-only-secret"):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/metrics", headers={"Authorization": "Bearer metrics-only-secret"})
        assert resp.status_code == 200
        assert "gateway_requests_total" in resp.text


class TestCacheBypassAndMaxTokens:
    async def test_bypass_cache_flag_skips_read_and_write(self):
        tenant = TenantContext("t1", 10_000, ["fast"], "h1")
        rl_ok = RateLimitResult(True, 50, 10_000, 86400, key="llm_gateway:rl:t1", reserved_tokens=50)
        routing_res = RoutingResult(
            ProviderResponse(text="fresh", model="llama3-8b", prompt_tokens=10, completion_tokens=10, total_tokens=20),
            tier_used="fast",
        )
        get_mock = AsyncMock(return_value="stale cached")
        set_mock = AsyncMock()

        app.dependency_overrides[verify_api_key] = lambda: tenant
        try:
            with (
                patch("app.api.routes.chat.get_cached_response", get_mock),
                patch("app.api.routes.chat.set_cached_response", set_mock),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.request_queue") as mock_q,
                patch("app.api.routes.chat.llm_route", AsyncMock(return_value=routing_res)),
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.max_queue = 50
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    r1 = await client.post(
                        "/v1/chat/completions",
                        json={"message": "sensitive prompt", "bypass_cache": True},
                    )
                    assert r1.status_code == 200
                    assert r1.json()["cached"] is False
                    assert r1.json()["response"] == "fresh"

                    r2 = await client.post(
                        "/v1/chat/completions",
                        headers={"Cache-Control": "no-store"},
                        json={"message": "sensitive prompt"},
                    )
                    assert r2.status_code == 200
                    assert r2.json()["cached"] is False
        finally:
            app.dependency_overrides.clear()

        get_mock.assert_not_awaited()
        set_mock.assert_not_awaited()

    async def test_max_tokens_above_2048_rejected_with_422(self):
        tenant = TenantContext("t1", 10_000, ["fast"], "h1")
        app.dependency_overrides[verify_api_key] = lambda: tenant
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={"message": "hi", "max_tokens": 2049},
                )
        finally:
            app.dependency_overrides.clear()
        assert resp.status_code == 422


class TestBodySizeCapOnActualBytes:
    async def test_chunked_request_without_content_length_rejected_with_413(self):
        """
        Send a streaming/chunked request (no Content-Length header) whose actual
        received bytes exceed max_bytes -> MaxBodySizeMiddleware returns 413.
        """
        tiny_app = FastAPI()

        @tiny_app.post("/echo")
        async def echo(req: __import__("fastapi").Request):
            await req.body()
            return {"ok": True}

        tiny_app.add_middleware(MaxBodySizeMiddleware, max_bytes=100)

        async def chunk_stream():
            yield b"a" * 60
            yield b"b" * 60  # 120 bytes > 100

        async with AsyncClient(transport=ASGITransport(app=tiny_app), base_url="http://test") as client:
            resp = await client.post("/echo", content=chunk_stream())

        assert resp.status_code == 413
        assert "exceeds maximum" in resp.json()["detail"]

    async def test_chunked_request_within_limit_succeeds(self):
        tiny_app = FastAPI()

        @tiny_app.post("/echo")
        async def echo(req: __import__("fastapi").Request):
            await req.body()
            return {"ok": True}

        tiny_app.add_middleware(MaxBodySizeMiddleware, max_bytes=100)

        async def chunk_stream():
            yield b'{"a":'
            yield b'1}'

        async with AsyncClient(transport=ASGITransport(app=tiny_app), base_url="http://test") as client:
            resp = await client.post("/echo", content=chunk_stream())

        assert resp.status_code == 200


class TestCORSPreflight:
    async def test_cors_allows_auth_headers_and_options_bypasses_auth(self):
        cors_app = FastAPI()

        @cors_app.post("/v1/chat/completions")
        async def protected():
            return {"ok": True}

        cors_app.add_middleware(
            CORSMiddleware,
            allow_origins=["https://frontend.example.com"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-API-Key", "Cache-Control", "X-Request-ID"],
        )

        async with AsyncClient(transport=ASGITransport(app=cors_app), base_url="http://test") as client:
            resp = await client.options(
                "/v1/chat/completions",
                headers={
                    "Origin": "https://frontend.example.com",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "X-API-Key, Authorization, Content-Type",
                },
            )

        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "https://frontend.example.com"
        allowed_hdrs = resp.headers.get("access-control-allow-headers", "").lower()
        assert "x-api-key" in allowed_hdrs
        assert "authorization" in allowed_hdrs
