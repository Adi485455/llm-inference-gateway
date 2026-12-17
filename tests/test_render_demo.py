"""
Tests for the Render public demo (`GET /`, `POST /demo/chat`, `$PORT`, and startup seeding).
"""
import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient

import app.api.routes.demo as demo_module
import app.api.routes.health as health_module
import app.core.rate_limiter as rl_module
import app.core.security as sec_module
import app.services.cache as cache_module
import app.services.router as router_module
from app.core.config import settings
from app.core.security import hash_api_key
from app.main import app, lifespan
from app.services.llm_provider import StreamEvent
from app.services.router import ModelProfile


@pytest.fixture
async def demo_redis():
    r = fakeredis.aioredis.FakeRedis(decode_responses=True)
    rl_lock = asyncio.Lock()

    async def fake_eval(script: str, numkeys: int, key: str, *args):
        async with rl_lock:
            if "INCR" in script and "demo_ip" in key:
                limit, window = int(args[0]), int(args[1])
                cur = await r.incr(key)
                if cur == 1:
                    await r.expire(key, window)
                if cur > limit:
                    ttl = await r.ttl(key)
                    return [0, ttl if ttl >= 0 else window]
                return [1, window]
            if "DECRBY" in script:
                refund = int(args[0])
                if not await r.exists(key):
                    return 0
                return await r.decrby(key, refund)
            tokens, window, limit = int(args[0]), int(args[1]), int(args[2])
            current = int(await r.get(key) or 0)
            if current + tokens > limit:
                ttl = await r.ttl(key)
                return [current, 0, ttl if ttl >= 0 else window]
            new_val = await r.incrby(key, tokens)
            if new_val == tokens:
                await r.expire(key, window)
            ttl = await r.ttl(key)
            return [new_val, 1, ttl]

    r.eval = fake_eval  # type: ignore[method-assign]
    yield r
    await r.aclose()


class TestRenderConfigAndStartup:
    def test_dockerfile_uses_render_port_env_var(self):
        dockerfile = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text()
        assert "${PORT:-8000}" in dockerfile

    async def test_ready_and_demo_key_seeded_without_vllm(self, demo_redis):
        groq_ok = MagicMock()
        groq_ok.is_success = True
        groq_ok.status_code = 200
        groq_ok.json.return_value = {
            "data": [{"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}]
        }

        with (
            patch("app.main.redis_client", demo_redis),
            patch.object(health_module, "redis_client", demo_redis),
            patch.object(settings, "vllm_base_url", ""),
            patch.object(settings, "groq_api_key", "test-groq-key"),
            patch.object(settings, "demo_api_key", "gw_public_demo_key"),
            patch.object(settings, "demo_token_budget", 5000),
        ):
            async with lifespan(app):
                app.state.http.get = AsyncMock(return_value=groq_ok)
                raw = await demo_redis.get(f"apikey:{hash_api_key('gw_public_demo_key')}")
                assert raw is not None
                rec = json.loads(raw)
                assert rec["tenant_id"] == "public-demo"
                assert rec["status"] == "active"
                assert rec["budget"] == 5000
                assert rec["allowed_tiers"] == ["fast", "balanced"]

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    h = await client.get("/health")
                    r = await client.get("/ready")
                assert h.status_code == 200
                assert r.status_code == 200
                assert r.json()["status"] == "ready"
                assert r.json()["checks"]["llm_backend"] == "ok"

    async def test_ready_reports_clear_error_when_groq_model_unavailable(self, demo_redis):
        groq_missing = MagicMock()
        groq_missing.is_success = True
        groq_missing.status_code = 200
        groq_missing.json.return_value = {"data": [{"id": "openai/gpt-oss-20b"}]}

        with (
            patch("app.main.redis_client", demo_redis),
            patch.object(health_module, "redis_client", demo_redis),
            patch.object(settings, "vllm_base_url", ""),
            patch.object(settings, "groq_api_key", "test-groq-key"),
            patch.object(settings, "groq_model_fast", "openai/gpt-oss-20b"),
            patch.object(settings, "groq_model_balanced", "decommissioned-model-xyz"),
        ):
            async with lifespan(app):
                app.state.http.get = AsyncMock(return_value=groq_missing)
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    r = await client.get("/ready")

        assert r.status_code == 503
        body = r.json()
        assert body["status"] == "degraded"
        assert "model_not_available" in body["checks"]["llm_backend"]
        assert "decommissioned-model-xyz" in body["checks"]["llm_backend"]

    def test_router_reads_groq_model_env_vars(self):
        with (
            patch.object(settings, "groq_api_key", "test-key"),
            patch.object(settings, "vllm_base_url", ""),
            patch.object(settings, "groq_model_fast", "custom-fast-model"),
            patch.object(settings, "groq_model_balanced", "custom-balanced-model"),
        ):
            reg = router_module._build_registry()
        assert reg["fast"].model_id == "custom-fast-model"
        assert reg["balanced"].model_id == "custom-balanced-model"


class TestDemoPageSecurityAndBehavior:
    async def test_demo_page_never_leaks_secrets_and_has_required_elements(self):
        with (
            patch.object(settings, "groq_api_key", "secret-groq-xyz"),
            patch.object(settings, "admin_api_key", "secret-admin-xyz"),
            patch.object(settings, "metrics_api_key", "secret-metrics-xyz"),
            patch.object(settings, "demo_api_key", "secret-demo-xyz"),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/")

        assert resp.status_code == 200
        html = resp.text
        assert "github.com/Adi485455/llm-inference-gateway" in html
        assert "Do not enter private, sensitive, or confidential data" in html
        assert "/demo/chat" in html
        for secret in ("secret-groq-xyz", "secret-admin-xyz", "secret-metrics-xyz", "secret-demo-xyz"):
            assert secret not in html

    async def test_demo_chat_disabled_when_demo_key_unset(self):
        with patch.object(settings, "demo_api_key", ""):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post("/demo/chat", json={"message": "hi"})
        assert resp.status_code == 503

    async def test_demo_chat_rejects_high_max_tokens(self):
        with patch.object(settings, "demo_api_key", "gw_demo"):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post("/demo/chat", json={"message": "hi", "max_tokens": 500})
        assert resp.status_code == 422

    async def test_demo_chat_streams_caches_and_enforces_per_ip_limit(self, demo_redis):
        p_fast = MagicMock()

        async def ok_stream(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"Hi!"}}]}', content="Hi!")
            yield StreamEvent(raw_data='{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}')
            yield StreamEvent(raw_data="[DONE]", done=True)

        p_fast.generate_stream = ok_stream
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_fast)}

        with (
            patch("app.main.redis_client", demo_redis),
            patch.object(sec_module, "redis_client", demo_redis),
            patch.object(cache_module, "redis_client", demo_redis),
            patch.object(rl_module, "redis_client", demo_redis),
            patch.object(demo_module, "redis_client", demo_redis),
            patch.object(router_module, "get_registry", return_value=registry),
            patch.object(settings, "demo_api_key", "gw_demo_secret"),
            patch.object(settings, "demo_token_budget", 5000),
            patch.object(settings, "demo_rpm_limit", 2),
        ):
            async with (
                lifespan(app),
                AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
            ):
                # Req 1 from IP 1.2.3.4 -> cache MISS
                r1 = await client.post(
                    "/demo/chat",
                    headers={"X-Forwarded-For": "1.2.3.4"},
                    json={"message": "Explain caching"},
                )
                assert r1.status_code == 200
                assert r1.headers["x-cache-status"] == "MISS"
                assert r1.headers["x-tier-used"] == "fast"
                assert "Hi!" in r1.text

                # Req 2 from IP 1.2.3.4 -> cache HIT
                r2 = await client.post(
                    "/demo/chat",
                    headers={"X-Forwarded-For": "1.2.3.4"},
                    json={"message": "Explain caching"},
                )
                assert r2.status_code == 200
                assert r2.headers["x-cache-status"] == "HIT"

                # Req 3 from IP 1.2.3.4 -> exceeds demo_rpm_limit=2 -> HTTP 429
                r3 = await client.post(
                    "/demo/chat",
                    headers={"X-Forwarded-For": "1.2.3.4"},
                    json={"message": "Another prompt"},
                )
                assert r3.status_code == 429

                # Different IP 5.6.7.8 -> still allowed (200)
                r4 = await client.post(
                    "/demo/chat",
                    headers={"X-Forwarded-For": "5.6.7.8"},
                    json={"message": "Explain caching"},
                )
                assert r4.status_code == 200
