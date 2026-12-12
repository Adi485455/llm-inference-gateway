"""
Tests for Step 7: Per-tenant API keys, admin key enforcement,
failover allowed_tiers filtering, cross-tenant isolation, and key rotation.
"""
import json
from unittest.mock import AsyncMock, patch

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient

import app.core.rate_limiter as rl_module
import app.core.security as sec_module
import app.services.cache as cache_module
import app.services.router as router_module
from app.core.config import settings
from app.core.rate_limiter import get_current_usage, reserve_tokens
from app.main import app
from app.services.llm_provider import LLMProviderError, ProviderResponse
from app.services.router import ModelProfile
from scripts.manage_keys import create_key, revoke_key, rotate_key


@pytest.fixture
async def fake_redis():
    r = fakeredis.aioredis.FakeRedis(decode_responses=True)
    # fakeredis without `lupa` does not implement EVAL; attach an atomic
    # Python implementation of _LUA_CONSUME / _LUA_SETTLE for unit tests.
    rl_lock = __import__("asyncio").Lock()

    async def fake_eval(script: str, numkeys: int, key: str, *args):
        async with rl_lock:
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


class TestTenantAuthentication:
    async def test_missing_api_key_returns_401(self, fake_redis):
        with patch.object(sec_module, "redis_client", fake_redis):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post("/v1/chat/completions", json={"message": "hi"})
        assert resp.status_code == 401

    async def test_invalid_api_key_returns_401(self, fake_redis):
        with patch.object(sec_module, "redis_client", fake_redis):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": "gw_does_not_exist"},
                    json={"message": "hi"},
                )
        assert resp.status_code == 401

    async def test_revoked_api_key_returns_401(self, fake_redis):
        raw_key, key_hash = await create_key(fake_redis, tenant_id="acme", budget=5000)
        assert await revoke_key(fake_redis, key_hash=key_hash) is True

        with patch.object(sec_module, "redis_client", fake_redis):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": raw_key},
                    json={"message": "hi"},
                )
        assert resp.status_code == 401
        assert "revoked" in resp.json()["detail"].lower()

    async def test_auth_never_fails_open_when_redis_is_down(self):
        broken_redis = AsyncMock()
        broken_redis.get = AsyncMock(side_effect=ConnectionError("Redis unreachable"))

        with patch.object(sec_module, "redis_client", broken_redis):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": "gw_any_key"},
                    json={"message": "hi"},
                )
        assert resp.status_code == 503


class TestAdminAuthentication:
    async def test_admin_routes_reject_all_when_admin_key_unset(self):
        with patch.object(settings, "admin_api_key", ""):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                r1 = await client.get("/admin/metrics", headers={"X-API-Key": "anything"})
                r2 = await client.get("/admin/my-usage", headers={"X-API-Key": ""})
        assert r1.status_code == 401
        assert r2.status_code == 401

    async def test_admin_routes_reject_wrong_key(self):
        with patch.object(settings, "admin_api_key", "real-admin-secret"):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/admin/metrics", headers={"X-API-Key": "wrong-key"})
        assert resp.status_code == 401

    async def test_admin_routes_accept_valid_admin_key(self):
        with patch.object(settings, "admin_api_key", "real-admin-secret"):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/admin/metrics", headers={"X-API-Key": "real-admin-secret"})
        assert resp.status_code == 200


class TestAllowedTiersOnFailover:
    async def test_failover_does_not_use_disallowed_healthy_tier(self):
        """
        Tenant only allows ['fast']. 'fast' fails while 'balanced' is healthy.
        Router MUST NOT fail over to 'balanced' and must raise LLMProviderError.
        """
        fast_provider = AsyncMock()
        fast_provider.generate = AsyncMock(side_effect=LLMProviderError("fast down"))

        balanced_provider = AsyncMock()
        balanced_provider.generate = AsyncMock(
            return_value=ProviderResponse(text="should never run", model="llama3-70b", total_tokens=20)
        )

        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, fast_provider),
            "balanced": ModelProfile("balanced", "Balanced", "llama3-70b", 8000, 0.59, balanced_provider),
        }

        with (
            patch("app.services.router.get_registry", return_value=registry),
            pytest.raises(LLMProviderError),
        ):
            await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
                allowed_tiers=["fast"],
            )

        fast_provider.generate.assert_awaited_once()
        balanced_provider.generate.assert_not_awaited()

    async def test_explicit_disallowed_tier_returns_403(self, fake_redis):
        raw_key, _ = await create_key(
            fake_redis, tenant_id="starter", budget=5000, allowed_tiers=["fast"]
        )
        with patch.object(sec_module, "redis_client", fake_redis):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": raw_key},
                    json={"message": "hi", "model": "powerful"},
                )
        assert resp.status_code == 403


class TestCrossTenantIsolationAndRotation:
    async def test_cross_tenant_cache_and_budget_isolation(self, fake_redis):
        key_a, _ = await create_key(fake_redis, tenant_id="tenant-a", budget=1000, allowed_tiers=["fast"])
        key_b, _ = await create_key(fake_redis, tenant_id="tenant-b", budget=1000, allowed_tiers=["fast"])

        fast_provider = AsyncMock()
        fast_provider.generate = AsyncMock(
            side_effect=[
                ProviderResponse(text="answer for A", model="llama3-8b", prompt_tokens=10, completion_tokens=10, total_tokens=20),
                ProviderResponse(text="answer for B", model="llama3-8b", prompt_tokens=10, completion_tokens=15, total_tokens=25),
            ]
        )
        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, fast_provider),
        }

        with (
            patch.object(sec_module, "redis_client", fake_redis),
            patch.object(cache_module, "redis_client", fake_redis),
            patch.object(rl_module, "redis_client", fake_redis),
            patch("app.services.router.get_registry", return_value=registry),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                prompt = {"message": "identical prompt", "max_tokens": 100}

                # Tenant A: miss -> caches under tenant-a, spends 20 tokens
                ra = await client.post("/v1/chat/completions", headers={"X-API-Key": key_a}, json=prompt)
                assert ra.status_code == 200
                assert ra.json()["cached"] is False
                assert ra.json()["response"] == "answer for A"
                assert ra.json()["rate_limit"]["remaining"] == 980

                # Tenant B: same prompt MUST still miss (no cross-tenant cache leak!) and spend 25 tokens
                rb = await client.post("/v1/chat/completions", headers={"X-API-Key": key_b}, json=prompt)
                assert rb.status_code == 200
                assert rb.json()["cached"] is False
                assert rb.json()["response"] == "answer for B"
                assert rb.json()["rate_limit"]["remaining"] == 975

    async def test_key_rotation_preserves_tenant_id_and_budget_usage(self, fake_redis):
        old_raw, old_hash = await create_key(
            fake_redis, tenant_id="acme-corp", budget=1000, allowed_tiers=["fast"]
        )

        # Simulate tenant already consumed 300 tokens under the old key
        with patch.object(rl_module, "redis_client", fake_redis):
            res = await reserve_tokens("acme-corp", 300, budget=1000)
            assert res.tokens_used == 300

            # Rotate the key
            new_raw, new_hash, tid = await rotate_key(fake_redis, key_hash=old_hash)
            assert tid == "acme-corp"
            assert new_raw != old_raw
            assert new_hash != old_hash

            # Old key is now revoked; new key is active with same tenant_id
            old_rec = json.loads(await fake_redis.get(f"apikey:{old_hash}"))
            new_rec = json.loads(await fake_redis.get(f"apikey:{new_hash}"))
            assert old_rec["status"] == "revoked"
            assert new_rec["status"] == "active"
            assert new_rec["tenant_id"] == "acme-corp"

            # Budget usage for acme-corp did NOT reset
            usage = await get_current_usage("acme-corp", budget=1000)
            assert usage.tokens_used == 300
            assert usage.tokens_remaining == 700

        # Old key MUST return HTTP 401 immediately; new key MUST work (HTTP 200)
        fast_provider = AsyncMock()
        fast_provider.generate = AsyncMock(
            return_value=ProviderResponse(text="rotated ok", model="llama3-8b", prompt_tokens=5, completion_tokens=5, total_tokens=10)
        )
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, fast_provider)}
        with (
            patch.object(sec_module, "redis_client", fake_redis),
            patch.object(cache_module, "redis_client", fake_redis),
            patch.object(rl_module, "redis_client", fake_redis),
            patch("app.services.router.get_registry", return_value=registry),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                r_old = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": old_raw},
                    json={"message": "hello"},
                )
                assert r_old.status_code == 401

                r_new = await client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": new_raw},
                    json={"message": "hello"},
                )
                assert r_new.status_code == 200
                assert r_new.json()["response"] == "rotated ok"
