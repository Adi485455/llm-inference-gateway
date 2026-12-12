"""
Real integration tests against a live Redis server and a fake local HTTP model server.

Requires Redis running on REDIS_URL (default redis://localhost:6379/0).
"""
import asyncio
import json
import os
from unittest.mock import patch

import pytest
import redis.asyncio as aioredis
from httpx import ASGITransport, AsyncClient

import app.core.rate_limiter as rl_module
import app.core.security as sec_module
import app.services.cache as cache_module
import app.services.router as router_module
from app.core.config import settings
from app.core.rate_limiter import get_current_usage, reserve_tokens, settle_tokens
from app.main import app, lifespan
from app.services.cache import generate_cache_key, get_cached_response, set_cached_response
from app.services.llm_provider import vLLMProvider
from app.services.router import ModelProfile
from scripts.manage_keys import create_key


@pytest.fixture
async def live_redis():
    """Provide a real async Redis client and clean up test keys afterwards."""
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    client = aioredis.from_url(url, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        pytest.skip(f"Live Redis not available at {url}: {exc}")

    yield client

    # Clean up gateway & apikey keys created during integration tests
    for pattern in ("llm_gateway:*", "apikey:*"):
        keys = [k async for k in client.scan_iter(pattern)]
        if keys:
            await client.delete(*keys)
    await client.aclose()


@pytest.fixture
async def fake_vllm_server():
    """
    Minimal real TCP HTTP server mimicking vLLM's /v1/chat/completions endpoint.
    Runs on 127.0.0.1 with an OS-assigned ephemeral port.
    """
    call_count = 0

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal call_count
        # Read HTTP headers
        raw_headers = b""
        while b"\r\n\r\n" not in raw_headers:
            chunk = await reader.read(4096)
            if not chunk:
                break
            raw_headers += chunk

        header_part, _, rest = raw_headers.partition(b"\r\n\r\n")
        content_length = 0
        for line in header_part.decode(errors="ignore").split("\r\n"):
            if line.lower().startswith("content-length:"):
                content_length = int(line.split(":", 1)[1].strip())

        body_bytes = rest
        while len(body_bytes) < content_length:
            body_bytes += await reader.read(content_length - len(body_bytes))

        call_count += 1
        payload = {
            "id": f"cmpl-{call_count}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"fake vllm answer #{call_count}",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 18,
                "total_tokens": 30,
            },
        }
        resp_body = json.dumps(payload).encode()
        resp = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(resp_body)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + resp_body
        )
        writer.write(resp)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1", lambda: call_count
    server.close()
    await server.wait_closed()


class TestRedisLuaAndCacheIntegration:
    async def test_lua_reserve_and_settle_roundtrip(self, live_redis):
        api_key = "integ-key-lua-1"
        with (
            patch.object(rl_module, "redis_client", live_redis),
            patch.object(settings, "token_budget_per_key", 1000),
            patch.object(settings, "rate_limit_window_seconds", 60),
        ):
            r1 = await reserve_tokens(api_key, 400)
            assert r1.accepted is True
            assert r1.tokens_used == 400

            # Settle down to 120 actual tokens (refund 280)
            s1 = await settle_tokens(r1, 120)
            assert s1.tokens_used == 120
            assert s1.tokens_remaining == 880

            # Verify persisted state via get_current_usage
            usage = await get_current_usage(api_key)
            assert usage.tokens_used == 120
            assert usage.tokens_remaining == 880

    async def test_lua_concurrent_reservations_respect_limit(self, live_redis):
        api_key = "integ-key-concurrent"
        with (
            patch.object(rl_module, "redis_client", live_redis),
            patch.object(settings, "token_budget_per_key", 500),
            patch.object(settings, "rate_limit_window_seconds", 60),
        ):
            results = await asyncio.gather(*[
                reserve_tokens(api_key, 200) for _ in range(5)
            ])
            accepted = [r for r in results if r.accepted]
            rejected = [r for r in results if not r.accepted]
            assert len(accepted) == 2
            assert len(rejected) == 3

            usage = await get_current_usage(api_key)
            assert usage.tokens_used == 400

    async def test_cache_ttl_expiry(self, live_redis):
        key = generate_cache_key("integ-t", "test-model", [{"role": "user", "content": "ttl test"}], 0.0, 64)
        with (
            patch.object(cache_module, "redis_client", live_redis),
            patch.object(settings, "cache_ttl_seconds", 1),
        ):
            await set_cached_response(key, "ephemeral value")
            assert await get_cached_response(key) == "ephemeral value"

            await asyncio.sleep(1.2)
            assert await get_cached_response(key) is None


class TestGatewayEndToEndWithRealRedisAndFakeModel:
    async def test_full_gateway_miss_then_cache_hit(self, live_redis, fake_vllm_server):
        base_url, get_calls = fake_vllm_server
        raw_key, _ = await create_key(
            live_redis,
            tenant_id="integ-tenant",
            budget=1000,
            allowed_tiers=["fast"],
        )

        with (
            patch.object(rl_module, "redis_client", live_redis),
            patch.object(cache_module, "redis_client", live_redis),
            patch.object(sec_module, "redis_client", live_redis),
            patch("app.main.redis_client", live_redis),
            patch.object(settings, "vllm_base_url", base_url),
            patch.object(settings, "vllm_model", "fake-llama"),
        ):
            vllm_provider = vLLMProvider()
            registry = {
                "fast": ModelProfile(
                    alias="fast",
                    display_name="Fake vLLM",
                    model_id="fake-llama",
                    max_input_tokens=8000,
                    cost_per_1k=0.0,
                    provider=vllm_provider,
                )
            }
            with patch.object(router_module, "get_registry", return_value=registry):
                async with lifespan(app), AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test"
                ) as client:
                    headers = {"X-API-Key": raw_key}
                    payload = {"message": "Explain caching", "max_tokens": 100}

                    # 1st call: cache miss -> hits fake vLLM server, settles 30 tokens
                    r1 = await client.post("/v1/chat/completions", headers=headers, json=payload)
                    assert r1.status_code == 200
                    b1 = r1.json()
                    assert b1["cached"] is False
                    assert b1["response"] == "fake vllm answer #1"
                    assert b1["tokens"]["total_tokens"] == 30
                    assert b1["rate_limit"]["remaining"] == 970
                    assert get_calls() == 1

                    # 2nd call: cache hit -> does NOT hit fake vLLM or reserve tokens
                    r2 = await client.post("/v1/chat/completions", headers=headers, json=payload)
                    assert r2.status_code == 200
                    b2 = r2.json()
                    assert b2["cached"] is True
                    assert b2["response"] == "fake vllm answer #1"
                    assert b2["rate_limit"]["remaining"] == 970
                    assert get_calls() == 1
