"""
Tests for Phase 2 — Step 9 (SSE Streaming).

Covers:
  - Streamed chunks + stream_options={"include_usage": True} + [DONE] + caching
  - Cache hit replayed as SSE when stream=True (no token reservation)
  - Early failure before first chunk -> HTTP 502 / 504 + full refund + queue release
  - Pre-first-chunk failover succeeds; mid-stream failure emits event: error, no [DONE], no cache
  - Upstream EOF without [DONE] -> event: error, no [DONE], no cache
  - Single overall deadline (not reset per chunk)
  - Client disconnect before generator starts still releases queue & settles tokens
  - Real running uvicorn server + raw TCP client disconnect releases queue slot & settles
"""
import asyncio
import json
import socket
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis.aioredis
import uvicorn
from httpx import ASGITransport, AsyncClient

import app.core.rate_limiter as rl_module
import app.core.security as sec_module
import app.services.cache as cache_module
import app.services.router as router_module
from app.core.config import settings
from app.core.queue import BoundedQueue
from app.core.rate_limiter import RateLimitResult, get_current_usage
from app.core.security import TenantContext, verify_api_key
from app.main import app
from app.services.llm_provider import GroqProvider, LLMProviderError, StreamEvent
from app.services.router import ModelProfile
from scripts.manage_keys import create_key


def _make_tenant() -> TenantContext:
    return TenantContext(
        tenant_id="stream-tenant",
        budget=10_000,
        allowed_tiers=["fast", "balanced"],
        key_hash="stream-hash",
    )


def _make_rl(used: int = 500, reserved: int = 500) -> RateLimitResult:
    return RateLimitResult(
        accepted=True,
        tokens_used=used,
        tokens_limit=10_000,
        reset_in_seconds=86400,
        key="llm_gateway:rl:stream-tenant",
        reserved_tokens=reserved,
        failed_open=False,
    )


class TestStreamingHappyAndCacheReplay:
    async def test_stream_includes_usage_option_caches_and_settles(self):
        captured_payload: dict = {}

        class FakeStreamResp:
            is_error = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def aiter_lines(self):
                yield 'data: {"choices":[{"delta":{"content":"Hello "}}]}'
                yield 'data: {"choices":[{"delta":{"content":"world"}}]}'
                yield 'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}'
                yield "data: [DONE]"

        mock_client = MagicMock()

        def fake_stream(method, url, headers=None, json=None, timeout=None):
            captured_payload.update(json or {})
            return FakeStreamResp()

        mock_client.stream = fake_stream
        provider = GroqProvider(model="llama3-8b-8192")
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b-8192", 8000, 0.05, provider)}

        rl_ok = _make_rl()
        settle_mock = AsyncMock(return_value=_make_rl(used=15, reserved=15))
        set_cache_mock = AsyncMock()

        app.dependency_overrides[verify_api_key] = _make_tenant
        app.state.http = mock_client
        try:
            with (
                patch("app.services.router.get_registry", return_value=registry),
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
                patch("app.api.routes.chat.set_cached_response", set_cache_mock),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", settle_mock),
                patch("app.api.routes.chat.request_queue") as mock_q,
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert captured_payload["stream"] is True
        assert captured_payload["stream_options"] == {"include_usage": True}
        assert "data: [DONE]" in resp.text
        set_cache_mock.assert_awaited_once()
        assert set_cache_mock.call_args[0][1] == "Hello world"
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 15
        mock_q.release.assert_called_once()

    async def test_cache_hit_replays_as_sse_without_reserving(self):
        reserve_mock = AsyncMock()
        rl_ok = _make_rl(used=0, reserved=0)
        app.dependency_overrides[verify_api_key] = _make_tenant
        try:
            with (
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value="cached sse text")),
                patch("app.api.routes.chat.reserve_tokens", reserve_mock),
                patch("app.api.routes.chat.get_current_usage", AsyncMock(return_value=rl_ok)),
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert "cached sse text" in resp.text
        assert "data: [DONE]" in resp.text
        reserve_mock.assert_not_awaited()


class TestStreamingFailuresAndDeadline:
    async def test_early_failure_before_first_chunk_returns_502_and_refunds(self):
        failing_provider = MagicMock()

        async def bad_stream(*args, **kwargs):
            raise LLMProviderError("upstream 500")
            yield  # pragma: no cover

        failing_provider.generate_stream = bad_stream
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, failing_provider)}

        rl_ok = _make_rl()
        settle_mock = AsyncMock(return_value=_make_rl(used=0, reserved=0))

        app.dependency_overrides[verify_api_key] = _make_tenant
        try:
            with (
                patch("app.services.router.get_registry", return_value=registry),
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", settle_mock),
                patch("app.api.routes.chat.request_queue") as mock_q,
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 502
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 0
        mock_q.release.assert_called_once()

    async def test_pre_first_chunk_failover_succeeds(self):
        p_fail = MagicMock()

        async def fail_stream(*args, **kwargs):
            raise LLMProviderError("fast down")
            yield  # pragma: no cover

        p_fail.generate_stream = fail_stream

        p_ok = MagicMock()

        async def ok_stream(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"backup"}}]}', content="backup")
            yield StreamEvent(raw_data="[DONE]", done=True)

        p_ok.generate_stream = ok_stream

        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_fail),
            "balanced": ModelProfile("balanced", "Balanced", "llama3-70b", 8000, 0.59, p_ok),
        }

        rl_ok = _make_rl()
        app.dependency_overrides[verify_api_key] = _make_tenant
        try:
            with (
                patch("app.services.router.get_registry", return_value=registry),
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
                patch("app.api.routes.chat.set_cached_response", AsyncMock()),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.request_queue") as mock_q,
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert "backup" in resp.text
        assert "data: [DONE]" in resp.text

    async def test_mid_stream_failure_emits_error_no_done_no_cache_no_failover(self):
        p_mid_fail = MagicMock()

        async def mid_fail_stream(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"partial"}}]}', content="partial")
            raise LLMProviderError("mid-stream drop")

        p_mid_fail.generate_stream = mid_fail_stream

        p_backup = MagicMock()
        p_backup.generate_stream = MagicMock()

        registry = {
            "fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_mid_fail),
            "balanced": ModelProfile("balanced", "Balanced", "llama3-70b", 8000, 0.59, p_backup),
        }

        rl_ok = _make_rl()
        set_cache_mock = AsyncMock()
        settle_mock = AsyncMock(return_value=rl_ok)

        app.dependency_overrides[verify_api_key] = _make_tenant
        try:
            with (
                patch("app.services.router.get_registry", return_value=registry),
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
                patch("app.api.routes.chat.set_cached_response", set_cache_mock),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", settle_mock),
                patch("app.api.routes.chat.request_queue") as mock_q,
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert "partial" in resp.text
        assert "event: error" in resp.text
        assert "data: [DONE]" not in resp.text
        set_cache_mock.assert_not_awaited()
        p_backup.generate_stream.assert_not_called()
        mock_q.release.assert_called_once()

    async def test_overall_deadline_not_reset_per_chunk(self):
        p_slow = MagicMock()

        async def slow_chunks(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            await asyncio.sleep(0.05)
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"c1"}}]}', content="c1")
            await asyncio.sleep(0.06)  # 0.05 + 0.06 = 0.11s > 0.08s overall deadline
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"c2"}}]}', content="c2")
            yield StreamEvent(raw_data="[DONE]", done=True)

        p_slow.generate_stream = slow_chunks
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_slow)}

        rl_ok = _make_rl()
        set_cache_mock = AsyncMock()
        app.dependency_overrides[verify_api_key] = _make_tenant
        try:
            with (
                patch("app.services.router.get_registry", return_value=registry),
                patch.object(settings, "request_timeout_seconds", 0.08),
                patch("app.api.routes.chat.get_cached_response", AsyncMock(return_value=None)),
                patch("app.api.routes.chat.set_cached_response", set_cache_mock),
                patch("app.api.routes.chat.reserve_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.settle_tokens", AsyncMock(return_value=rl_ok)),
                patch("app.api.routes.chat.request_queue") as mock_q,
            ):
                mock_q.acquire = AsyncMock(return_value=True)
                mock_q.release = MagicMock()
                mock_q.waiting = 0

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"message": "hi", "stream": True},
                    )
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert "c1" in resp.text
        assert "c2" not in resp.text
        assert "event: error" in resp.text
        assert "timed out" in resp.text
        assert "data: [DONE]" not in resp.text
        set_cache_mock.assert_not_awaited()

    async def test_disconnect_before_generator_starts_runs_cleanup(self):
        from app.api.routes.chat import _handle_streaming
        from app.schemas.chat import ChatRequest

        p_ok = MagicMock()

        async def ok_stream(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"hi"}}]}', content="hi")
            yield StreamEvent(raw_data="[DONE]", done=True)

        p_ok.generate_stream = ok_stream
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_ok)}

        rl_ok = _make_rl()
        settle_mock = AsyncMock(return_value=_make_rl(used=0, reserved=0))

        with (
            patch("app.services.router.get_registry", return_value=registry),
            patch("app.api.routes.chat.settle_tokens", settle_mock),
            patch("app.api.routes.chat.request_queue") as mock_q,
        ):
            mock_q.acquire = AsyncMock(return_value=True)
            mock_q.release = MagicMock()
            mock_q.waiting = 0

            resp = await _handle_streaming(
                request=ChatRequest(message="hi", stream=True),
                tenant=_make_tenant(),
                messages=[{"role": "user", "content": "hi"}],
                reservation=rl_ok,
                cache_key="k",
                skip_cache=False,
                http_client=None,
                start=0.0,
            )
            # Simulate disconnect before body_iterator is ever iterated: run background task directly
            assert resp.background is not None
            await resp.background()

        mock_q.release.assert_called_once()
        settle_mock.assert_awaited_once()
        assert settle_mock.call_args[0][1] == 0


class TestRealServerStreamingDisconnect:
    async def test_real_server_client_disconnect_releases_queue_and_settles(self):
        """
        Start a real uvicorn server with BoundedQueue(max_concurrent=1, max_queue=0),
        connect via raw TCP, receive the first SSE chunk, and drop the TCP socket.
        Verify:
          1. Token reservation is settled (refunded/settled, not leaked at max reserve).
          2. Queue slot is released so a subsequent request immediately succeeds (200).
        """
        fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        rl_lock = asyncio.Lock()

        async def fake_eval(script: str, numkeys: int, key: str, *args):
            async with rl_lock:
                if "DECRBY" in script:
                    refund = int(args[0])
                    if not await fake_redis.exists(key):
                        return 0
                    return await fake_redis.decrby(key, refund)
                tokens, window, limit = int(args[0]), int(args[1]), int(args[2])
                current = int(await fake_redis.get(key) or 0)
                if current + tokens > limit:
                    ttl = await fake_redis.ttl(key)
                    return [current, 0, ttl if ttl >= 0 else window]
                new_val = await fake_redis.incrby(key, tokens)
                if new_val == tokens:
                    await fake_redis.expire(key, window)
                ttl = await fake_redis.ttl(key)
                return [new_val, 1, ttl]

        fake_redis.eval = fake_eval  # type: ignore[method-assign]
        raw_key, _ = await create_key(fake_redis, tenant_id="disc-tenant", budget=5000, allowed_tiers=["fast"])

        p_slow = MagicMock()

        async def slow_sse(*args, **kwargs) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(raw_data='{"choices":[{"delta":{"content":"chunk1"}}]}', content="chunk1")
            await asyncio.sleep(2.0)  # client disconnects while waiting for chunk2
            yield StreamEvent(raw_data="[DONE]", done=True)

        p_slow.generate_stream = slow_sse
        registry = {"fast": ModelProfile("fast", "Fast", "llama3-8b", 8000, 0.05, p_slow)}

        # Single-slot queue so any leak would keep _sem locked!
        single_queue = BoundedQueue(max_concurrent=1, max_queue=1)

        # Pick an ephemeral localhost port
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)

        with (
            patch.object(sec_module, "redis_client", fake_redis),
            patch.object(cache_module, "redis_client", fake_redis),
            patch.object(rl_module, "redis_client", fake_redis),
            patch("app.main.redis_client", fake_redis),
            patch("app.api.routes.chat.request_queue", single_queue),
            patch.object(router_module, "get_registry", return_value=registry),
        ):
            srv_task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.02)

                # 1. Raw TCP client sends stream=True request, reads chunk1, then drops TCP connection
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                body = json.dumps({"message": "stream disconnect test", "max_tokens": 500, "stream": True}).encode()
                req_bytes = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"X-API-Key: {raw_key}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode() + body
                writer.write(req_bytes)
                await writer.drain()

                # Read until first SSE chunk arrives
                buf = b""
                while b"chunk1" not in buf:
                    piece = await asyncio.wait_for(reader.read(4096), timeout=3.0)
                    if not piece:
                        break
                    buf += piece
                assert b"chunk1" in buf

                # Abruptly disconnect client
                writer.close()
                await writer.wait_closed()

                # Allow uvicorn to detect disconnect & run cleanup
                await asyncio.sleep(0.2)

                # 2. Verify token reservation (~507) was settled down to partial estimate (<< 500)
                usage = await get_current_usage("disc-tenant", budget=5000)
                assert usage.tokens_used < 100

                # 3. Verify the single queue slot was released by acquiring it immediately
                acquired = await single_queue.acquire()
                assert acquired is True
                single_queue.release()
            finally:
                server.should_exit = True
                await srv_task
                await fake_redis.aclose()
