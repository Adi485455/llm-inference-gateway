"""
Chat completion route — the heart of the gateway.

Supports both standard JSON (`stream=False`) and Server-Sent Events (`stream=True`).
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from app.core.config import settings
from app.core.metrics import metrics
from app.core.prometheus_metrics import (
    RATE_LIMITED_COUNTER,
    REQUEST_COUNTER,
    record_request,
    update_circuit_breaker,
    update_queue_depth,
)
from app.core.queue import request_queue
from app.core.rate_limiter import (
    RateLimitResult,
    get_current_usage,
    reserve_tokens,
    settle_tokens,
)
from app.core.security import TenantContext, verify_api_key
from app.core.token_counter import estimate_tokens_messages, estimate_tokens_text
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    RateLimitInfo,
    TokenUsage,
)
from app.services.cache import (
    generate_cache_key,
    get_cached_response,
    set_cached_response,
)
from app.services.llm_provider import LLMProviderError, StreamEvent
from app.services.router import (
    StreamSession,
    _safe_aclose,
)
from app.services.router import (
    route as llm_route,
)
from app.services.router import (
    route_stream as llm_route_stream,
)

router = APIRouter(prefix="/v1", tags=["Chat"])
logger = logging.getLogger(__name__)


def _rl_headers(rl: RateLimitInfo) -> dict[str, str]:
    """Build the standard X-RateLimit-* response headers."""
    h = {
        "X-RateLimit-Limit": str(rl.limit),
        "X-RateLimit-Remaining": str(rl.remaining),
        "X-RateLimit-Reset": str(rl.reset_at),
    }
    if rl.warning:
        h["X-Token-Budget-Warning"] = "true"
    return h


def _compute_actual_tokens(
    messages: list[dict],
    output_text: str,
    total_tokens: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> int:
    if total_tokens and total_tokens > 0:
        return total_tokens
    if prompt_tokens and completion_tokens:
        return prompt_tokens + completion_tokens
    return estimate_tokens_messages(messages) + estimate_tokens_text(output_text)


@router.post(
    "/chat/completions",
    response_model=ChatResponse,
    summary="Generate an LLM completion",
    response_description=(
        "The model's generated text (or SSE stream when stream=true) with latency, "
        "cache status, token usage, and rate-limit budget info."
    ),
)
async def chat_completion(
    request: ChatRequest,
    raw_request: Request,
    response: Response,
    tenant: TenantContext = Depends(verify_api_key),
) -> Response | ChatResponse:
    start = perf_counter()
    await metrics.increment("total_requests")

    # ── 2. Validate canonical messages & tenant tier permissions ────────────
    try:
        messages = request.to_messages()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if (
        request.model
        and request.model != "auto"
        and tenant.allowed_tiers
        and request.model not in tenant.allowed_tiers
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Model tier '{request.model}' is not allowed for tenant '{tenant.tenant_id}'",
        )

    # ── 3. Check tenant-scoped cache BEFORE reserving tokens ────────────────
    cache_control = raw_request.headers.get("cache-control", "").lower()
    skip_cache = request.bypass_cache or ("no-store" in cache_control)

    cache_key = generate_cache_key(
        tenant_id=tenant.tenant_id,
        model=request.model or "auto",
        messages=messages,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    cached = None if skip_cache else await get_cached_response(cache_key)

    if cached is not None:
        await metrics.increment("cache_hits")
        elapsed = perf_counter() - start
        elapsed_ms = elapsed * 1000
        await metrics.record_latency(elapsed)
        record_request(
            status="200",
            tier="cache",
            cached=True,
            duration_seconds=elapsed,
        )

        usage_rl = await get_current_usage(tenant.tenant_id, budget=tenant.budget)
        rl_info = RateLimitInfo(
            limit=usage_rl.tokens_limit,
            remaining=usage_rl.tokens_remaining,
            reset_at=usage_rl.reset_at,
            warning=usage_rl.warning,
        )

        logger.info("tenant=%s cache=HIT stream=%s latency_ms=%.1f", tenant.tenant_id, request.stream, elapsed_ms)

        if request.stream:
            async def replay_sse() -> AsyncIterator[str]:
                chunk = {
                    "id": "cached",
                    "object": "chat.completion.chunk",
                    "model": "cached",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": cached},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                replay_sse(),
                media_type="text/event-stream",
                headers={
                    **_rl_headers(rl_info),
                    "X-Cache-Status": "HIT",
                    "X-Tier-Used": "cache",
                },
            )

        response.headers.update(_rl_headers(rl_info))
        response.headers["X-Cache-Status"] = "HIT"
        response.headers["X-Tier-Used"] = "cache"
        return ChatResponse(
            model="cached",
            tier_used="cache",
            response=cached,
            cached=True,
            latency_ms=round(elapsed_ms, 2),
            rate_limit=rl_info,
        )

    await metrics.increment("cache_misses")

    # ── 4. Reserve estimated prompt + max_tokens under tenant budget ────────
    estimated_tokens = estimate_tokens_messages(messages) + request.max_tokens
    reservation = await reserve_tokens(
        tenant.tenant_id,
        estimated_tokens,
        budget=tenant.budget,
    )
    if not reservation.accepted:
        await metrics.increment("rate_limited_requests")
        RATE_LIMITED_COUNTER.inc()
        REQUEST_COUNTER.labels(status="429", tier="rate_limit", cached="false").inc()
        rl_info = RateLimitInfo(
            limit=reservation.tokens_limit,
            remaining=reservation.tokens_remaining,
            reset_at=reservation.reset_at,
            warning=True,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "token_budget_exceeded",
                "message": (
                    f"Token budget exhausted for tenant '{tenant.tenant_id}'. "
                    f"Used {reservation.tokens_used:,} / {reservation.tokens_limit:,} tokens. "
                    f"Resets at Unix timestamp {reservation.reset_at}."
                ),
                "rate_limit": rl_info.model_dump(),
            },
            headers=_rl_headers(rl_info),
        )

    http_client = getattr(raw_request.app.state, "http", None)

    # ── Streaming branch ────────────────────────────────────────────────────
    if request.stream:
        return await _handle_streaming(
            request=request,
            tenant=tenant,
            messages=messages,
            reservation=reservation,
            cache_key=cache_key,
            skip_cache=skip_cache,
            http_client=http_client,
            start=start,
        )

    # ── Standard non-streaming branch ───────────────────────────────────────
    actual_tokens = 0
    final_rl = reservation
    prov = None
    result = None

    try:
        acquired = await request_queue.acquire()
        update_queue_depth(request_queue.waiting)
        if not acquired:
            await metrics.increment("rejected_requests")
            REQUEST_COUNTER.labels(status="429", tier="queue", cached="false").inc()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Gateway queue is full "
                    f"({request_queue.max_queue} requests already waiting). "
                    "Retry after a short delay."
                ),
                headers={"Retry-After": "2"},
            )

        try:
            result = await asyncio.wait_for(
                llm_route(
                    messages=messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    model_hint=request.model,
                    http_client=http_client,
                    allowed_tiers=tenant.allowed_tiers or None,
                ),
                timeout=settings.request_timeout_seconds,
            )
            prov = result.response
            actual_tokens = _compute_actual_tokens(
                messages=messages,
                output_text=prov.text,
                total_tokens=prov.total_tokens,
                prompt_tokens=prov.prompt_tokens,
                completion_tokens=prov.completion_tokens,
            )
        except TimeoutError as exc:
            await metrics.increment("timeout_errors")
            REQUEST_COUNTER.labels(status="504", tier="router", cached="false").inc()
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="LLM backend did not respond within the deadline.",
            ) from exc
        except LLMProviderError as exc:
            await metrics.increment("provider_errors")
            REQUEST_COUNTER.labels(status="502", tier="router", cached="false").inc()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        finally:
            request_queue.release()
            update_queue_depth(request_queue.waiting)
    finally:
        final_rl = await asyncio.shield(settle_tokens(reservation, actual_tokens))

    assert prov is not None and result is not None

    rl_info = RateLimitInfo(
        limit=final_rl.tokens_limit,
        remaining=final_rl.tokens_remaining,
        reset_at=final_rl.reset_at,
        warning=final_rl.warning,
    )

    if not skip_cache:
        await set_cached_response(cache_key, prov.text)

    elapsed = perf_counter() - start
    elapsed_ms = elapsed * 1000
    await metrics.record_latency(elapsed)
    await metrics.increment("total_tokens_generated", by=actual_tokens)

    if result.fallback_count > 0:
        await metrics.increment("fallback_activations")

    record_request(
        status="200",
        tier=result.tier_used,
        cached=False,
        duration_seconds=elapsed,
        tokens=actual_tokens,
    )

    logger.info(
        "tenant=%s cache=MISS tier=%s model=%s fallbacks=%d tokens=%d latency_ms=%.1f budget_pct=%.0f%%",
        tenant.tenant_id,
        result.tier_used,
        prov.model,
        result.fallback_count,
        actual_tokens,
        elapsed_ms,
        final_rl.pct_used * 100,
    )

    token_usage: TokenUsage | None = None
    if prov.prompt_tokens is not None:
        token_usage = TokenUsage(
            prompt_tokens=prov.prompt_tokens,
            completion_tokens=prov.completion_tokens or 0,
            total_tokens=prov.total_tokens or actual_tokens,
        )

    response.headers.update(_rl_headers(rl_info))
    response.headers["X-Cache-Status"] = "MISS"
    response.headers["X-Tier-Used"] = result.tier_used

    return ChatResponse(
        model=prov.model,
        tier_used=result.tier_used,
        response=prov.text,
        cached=False,
        latency_ms=round(elapsed_ms, 2),
        tokens=token_usage,
        rate_limit=rl_info,
    )


async def _handle_streaming(
    request: ChatRequest,
    tenant: TenantContext,
    messages: list[dict],
    reservation: RateLimitResult,
    cache_key: str,
    skip_cache: bool,
    http_client,
    start: float,
) -> StreamingResponse:
    """
    Open the upstream stream and pull the first chunk BEFORE returning
    StreamingResponse so early failures return HTTP 502 / 504.
    Holds queue slot until stream finishes or disconnects, and settles tokens
    even if the client disconnects before the generator is iterated.
    """
    acquired = await request_queue.acquire()
    update_queue_depth(request_queue.waiting)
    if not acquired:
        await asyncio.shield(settle_tokens(reservation, 0))
        await metrics.increment("rejected_requests")
        REQUEST_COUNTER.labels(status="429", tier="queue", cached="false").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Gateway queue is full "
                f"({request_queue.max_queue} requests already waiting). "
                "Retry after a short delay."
            ),
            headers={"Retry-After": "2"},
        )

    deadline = time.monotonic() + settings.request_timeout_seconds
    session: StreamSession | None = None

    try:
        session = await llm_route_stream(
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            deadline=deadline,
            model_hint=request.model,
            http_client=http_client,
            allowed_tiers=tenant.allowed_tiers or None,
        )
    except TimeoutError as exc:
        request_queue.release()
        update_queue_depth(request_queue.waiting)
        await asyncio.shield(settle_tokens(reservation, 0))
        await metrics.increment("timeout_errors")
        REQUEST_COUNTER.labels(status="504", tier="router", cached="false").inc()
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="LLM backend did not respond within the deadline.",
        ) from exc
    except LLMProviderError as exc:
        request_queue.release()
        update_queue_depth(request_queue.waiting)
        await asyncio.shield(settle_tokens(reservation, 0))
        await metrics.increment("provider_errors")
        REQUEST_COUNTER.labels(status="502", tier="router", cached="false").inc()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except BaseException:
        request_queue.release()
        update_queue_depth(request_queue.waiting)
        await asyncio.shield(settle_tokens(reservation, 0))
        raise

    assert session is not None
    actual_tokens = 0
    cleaned_up = False

    async def cleanup() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        await _safe_aclose(session.stream)
        request_queue.release()
        update_queue_depth(request_queue.waiting)
        await asyncio.shield(settle_tokens(reservation, actual_tokens))

    async def event_stream() -> AsyncIterator[str]:
        nonlocal actual_tokens
        accumulated: list[str] = []
        usage_data: dict | None = None
        saw_done = False
        stream_failed = False

        def _process_event(ev: StreamEvent) -> str | None:
            nonlocal saw_done, usage_data
            if ev.done:
                saw_done = True
                return "data: [DONE]\n\n"
            if ev.content:
                accumulated.append(ev.content)
            if ev.usage:
                usage_data = ev.usage
            return f"data: {ev.raw_data}\n\n"

        try:
            first_out = _process_event(session.first_event)
            if first_out is not None:
                yield first_out

            while not saw_done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Overall stream deadline exceeded")
                try:
                    ev = await asyncio.wait_for(anext(session.stream), timeout=remaining)
                except StopAsyncIteration:
                    # Upstream closed without sending [DONE]
                    stream_failed = True
                    err = {"error": "Upstream stream ended before [DONE]"}
                    yield f"event: error\ndata: {json.dumps(err)}\n\n"
                    break

                out = _process_event(ev)
                if out is not None:
                    yield out

        except TimeoutError:
            stream_failed = True
            await session.breaker.record_failure()
            update_circuit_breaker(session.tier_used, session.breaker.is_open)
            await metrics.increment("timeout_errors")
            err = {"error": "LLM backend stream timed out"}
            yield f"event: error\ndata: {json.dumps(err)}\n\n"
        except LLMProviderError as exc:
            stream_failed = True
            await session.breaker.record_failure()
            update_circuit_breaker(session.tier_used, session.breaker.is_open)
            await metrics.increment("provider_errors")
            err = {"error": str(exc)}
            yield f"event: error\ndata: {json.dumps(err)}\n\n"
        finally:
            full_text = "".join(accumulated)
            if saw_done and not stream_failed:
                await session.breaker.record_success()
                update_circuit_breaker(session.tier_used, False)
                if usage_data:
                    actual_tokens = _compute_actual_tokens(
                        messages=messages,
                        output_text=full_text,
                        total_tokens=usage_data.get("total_tokens"),
                        prompt_tokens=usage_data.get("prompt_tokens"),
                        completion_tokens=usage_data.get("completion_tokens"),
                    )
                else:
                    actual_tokens = _compute_actual_tokens(messages=messages, output_text=full_text)

                if not skip_cache and full_text:
                    await set_cached_response(cache_key, full_text)

                elapsed = perf_counter() - start
                await metrics.record_latency(elapsed)
                await metrics.increment("total_tokens_generated", by=actual_tokens)
                if session.fallback_count > 0:
                    await metrics.increment("fallback_activations")
                record_request(
                    status="200",
                    tier=session.tier_used,
                    cached=False,
                    duration_seconds=elapsed,
                    tokens=actual_tokens,
                )
            else:
                # Partial output on failure/disconnect: charge estimate if any text streamed, else 0
                actual_tokens = (
                    _compute_actual_tokens(messages=messages, output_text=full_text)
                    if full_text
                    else 0
                )

            await cleanup()

    rl_info = RateLimitInfo(
        limit=reservation.tokens_limit,
        remaining=reservation.tokens_remaining,
        reset_at=reservation.reset_at,
        warning=reservation.warning,
    )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            **_rl_headers(rl_info),
            "X-Cache-Status": "MISS",
            "X-Tier-Used": session.tier_used,
        },
        background=BackgroundTask(cleanup),
    )
