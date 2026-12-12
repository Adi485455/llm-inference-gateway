"""
Chat completion route — the heart of the gateway.

Full request lifecycle
──────────────────────
1.  API-key auth (X-API-Key header, timing-safe compare).
2.  Token pre-flight check → HTTP 429 if estimated tokens would exceed budget.
3.  Redis cache lookup → return early on hit (sub-5 ms, no LLM call).
4.  Bounded queue admission → HTTP 429 if queue is full (backpressure).
5.  Multi-LLM router (with circuit breakers) → picks best tier, handles fallback.
6.  asyncio.wait_for → enforces per-request deadline (HTTP 504 on timeout).
7.  Token budget debit → exact debit using provider-reported token counts.
8.  Cache the fresh response.
9.  Record in-process + Prometheus telemetry, return JSON + rate-limit headers.
"""

import asyncio
import logging
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.core.config import settings
from app.core.metrics import metrics
from app.core.prometheus_metrics import (
    RATE_LIMITED_COUNTER,
    REQUEST_COUNTER,
    record_request,
    update_queue_depth,
)
from app.core.queue import request_queue
from app.core.rate_limiter import consume_tokens, preflight_check
from app.core.security import verify_api_key
from app.core.token_counter import estimate_tokens_messages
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
from app.services.llm_provider import LLMProviderError
from app.services.router import route as llm_route

router = APIRouter(prefix="/v1", tags=["Chat"])
logger = logging.getLogger(__name__)


def _rl_headers(rl: RateLimitInfo) -> dict:
    """Build the standard X-RateLimit-* response headers."""
    h = {
        "X-RateLimit-Limit": str(rl.limit),
        "X-RateLimit-Remaining": str(rl.remaining),
        "X-RateLimit-Reset": str(rl.reset_at),
    }
    if rl.warning:
        h["X-Token-Budget-Warning"] = "true"
    return h


@router.post(
    "/chat/completions",
    response_model=ChatResponse,
    summary="Generate an LLM completion",
    response_description=(
        "The model's generated text with latency, cache status, "
        "token usage, and rate-limit budget info."
    ),
)
async def chat_completion(
    request: ChatRequest,
    raw_request: Request,
    response: Response,
    api_key: str = Depends(verify_api_key),
) -> ChatResponse:
    start = perf_counter()
    await metrics.increment("total_requests")

    messages = request.to_messages()
    estimated_tokens = estimate_tokens_messages(messages) + request.max_tokens

    # ── 1. Token budget pre-flight ───────────────────────────────────────────
    pre_rl = await preflight_check(api_key, estimated_tokens)
    if not pre_rl.accepted:
        await metrics.increment("rate_limited_requests")
        RATE_LIMITED_COUNTER.inc()
        REQUEST_COUNTER.labels(status="429", tier="rate_limit", cached="false").inc()
        rl_info = RateLimitInfo(
            limit=pre_rl.tokens_limit,
            remaining=pre_rl.tokens_remaining,
            reset_at=pre_rl.reset_at,
            warning=True,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "token_budget_exceeded",
                "message": (
                    f"Token budget exhausted. "
                    f"Used {pre_rl.tokens_used:,} / {pre_rl.tokens_limit:,} tokens. "
                    f"Resets at Unix timestamp {pre_rl.reset_at}."
                ),
                "rate_limit": rl_info.model_dump(),
            },
            headers=_rl_headers(rl_info),
        )

    # ── 2. Redis cache lookup ────────────────────────────────────────────────
    cache_key = generate_cache_key(
        model=request.model or "auto",
        messages=messages,
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    cached = await get_cached_response(cache_key)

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

        rl_info = RateLimitInfo(
            limit=pre_rl.tokens_limit,
            remaining=pre_rl.tokens_remaining,
            reset_at=pre_rl.reset_at,
            warning=pre_rl.warning,
        )

        logger.info("cache=HIT latency_ms=%.1f", elapsed_ms)
        response.headers.update(_rl_headers(rl_info))

        return ChatResponse(
            model="cached",
            tier_used="cache",
            response=cached,
            cached=True,
            latency_ms=round(elapsed_ms, 2),
            rate_limit=rl_info,
        )

    await metrics.increment("cache_misses")

    # ── 3. Bounded queue admission ───────────────────────────────────────────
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
        # ── 4. Multi-LLM routing + inference ─────────────────────────────────
        try:
            result = await asyncio.wait_for(
                llm_route(
                    messages=messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                    model_hint=request.model,
                    http_client=getattr(raw_request.app.state, "http", None),
                ),
                timeout=settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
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

    prov = result.response

    # ── 5. Exact token debit ─────────────────────────────────────────────────
    actual_tokens = prov.total_tokens or estimated_tokens
    delta = actual_tokens - estimated_tokens
    final_rl = pre_rl

    if delta > 0:
        final_rl = await consume_tokens(api_key, delta)

    rl_info = RateLimitInfo(
        limit=final_rl.tokens_limit,
        remaining=final_rl.tokens_remaining,
        reset_at=final_rl.reset_at,
        warning=final_rl.warning,
    )

    # ── 6. Cache the fresh response ──────────────────────────────────────────
    await set_cached_response(cache_key, prov.text)

    # ── 7. Record telemetry ──────────────────────────────────────────────────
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
        "cache=MISS tier=%s model=%s fallbacks=%d tokens=%d latency_ms=%.1f budget_pct=%.0f%%",
        result.tier_used,
        prov.model,
        result.fallback_count,
        actual_tokens,
        elapsed_ms,
        final_rl.pct_used * 100,
    )

    # ── 8. Build response ────────────────────────────────────────────────────
    token_usage: TokenUsage | None = None
    if prov.prompt_tokens is not None:
        token_usage = TokenUsage(
            prompt_tokens=prov.prompt_tokens,
            completion_tokens=prov.completion_tokens or 0,
            total_tokens=prov.total_tokens or actual_tokens,
        )

    response.headers.update(_rl_headers(rl_info))

    return ChatResponse(
        model=prov.model,
        tier_used=result.tier_used,
        response=prov.text,
        cached=False,
        latency_ms=round(elapsed_ms, 2),
        tokens=token_usage,
        rate_limit=rl_info,
    )
