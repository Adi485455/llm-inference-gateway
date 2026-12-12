"""
Chat completion route — the heart of the gateway.

Request lifecycle
─────────────────
1.  Authenticate (per-tenant X-API-Key in Redis, never fails open).
2.  Validate request & check tenant tier permissions.
3.  Check tenant-scoped Redis cache → return early on hit BEFORE reserving.
4.  Reserve estimated tokens (prompt + max_tokens) under tenant budget.
5.  Bounded queue admission → HTTP 429 if queue is full.
6.  Call model via multi-LLM router (filtered by tenant.allowed_tiers).
7.  Settle tokens in `finally` (shielded from cancellation/disconnect).
8.  Cache fresh response under tenant key, record telemetry, return JSON.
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
from app.core.rate_limiter import (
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
    tenant: TenantContext = Depends(verify_api_key),
) -> ChatResponse:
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

        logger.info("tenant=%s cache=HIT latency_ms=%.1f", tenant.tenant_id, elapsed_ms)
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

    # ── 5 & 6. Queue + Call model + 7. Settle in finally ────────────────────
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
                    http_client=getattr(raw_request.app.state, "http", None),
                    allowed_tiers=tenant.allowed_tiers or None,
                ),
                timeout=settings.request_timeout_seconds,
            )
            prov = result.response
            if prov.total_tokens and prov.total_tokens > 0:
                actual_tokens = prov.total_tokens
            elif prov.prompt_tokens and prov.completion_tokens:
                actual_tokens = prov.prompt_tokens + prov.completion_tokens
            else:
                actual_tokens = estimate_tokens_messages(messages) + estimate_tokens_text(
                    prov.text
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

    # ── 8. Cache fresh response & record telemetry ──────────────────────────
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

    return ChatResponse(
        model=prov.model,
        tier_used=result.tier_used,
        response=prov.text,
        cached=False,
        latency_ms=round(elapsed_ms, 2),
        tokens=token_usage,
        rate_limit=rl_info,
    )
