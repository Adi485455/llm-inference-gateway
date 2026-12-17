"""
Multi-LLM Router — cost-aware model selection with circuit breakers,
per-tenant allowed_tiers filtering, and automatic fallback.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from app.core.circuit_breaker import CircuitBreaker, get_breaker
from app.core.config import settings
from app.core.prometheus_metrics import FALLBACK_COUNTER, update_circuit_breaker
from app.core.token_counter import estimate_tokens_messages
from app.services.llm_provider import (
    GroqProvider,
    LLMProviderError,
    ProviderResponse,
    StreamEvent,
    vLLMProvider,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelProfile:
    alias: str
    display_name: str
    model_id: str
    max_input_tokens: int
    cost_per_1k: float
    provider: "GroqProvider | vLLMProvider"


def _build_registry() -> dict[str, ModelProfile]:
    registry: dict[str, ModelProfile] = {}

    if settings.groq_api_key:
        registry["fast"] = ModelProfile(
            alias="fast",
            display_name=f"Groq ({settings.groq_model_fast})",
            model_id=settings.groq_model_fast,
            max_input_tokens=8_000,
            cost_per_1k=0.05,
            provider=GroqProvider(model=settings.groq_model_fast),
        )
        registry["balanced"] = ModelProfile(
            alias="balanced",
            display_name=f"Groq ({settings.groq_model_balanced})",
            model_id=settings.groq_model_balanced,
            max_input_tokens=8_000,
            cost_per_1k=0.59,
            provider=GroqProvider(model=settings.groq_model_balanced),
        )

    if settings.vllm_base_url:
        registry["powerful"] = ModelProfile(
            alias="powerful",
            display_name=f"vLLM {settings.vllm_model}",
            model_id=settings.vllm_model,
            max_input_tokens=32_000,
            cost_per_1k=0.0,
            provider=vLLMProvider(),
        )

    if not registry:
        raise RuntimeError(
            "No LLM providers configured. Set GROQ_API_KEY and/or VLLM_BASE_URL."
        )

    logger.info(
        "LLM router initialised with %d tier(s): %s",
        len(registry),
        ", ".join(registry.keys()),
    )
    return registry


_REGISTRY: dict[str, ModelProfile] = {}


def get_registry() -> dict[str, ModelProfile]:
    global _REGISTRY
    if not _REGISTRY:
        _REGISTRY = _build_registry()
    return _REGISTRY


_FAST_THRESHOLD = 500
_BALANCED_THRESHOLD = 2_000
_TIER_ORDER = ["fast", "balanced", "powerful"]


def _select_tier(
    prompt_tokens: int,
    hint: str | None,
    allowed_tiers: list[str] | None = None,
) -> list[str]:
    """
    Return an ordered fallback chain of tier aliases, filtered by `allowed_tiers`.
    Both primary selection and failover strictly respect `allowed_tiers`.
    """
    registry = get_registry()
    if allowed_tiers is not None:
        available = [t for t in _TIER_ORDER if t in registry and t in allowed_tiers]
    else:
        available = [t for t in _TIER_ORDER if t in registry]

    if not available:
        return []

    if hint and hint in available:
        rest = [t for t in available if t != hint]
        return [hint] + rest

    if prompt_tokens < _FAST_THRESHOLD:
        preferred = "fast"
    elif prompt_tokens < _BALANCED_THRESHOLD:
        preferred = "balanced"
    else:
        preferred = "powerful"

    chain = [preferred] if preferred in available else []
    chain += [t for t in available if t != preferred]
    return chain


class RoutingResult:
    __slots__ = ("fallback_count", "response", "tier_used")

    def __init__(
        self,
        response: ProviderResponse,
        tier_used: str,
        fallback_count: int = 0,
    ) -> None:
        self.response = response
        self.tier_used = tier_used
        self.fallback_count = fallback_count


async def route(
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    model_hint: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    allowed_tiers: list[str] | None = None,
) -> RoutingResult:
    registry = get_registry()
    prompt_tokens = estimate_tokens_messages(messages)
    chain = _select_tier(prompt_tokens, model_hint, allowed_tiers=allowed_tiers)

    if not chain:
        raise LLMProviderError("No allowed model tiers available for this tenant")

    logger.info(
        "Routing: estimated_tokens=%d hint=%s allowed=%s chain=%s",
        prompt_tokens,
        model_hint or "auto",
        allowed_tiers or "all",
        chain,
    )

    last_error: LLMProviderError | None = None
    attempts_failed = 0
    first_tier = chain[0]

    for idx, alias in enumerate(chain):
        profile = registry[alias]
        breaker = get_breaker(alias)

        if not await breaker.can_attempt():
            logger.warning(
                "CircuitBreaker[%s] is OPEN — skipping tier without calling provider",
                alias,
            )
            update_circuit_breaker(alias, True)
            attempts_failed += 1
            last_error = LLMProviderError(f"Circuit breaker open for tier={alias}")
            continue

        try:
            logger.info(
                "Trying tier=%s model=%s (attempt %d/%d)",
                alias,
                profile.model_id,
                idx + 1,
                len(chain),
            )
            response = await profile.provider.generate(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                client=http_client,
            )
            await breaker.record_success()
            update_circuit_breaker(alias, False)

            if attempts_failed > 0:
                FALLBACK_COUNTER.labels(from_tier=first_tier, to_tier=alias).inc()
                logger.warning(
                    "Fallback succeeded on tier=%s after %d skipped/failed attempt(s)",
                    alias,
                    attempts_failed,
                )

            return RoutingResult(
                response=response,
                tier_used=alias,
                fallback_count=attempts_failed,
            )
        except LLMProviderError as exc:
            await breaker.record_failure()
            update_circuit_breaker(alias, breaker.is_open)
            attempts_failed += 1
            logger.warning(
                "Provider error on tier=%s (%s): %s [breaker=%s]",
                alias,
                profile.display_name,
                exc,
                breaker.state.value,
            )
            last_error = exc

    raise LLMProviderError(
        f"All {len(chain)} provider(s) failed or skipped. Last error: {last_error}"
    )


@dataclass
class StreamSession:
    """
    Holds an opened upstream stream whose first event has already been received.
    Failover is complete once StreamSession is returned.
    """
    tier_used: str
    model_id: str
    first_event: StreamEvent
    stream: AsyncIterator[StreamEvent]
    breaker: CircuitBreaker
    fallback_count: int


async def route_stream(
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    deadline: float,
    model_hint: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    allowed_tiers: list[str] | None = None,
) -> StreamSession:
    """
    Open a streaming response, failing over ONLY before the first chunk arrives.
    Applies the single overall `deadline` (monotonic timestamp).
    """
    registry = get_registry()
    prompt_tokens = estimate_tokens_messages(messages)
    chain = _select_tier(prompt_tokens, model_hint, allowed_tiers=allowed_tiers)

    if not chain:
        raise LLMProviderError("No allowed model tiers available for this tenant")

    last_error: LLMProviderError | None = None
    attempts_failed = 0
    first_tier = chain[0]

    for alias in chain:
        profile = registry[alias]
        breaker = get_breaker(alias)

        if not await breaker.can_attempt():
            update_circuit_breaker(alias, True)
            attempts_failed += 1
            last_error = LLMProviderError(f"Circuit breaker open for tier={alias}")
            continue

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Overall request deadline exceeded before stream started")

        stream_iter = profile.provider.generate_stream(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            client=http_client,
        )
        try:
            first_event = await asyncio.wait_for(anext(stream_iter), timeout=remaining)
            if attempts_failed > 0:
                FALLBACK_COUNTER.labels(from_tier=first_tier, to_tier=alias).inc()
            return StreamSession(
                tier_used=alias,
                model_id=profile.model_id,
                first_event=first_event,
                stream=stream_iter,
                breaker=breaker,
                fallback_count=attempts_failed,
            )
        except TimeoutError:
            await _safe_aclose(stream_iter)
            await breaker.record_failure()
            update_circuit_breaker(alias, breaker.is_open)
            raise
        except StopAsyncIteration:
            await _safe_aclose(stream_iter)
            await breaker.record_failure()
            update_circuit_breaker(alias, breaker.is_open)
            attempts_failed += 1
            last_error = LLMProviderError(f"Upstream stream closed without data on tier={alias}")
        except LLMProviderError as exc:
            await _safe_aclose(stream_iter)
            await breaker.record_failure()
            update_circuit_breaker(alias, breaker.is_open)
            attempts_failed += 1
            last_error = exc

    raise LLMProviderError(
        f"All {len(chain)} provider(s) failed or skipped. Last error: {last_error}"
    )


async def _safe_aclose(stream_iter: AsyncIterator[StreamEvent]) -> None:
    aclose = getattr(stream_iter, "aclose", None)
    if aclose is not None:
        with contextlib.suppress(Exception):
            await aclose()
