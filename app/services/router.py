"""
Multi-LLM Router — cost-aware model selection with circuit breakers and automatic fallback.

Model Tiers
───────────
  fast      – cheapest, fastest; best for short prompts  (< 500 estimated tokens)
  balanced  – mid-tier; good for most prompts            (500 – 2 000 tokens)
  powerful  – most capable; long / complex prompts       (> 2 000 tokens)

Auto-routing Algorithm
──────────────────────
1.  Estimate prompt token count.
2.  Pick the cheapest tier whose threshold fits the prompt tokens.
3.  Build a fallback chain: [selected_tier, next_tier, ..., last_resort].
4.  For each tier in the chain:
      a. Check its CircuitBreaker — if OPEN, skip immediately without waiting.
      b. Call provider.generate().
      c. On success: reset breaker to CLOSED and return RoutingResult.
      d. On LLMProviderError: record failure on breaker, log, and try next tier.
5.  If every provider is skipped or fails, raise LLMProviderError.
"""

import logging
from dataclasses import dataclass

import httpx

from app.core.circuit_breaker import get_breaker
from app.core.config import settings
from app.core.prometheus_metrics import FALLBACK_COUNTER, update_circuit_breaker
from app.core.token_counter import estimate_tokens_messages
from app.services.llm_provider import (
    GroqProvider,
    LLMProviderError,
    ProviderResponse,
    vLLMProvider,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model profile
# ---------------------------------------------------------------------------

@dataclass
class ModelProfile:
    """Everything the router needs to know about one LLM backend."""
    alias: str              # "fast" | "balanced" | "powerful"
    display_name: str       # printed in logs and responses
    model_id: str           # model name sent to the API
    max_input_tokens: int   # hard cap; prompts longer than this skip this tier
    cost_per_1k: float      # USD per 1 000 tokens (0 = free/local)
    provider: "GroqProvider | vLLMProvider"


# ---------------------------------------------------------------------------
# Registry — built lazily from env config
# ---------------------------------------------------------------------------

def _build_registry() -> dict[str, ModelProfile]:
    """
    Construct the live model registry.

    Only adds a tier if the backing provider is configured.
    """
    registry: dict[str, ModelProfile] = {}

    if settings.groq_api_key:
        registry["fast"] = ModelProfile(
            alias="fast",
            display_name="Groq Llama3-8B",
            model_id="llama3-8b-8192",
            max_input_tokens=8_000,
            cost_per_1k=0.05,
            provider=GroqProvider(model="llama3-8b-8192"),
        )
        registry["balanced"] = ModelProfile(
            alias="balanced",
            display_name="Groq Llama3-70B",
            model_id="llama3-70b-8192",
            max_input_tokens=8_000,
            cost_per_1k=0.59,
            provider=GroqProvider(model="llama3-70b-8192"),
        )

    if settings.vllm_base_url:
        registry["powerful"] = ModelProfile(
            alias="powerful",
            display_name=f"vLLM {settings.vllm_model}",
            model_id=settings.vllm_model,
            max_input_tokens=32_000,
            cost_per_1k=0.0,            # self-hosted → free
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
    """Lazy-load the registry (allows tests to set env vars before import)."""
    global _REGISTRY
    if not _REGISTRY:
        _REGISTRY = _build_registry()
    return _REGISTRY


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

_FAST_THRESHOLD = 500
_BALANCED_THRESHOLD = 2_000
_TIER_ORDER = ["fast", "balanced", "powerful"]


def _select_tier(prompt_tokens: int, hint: str | None) -> list[str]:
    """
    Return an ordered fallback chain of tier aliases.

    If `hint` is a known alias, that tier leads the chain.
    Otherwise auto-route by prompt length.
    """
    registry = get_registry()

    if hint and hint in registry:
        rest = [t for t in _TIER_ORDER if t != hint and t in registry]
        return [hint] + rest

    if prompt_tokens < _FAST_THRESHOLD:
        preferred = "fast"
    elif prompt_tokens < _BALANCED_THRESHOLD:
        preferred = "balanced"
    else:
        preferred = "powerful"

    chain = [preferred] if preferred in registry else []
    chain += [t for t in _TIER_ORDER if t != preferred and t in registry]
    return chain


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

class RoutingResult:
    """Return value from router.route()."""
    __slots__ = ("response", "tier_used", "fallback_count")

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
) -> RoutingResult:
    """
    Select the best healthy provider and generate a response.

    Uses each tier's CircuitBreaker to skip known-failing backends
    immediately instead of waiting for timeouts.
    """
    registry = get_registry()
    prompt_tokens = estimate_tokens_messages(messages)
    chain = _select_tier(prompt_tokens, model_hint)

    logger.info(
        "Routing: estimated_tokens=%d hint=%s chain=%s",
        prompt_tokens,
        model_hint or "auto",
        chain,
    )

    last_error: LLMProviderError | None = None
    attempts_failed = 0
    first_tier = chain[0] if chain else "unknown"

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
