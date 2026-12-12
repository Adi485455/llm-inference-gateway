"""
Tests for app/services/router.py

Covers:
  - Auto-routing by prompt token count (fast / balanced / powerful)
  - Explicit model hint overrides auto-routing
  - Fallback: if primary provider fails → tries next tier
  - All providers fail → raises LLMProviderError
  - fallback_count is correctly tracked
"""
from unittest.mock import AsyncMock, patch

import pytest

import app.services.router as router_module
from app.services.llm_provider import LLMProviderError, ProviderResponse
from app.services.router import (
    ModelProfile,
    RoutingResult,
    _select_tier,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_profile(alias: str, model_id: str = "test-model") -> ModelProfile:
    provider = AsyncMock()
    provider.model = model_id
    provider.generate = AsyncMock(return_value=ProviderResponse(
        text="ok", model=model_id, total_tokens=50,
        prompt_tokens=10, completion_tokens=40,
    ))
    return ModelProfile(
        alias=alias,
        display_name=alias,
        model_id=model_id,
        max_input_tokens=8000,
        cost_per_1k=0.1,
        provider=provider,
    )


def _make_registry(*aliases: str) -> dict:
    return {a: _make_profile(a, f"{a}-model") for a in aliases}


# ---------------------------------------------------------------------------
# _select_tier unit tests
# ---------------------------------------------------------------------------

class TestSelectTier:
    def test_short_prompt_selects_fast(self):
        registry = _make_registry("fast", "balanced", "powerful")
        with (
            patch.object(router_module, "_REGISTRY", registry),
            patch("app.services.router.get_registry", return_value=registry),
        ):
            chain = _select_tier(prompt_tokens=100, hint=None)
        assert chain[0] == "fast"

    def test_medium_prompt_selects_balanced(self):
        registry = _make_registry("fast", "balanced", "powerful")
        with (
            patch.object(router_module, "_REGISTRY", registry),
            patch("app.services.router.get_registry", return_value=registry),
        ):
            chain = _select_tier(prompt_tokens=1000, hint=None)
        assert chain[0] == "balanced"

    def test_long_prompt_selects_powerful(self):
        registry = _make_registry("fast", "balanced", "powerful")
        with (
            patch.object(router_module, "_REGISTRY", registry),
            patch("app.services.router.get_registry", return_value=registry),
        ):
            chain = _select_tier(prompt_tokens=3000, hint=None)
        assert chain[0] == "powerful"

    def test_explicit_hint_overrides_auto(self):
        registry = _make_registry("fast", "balanced", "powerful")
        with patch("app.services.router.get_registry", return_value=registry):
            chain = _select_tier(prompt_tokens=100, hint="powerful")
        assert chain[0] == "powerful"

    def test_chain_includes_all_available_tiers(self):
        registry = _make_registry("fast", "balanced")
        with patch("app.services.router.get_registry", return_value=registry):
            chain = _select_tier(prompt_tokens=100, hint=None)
        assert set(chain) == {"fast", "balanced"}

    def test_missing_tier_skipped_in_chain(self):
        """If 'balanced' is not in registry, it's skipped."""
        registry = _make_registry("fast", "powerful")
        with patch("app.services.router.get_registry", return_value=registry):
            chain = _select_tier(prompt_tokens=100, hint=None)
        assert "balanced" not in chain

    def test_unknown_hint_falls_back_to_auto(self):
        registry = _make_registry("fast", "balanced")
        with patch("app.services.router.get_registry", return_value=registry):
            chain = _select_tier(prompt_tokens=100, hint="nonexistent")
        # hint not in registry → auto-routing → fast first
        assert chain[0] == "fast"


# ---------------------------------------------------------------------------
# route() integration tests (providers mocked)
# ---------------------------------------------------------------------------

class TestRoute:
    async def test_successful_fast_route(self):
        registry = _make_registry("fast", "balanced")
        with patch("app.services.router.get_registry", return_value=registry):
            result = await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
                model_hint=None,
            )
        assert isinstance(result, RoutingResult)
        assert result.tier_used == "fast"
        assert result.fallback_count == 0
        assert result.response.text == "ok"

    async def test_fallback_on_primary_failure(self):
        """When fast fails, router should try balanced."""
        registry = _make_registry("fast", "balanced")
        # Make fast fail
        registry["fast"].provider.generate = AsyncMock(
            side_effect=LLMProviderError("Groq 503")
        )
        # balanced succeeds
        registry["balanced"].provider.generate = AsyncMock(
            return_value=ProviderResponse(
                text="fallback response", model="balanced-model",
                total_tokens=30, prompt_tokens=5, completion_tokens=25,
            )
        )
        with patch("app.services.router.get_registry", return_value=registry):
            result = await router_module.route(
                messages=[{"role": "user", "content": "hello"}],
                temperature=0.7,
                max_tokens=100,
            )
        assert result.tier_used == "balanced"
        assert result.fallback_count == 1
        assert result.response.text == "fallback response"

    async def test_all_providers_fail_raises_error(self):
        """If every tier in the chain fails, LLMProviderError is raised."""
        registry = _make_registry("fast", "balanced")
        for profile in registry.values():
            profile.provider.generate = AsyncMock(
                side_effect=LLMProviderError("provider down")
            )
        with (
            patch("app.services.router.get_registry", return_value=registry),
            pytest.raises(LLMProviderError),
        ):
            await router_module.route(
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.7,
                    max_tokens=100,
                )

    async def test_explicit_model_hint_used(self):
        registry = _make_registry("fast", "balanced", "powerful")
        with patch("app.services.router.get_registry", return_value=registry):
            result = await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
                model_hint="powerful",
            )
        assert result.tier_used == "powerful"

    async def test_fallback_count_tracked(self):
        """fallback_count should equal the number of failed attempts."""
        registry = _make_registry("fast", "balanced", "powerful")
        # fast and balanced fail, powerful succeeds
        registry["fast"].provider.generate = AsyncMock(side_effect=LLMProviderError("fail"))
        registry["balanced"].provider.generate = AsyncMock(side_effect=LLMProviderError("fail"))
        registry["powerful"].provider.generate = AsyncMock(
            return_value=ProviderResponse(text="ok", model="powerful-model", total_tokens=10)
        )
        with patch("app.services.router.get_registry", return_value=registry):
            result = await router_module.route(
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.7,
                max_tokens=100,
            )
        assert result.fallback_count == 2
