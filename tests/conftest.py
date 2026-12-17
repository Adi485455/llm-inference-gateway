"""
Shared test fixtures.

Env vars are set BEFORE any app import so pydantic-settings reads them.
"""
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

# Set required env vars before any app module is imported
os.environ.setdefault("ADMIN_API_KEY", "test-admin-secret-key")
os.environ.setdefault("METRICS_API_KEY", "test-metrics-secret-key")
os.environ.setdefault("GROQ_API_KEY", "fake-groq-key-for-tests")
os.environ.setdefault("VLLM_BASE_URL", "")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("TOKEN_BUDGET_PER_KEY", "10000")
os.environ.setdefault("RATE_LIMIT_WINDOW_SECONDS", "86400")
os.environ.setdefault("TOKEN_BUDGET_WARN_THRESHOLD", "0.80")

from app.core.circuit_breaker import _breakers  # noqa: E402
from app.core.security import TenantContext  # noqa: E402
from app.services.llm_provider import ProviderResponse  # noqa: E402


@pytest.fixture(autouse=True)
def reset_circuit_breakers():
    """Keep circuit breaker state isolated across test cases."""
    _breakers.clear()
    yield
    _breakers.clear()


@pytest.fixture
def valid_api_key() -> str:
    return "test-secret-key-for-tests"


@pytest.fixture
def default_tenant() -> TenantContext:
    return TenantContext(
        tenant_id="test-tenant",
        budget=10_000,
        allowed_tiers=["fast", "balanced", "powerful"],
        key_hash="test-hash",
    )


@pytest.fixture
def mock_provider_response() -> ProviderResponse:
    return ProviderResponse(
        text="This is a test response from the LLM.",
        model="openai/gpt-oss-20b",
        prompt_tokens=15,
        completion_tokens=25,
        total_tokens=40,
    )


@pytest.fixture
def mock_redis():
    """AsyncMock Redis that simulates normal (non-failing) behaviour."""
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock(return_value=True)
    redis.ping = AsyncMock(return_value=True)
    redis.eval = AsyncMock(return_value=[100, 1, 86400])
    pipe = AsyncMock()
    pipe.get = MagicMock(return_value=pipe)
    pipe.ttl = MagicMock(return_value=pipe)
    pipe.execute = AsyncMock(return_value=[b"0", 86400])
    redis.pipeline = MagicMock(return_value=pipe)
    return redis
