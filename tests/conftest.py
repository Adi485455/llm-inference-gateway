"""
Shared test fixtures.

Env vars are set BEFORE any app import so pydantic-settings reads them.
"""
import os

# Set required env vars before any app module is imported
os.environ.setdefault("GATEWAY_API_KEY", "test-secret-key-for-tests")
os.environ.setdefault("GROQ_API_KEY", "fake-groq-key-for-tests")
os.environ.setdefault("VLLM_BASE_URL", "")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("TOKEN_BUDGET_PER_KEY", "10000")
os.environ.setdefault("RATE_LIMIT_WINDOW_SECONDS", "86400")
os.environ.setdefault("TOKEN_BUDGET_WARN_THRESHOLD", "0.80")

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.circuit_breaker import _breakers
from app.services.llm_provider import ProviderResponse


@pytest.fixture(autouse=True)
def reset_circuit_breakers():
    """Keep circuit breaker state isolated across test cases."""
    _breakers.clear()
    yield
    _breakers.clear()


# ---------------------------------------------------------------------------
# Common fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_api_key() -> str:
    return "test-secret-key-for-tests"


@pytest.fixture
def mock_provider_response() -> ProviderResponse:
    return ProviderResponse(
        text="This is a test response from the LLM.",
        model="llama3-8b-8192",
        prompt_tokens=15,
        completion_tokens=25,
        total_tokens=40,
    )


@pytest.fixture
def mock_redis():
    """AsyncMock Redis that simulates normal (non-failing) behaviour."""
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)        # cache miss by default
    redis.set = AsyncMock(return_value=True)
    redis.ping = AsyncMock(return_value=True)
    # eval returns [used_tokens, accepted=1, ttl=86400]
    redis.eval = AsyncMock(return_value=[100, 1, 86400])
    # pipeline mock
    pipe = AsyncMock()
    pipe.get = MagicMock(return_value=pipe)
    pipe.ttl = MagicMock(return_value=pipe)
    pipe.execute = AsyncMock(return_value=[b"0", 86400])
    redis.pipeline = MagicMock(return_value=pipe)
    return redis
