"""
LLM provider abstraction.

Each provider:
  • Accepts the same interface: generate(messages, temperature, max_tokens)
  • Returns a ProviderResponse with generated text + exact token counts
  • Raises LLMProviderError on any failure (network, timeout, bad response)

Providers
─────────
  GroqProvider   – Groq cloud (OpenAI-compatible API); fast, cheap
  vLLMProvider   – Self-hosted vLLM server (OpenAI-compatible API); free on-prem

Both share the same wire protocol (OpenAI chat completions JSON) so a single
_post() helper handles transport-level errors for both.
"""

import logging
from dataclasses import dataclass

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class ProviderResponse:
    """
    Structured response from any LLM provider.

    Token counts are taken directly from the provider's `usage` field when
    available, so rate-limiting debits are always exact (not estimated).
    """
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


# ---------------------------------------------------------------------------
# Error type
# ---------------------------------------------------------------------------

class LLMProviderError(Exception):
    """Raised when the upstream LLM backend returns an error or times out."""


# ---------------------------------------------------------------------------
# Shared transport helper
# ---------------------------------------------------------------------------

async def _post(
    url: str,
    headers: dict,
    payload: dict,
    timeout: float,
) -> dict:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.is_error:
            raise LLMProviderError(
                f"LLM backend returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json()

    except httpx.TimeoutException as exc:
        raise LLMProviderError("LLM backend request timed out") from exc

    except httpx.RequestError as exc:
        raise LLMProviderError(f"Cannot reach LLM backend: {exc}") from exc


def _parse_response(data: dict, model_id: str) -> ProviderResponse:
    """Extract text + usage from an OpenAI-format response dict."""
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMProviderError("Unexpected response schema from LLM backend") from exc

    usage = data.get("usage") or {}
    return ProviderResponse(
        text=text,
        model=model_id,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


# ---------------------------------------------------------------------------
# Groq provider (cloud)
# ---------------------------------------------------------------------------

class GroqProvider:
    """
    Groq's hosted LLM service (OpenAI-compatible endpoint).
    Fast inference via custom LPU hardware. Generous free tier.

    Args
    ────
    model  – Override the default model. Allows one GroqProvider instance
             per model tier (e.g. llama3-8b for fast, llama3-70b for balanced).
    """

    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None) -> None:
        self.api_key = settings.groq_api_key
        self.model = model or settings.groq_model
        logger.info("GroqProvider ready – model=%s", self.model)

    async def generate(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = await _post(
            self.BASE_URL, headers, payload,
            timeout=settings.request_timeout_seconds,
        )
        return _parse_response(data, self.model)


# ---------------------------------------------------------------------------
# vLLM provider (self-hosted)
# ---------------------------------------------------------------------------

class vLLMProvider:
    """
    Self-hosted vLLM inference server (OpenAI-compatible API).

    vLLM uses PagedAttention for KV-cache management and continuous batching,
    achieving 10-50× better throughput than naive single-request serving.
    The gateway's BoundedQueue acts as admission control so the vLLM
    scheduler is never overwhelmed.
    """

    def __init__(self, model: str | None = None) -> None:
        self.base_url = settings.vllm_base_url.rstrip("/")
        self.model = model or settings.vllm_model
        self._chat_url = f"{self.base_url}/chat/completions"
        logger.info("vLLMProvider ready – model=%s url=%s", self.model, self._chat_url)

    async def generate(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = await _post(
            self._chat_url, {}, payload,
            timeout=settings.request_timeout_seconds,
        )
        return _parse_response(data, self.model)


# ---------------------------------------------------------------------------
# Simple factory (kept for health checks; router handles multi-provider)
# ---------------------------------------------------------------------------

def get_provider() -> "GroqProvider | vLLMProvider":
    if settings.vllm_base_url:
        return vLLMProvider()
    if not settings.groq_api_key:
        raise RuntimeError(
            "No LLM backend configured: set VLLM_BASE_URL or GROQ_API_KEY."
        )
    return GroqProvider()
