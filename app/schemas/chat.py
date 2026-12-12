"""
Request / response schemas for the chat completion endpoint.

ChatRequest
───────────
Accepts both OpenAI-style `messages[]` list and a convenience `message` string.
The optional `model` field lets callers request a specific tier
("fast", "balanced", "powerful") or leave it as "auto" for smart routing.

ChatResponse
────────────
Returns the generated text plus:
  • model       – which model ID actually handled the request
  • tier_used   – routing tier selected ("fast" / "balanced" / "powerful")
  • cached      – whether the response came from Redis (no LLM call)
  • latency_ms  – end-to-end wall-clock time in milliseconds
  • tokens      – exact prompt + completion token counts from the provider
  • rate_limit  – current budget status (remaining tokens, reset time, warning)
"""

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str = Field(min_length=1, max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[Message] | None = Field(
        default=None,
        description="Conversation history in OpenAI-chat format.",
    )
    message: str | None = Field(
        default=None,
        min_length=1,
        max_length=32_000,
        description="Single user prompt (shorthand for a one-message `messages` list).",
    )
    model: str | None = Field(
        default=None,
        description=(
            "Model tier: 'auto' (default), 'fast', 'balanced', or 'powerful'. "
            "Auto-routing picks the cheapest tier that can handle the prompt length."
        ),
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    bypass_cache: bool = Field(
        default=False,
        description="Skip both Redis cache read and write for sensitive prompts.",
    )
    stream: bool = Field(
        default=False,
        description="Streaming is accepted in the schema but not yet implemented.",
    )

    def to_messages(self) -> list[dict]:
        """Return the canonical message list as plain dicts."""
        if self.messages:
            return [m.model_dump() for m in self.messages]
        if self.message:
            return [{"role": "user", "content": self.message}]
        raise ValueError("Either `messages` or `message` must be provided.")


# ---------------------------------------------------------------------------
# Response sub-models
# ---------------------------------------------------------------------------

class TokenUsage(BaseModel):
    """
    Exact token counts from the LLM provider.
    Used to debit the caller's token budget precisely.
    """
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class RateLimitInfo(BaseModel):
    """
    Token budget status for this API key — included in every response.

    Callers can monitor their own usage without polling a separate endpoint.

    Fields
    ──────
    limit     – total token budget per window (e.g. 100 000)
    remaining – tokens left before the next 429
    reset_at  – Unix timestamp when the window resets
    warning   – True when remaining < 20 % of limit (configurable threshold)
    """
    limit: int
    remaining: int
    reset_at: int
    warning: bool = False


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

class ChatResponse(BaseModel):
    model: str                      # e.g. "llama3-8b-8192"
    tier_used: str | None = None    # "fast" | "balanced" | "powerful"
    response: str
    cached: bool = False
    latency_ms: float | None = None
    tokens: TokenUsage | None = None
    rate_limit: RateLimitInfo | None = None
