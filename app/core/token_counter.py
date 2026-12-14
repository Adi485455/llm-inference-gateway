"""
Token estimation utilities.

We need token counts in two places:
  1. ROUTING — before the request is sent, to pick the right model tier.
     Here we use a fast char-based estimate (±10-15 % accuracy for English).

  2. BILLING / RATE-LIMITING — after the response, to debit the user's
     token budget with the *exact* counts returned by the LLM provider.
     (Providers return prompt_tokens + completion_tokens in every response.)

The char-based estimate is intentionally simple:
    tokens ≈ len(text) / 4         (≈ 4 chars per token for English)

This matches OpenAI's own rough guidance and avoids a tiktoken dependency
that would need to download vocab files at startup.
"""


def estimate_tokens_text(text: str) -> int:
    """Fast char-based token estimate (±10-15 % accuracy)."""
    return max(1, len(text) // 4)


def estimate_tokens_messages(messages: list[dict]) -> int:
    """
    Estimate total tokens for a messages list.

    Accounts for per-message overhead (role token + formatting),
    matching roughly what tiktoken would return for GPT-style chat format.
    """
    total = 0
    for msg in messages:
        total += estimate_tokens_text(msg.get("content", ""))
        total += 4   # ~4 overhead tokens per message (role + separators)
    total += 2       # ~2 reply-priming tokens
    return total
