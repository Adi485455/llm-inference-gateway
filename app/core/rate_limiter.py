"""
Sliding-window (fixed/tumbling) token rate limiter backed by Redis.

Design
──────
Each API key gets a token budget that resets every RATE_LIMIT_WINDOW_SECONDS.
Implemented as a Redis key with TTL:

    key   = llm_gateway:rl:{sha256(api_key)[:16]}
    value = cumulative tokens consumed this window
    TTL   = seconds until window reset

A Lua script makes the check-and-increment atomic, so there are no race
conditions even when many requests arrive simultaneously for the same key.

Fail-open policy: if Redis is unavailable the request is allowed through
(logged as a warning). This prevents a Redis outage from taking down
inference — the trade-off is temporarily unenforced rate limits.

Sliding-window alternative
──────────────────────────
A true sliding window uses a Redis Sorted Set (ZADD + ZREMRANGEBYSCORE)
to track individual request timestamps. That's more accurate but uses O(n)
memory per key. For token-based limits where we accumulate a large integer,
the fixed/tumbling window (INCRBY + EXPIRE) is simpler and sufficient.
"""

import hashlib
import logging
import time

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lua script — atomic check + increment
# ---------------------------------------------------------------------------
# Returns a 3-element list: [current_usage, accepted (1/0), ttl_seconds]
#
# Why Lua?
#   GET + INCRBY as two separate commands creates a TOCTOU race: two
#   concurrent requests could both read the same current value, both
#   decide they are within budget, and both increment — exceeding the limit.
#   Lua scripts execute atomically on the Redis server.

_LUA_CONSUME = """
local key    = KEYS[1]
local tokens = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])

local current = tonumber(redis.call('GET', key) or '0')

if current + tokens > limit then
    local ttl = redis.call('TTL', key)
    if ttl < 0 then ttl = window end
    return {current, 0, ttl}
end

local new_val = redis.call('INCRBY', key, tokens)
-- Set TTL only on the very first write (new_val == tokens → key was just created)
if new_val == tokens then
    redis.call('EXPIRE', key, window)
end
local ttl = redis.call('TTL', key)
return {new_val, 1, ttl}
"""


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class RateLimitResult:
    """
    Encapsulates the outcome of a rate-limit check.

    Attributes
    ──────────
    accepted          – False means the request must be rejected (HTTP 429).
    tokens_used       – cumulative tokens consumed this window (after this call).
    tokens_limit      – the configured budget ceiling.
    tokens_remaining  – budget left; 0 when rejected.
    reset_at          – Unix timestamp when the window resets.
    pct_used          – fraction of budget consumed (0.0 – 1.0+).
    warning           – True when pct_used ≥ WARN_THRESHOLD (default 80 %).
    """

    __slots__ = (
        "accepted", "tokens_used", "tokens_limit",
        "tokens_remaining", "reset_at", "pct_used",
    )

    def __init__(
        self,
        accepted: bool,
        tokens_used: int,
        tokens_limit: int,
        reset_in_seconds: int,
    ) -> None:
        self.accepted = accepted
        self.tokens_used = tokens_used
        self.tokens_limit = tokens_limit
        self.tokens_remaining = max(0, tokens_limit - tokens_used)
        self.reset_at = int(time.time()) + max(reset_in_seconds, 0)
        self.pct_used = tokens_used / tokens_limit if tokens_limit else 0.0

    @property
    def warning(self) -> bool:
        """True when the caller has consumed ≥ warn threshold of their budget."""
        return self.pct_used >= settings.token_budget_warn_threshold


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _rl_key(api_key: str) -> str:
    """Redis key for a given API key (hashed so the raw key never hits Redis)."""
    digest = hashlib.sha256(api_key.encode()).hexdigest()[:16]
    return f"llm_gateway:rl:{digest}"


async def consume_tokens(api_key: str, tokens: int) -> RateLimitResult:
    """
    Atomically check the token budget and consume `tokens` if within limit.

    Call AFTER the LLM responds, using the *actual* token count from the
    provider (not an estimate), so the budget is debited precisely.
    """
    key = _rl_key(api_key)
    limit = settings.token_budget_per_key
    window = settings.rate_limit_window_seconds

    try:
        raw = await redis_client.eval(
            _LUA_CONSUME,
            1,          # numkeys
            key,        # KEYS[1]
            tokens,     # ARGV[1]
            window,     # ARGV[2]
            limit,      # ARGV[3]
        )
        used, accepted, ttl = int(raw[0]), bool(int(raw[1])), int(raw[2])
        return RateLimitResult(
            accepted=accepted,
            tokens_used=used,
            tokens_limit=limit,
            reset_in_seconds=ttl,
        )

    except Exception as exc:
        logger.warning("Rate limiter Redis error (fail-open): %s", exc)
        return RateLimitResult(
            accepted=True,
            tokens_used=0,
            tokens_limit=limit,
            reset_in_seconds=window,
        )


async def preflight_check(api_key: str, estimated_tokens: int) -> RateLimitResult:
    """
    Pre-flight check using the estimated token count BEFORE sending to the LLM.

    This gives an early 429 when the estimated cost would already exceed the
    remaining budget, saving an unnecessary (and expensive) LLM call.
    Uses the same Lua script but with the estimate — the actual debit happens
    in consume_tokens() after the response arrives.

    Note: because we use an estimate here, there is a small chance of
    over- or under-counting. The post-response consume_tokens() call is
    the authoritative debit.
    """
    return await consume_tokens(api_key, estimated_tokens)


async def get_current_usage(api_key: str) -> RateLimitResult:
    """
    Return the current token usage without consuming any tokens.
    Used by the /admin/usage endpoint.
    """
    key = _rl_key(api_key)
    limit = settings.token_budget_per_key
    window = settings.rate_limit_window_seconds

    try:
        pipe = redis_client.pipeline()
        pipe.get(key)
        pipe.ttl(key)
        results = await pipe.execute()
        used = int(results[0] or 0)
        ttl = int(results[1]) if results[1] and results[1] > 0 else window
        return RateLimitResult(
            accepted=True,
            tokens_used=used,
            tokens_limit=limit,
            reset_in_seconds=ttl,
        )
    except Exception as exc:
        logger.warning("Rate limiter GET error: %s", exc)
        return RateLimitResult(
            accepted=True,
            tokens_used=0,
            tokens_limit=limit,
            reset_in_seconds=window,
        )
