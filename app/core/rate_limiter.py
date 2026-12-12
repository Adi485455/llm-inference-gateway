"""
Token rate limiter backed by Redis with atomic reserve + settle.

Design
──────
Each API key gets a token budget per RATE_LIMIT_WINDOW_SECONDS:

    key   = llm_gateway:rl:{sha256(api_key)[:16]}
    value = cumulative tokens consumed this window
    TTL   = seconds until window reset

Two-phase atomic accounting
───────────────────────────
1. reserve_tokens(api_key, estimated_tokens)
   Runs _LUA_CONSUME atomically before calling the LLM.
   Captures `key`, `reserved_tokens`, and `failed_open` on RateLimitResult.

2. settle_tokens(reservation, actual_tokens)
   Runs _LUA_SETTLE atomically in a `finally` block against `reservation.key`
   (the exact same window key reserved from):
     • ARGV[1] = reserved - actual
     • If no output was produced (actual_tokens == 0), refunds everything.
     • If reservation.failed_open is True, skips settlement completely.

Fail-open policy: if Redis is unavailable, requests are allowed through and
marked `failed_open=True` so settlement is skipped.
"""

import hashlib
import logging
import time

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lua scripts — atomic reserve and settle
# ---------------------------------------------------------------------------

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
if new_val == tokens then
    redis.call('EXPIRE', key, window)
end
local ttl = redis.call('TTL', key)
return {new_val, 1, ttl}
"""

_LUA_SETTLE = """
-- ARGV[1] = reserved - actual
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
return redis.call('DECRBY', KEYS[1], ARGV[1])
"""


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class RateLimitResult:
    """
    Encapsulates the outcome of a rate-limit reservation or usage query.
    """

    __slots__ = (
        "accepted",
        "tokens_used",
        "tokens_limit",
        "tokens_remaining",
        "reset_at",
        "pct_used",
        "key",
        "reserved_tokens",
        "failed_open",
    )

    def __init__(
        self,
        accepted: bool,
        tokens_used: int,
        tokens_limit: int,
        reset_in_seconds: int,
        key: str = "",
        reserved_tokens: int = 0,
        failed_open: bool = False,
    ) -> None:
        self.accepted = accepted
        self.tokens_used = tokens_used
        self.tokens_limit = tokens_limit
        self.tokens_remaining = max(0, tokens_limit - tokens_used)
        self.reset_at = int(time.time()) + max(reset_in_seconds, 0)
        self.pct_used = tokens_used / tokens_limit if tokens_limit else 0.0
        self.key = key
        self.reserved_tokens = reserved_tokens
        self.failed_open = failed_open

    @property
    def warning(self) -> bool:
        """True when the caller has consumed >= warn threshold of their budget."""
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
    Atomically check the token budget and reserve/consume `tokens` if within limit.
    """
    key = _rl_key(api_key)
    limit = settings.token_budget_per_key
    window = settings.rate_limit_window_seconds

    try:
        raw = await redis_client.eval(
            _LUA_CONSUME,
            1,
            key,
            tokens,
            window,
            limit,
        )
        used, accepted, ttl = int(raw[0]), bool(int(raw[1])), int(raw[2])
        return RateLimitResult(
            accepted=accepted,
            tokens_used=used,
            tokens_limit=limit,
            reset_in_seconds=ttl,
            key=key,
            reserved_tokens=tokens if accepted else 0,
            failed_open=False,
        )

    except Exception as exc:
        logger.warning("Rate limiter Redis error (fail-open): %s", exc)
        return RateLimitResult(
            accepted=True,
            tokens_used=0,
            tokens_limit=limit,
            reset_in_seconds=window,
            key=key,
            reserved_tokens=0,
            failed_open=True,
        )


async def reserve_tokens(api_key: str, estimated_tokens: int) -> RateLimitResult:
    """Reserve `estimated_tokens` before calling the LLM."""
    return await consume_tokens(api_key, estimated_tokens)


# Backward-compatible alias
preflight_check = reserve_tokens


async def settle_tokens(
    reservation: RateLimitResult,
    actual_tokens: int,
) -> RateLimitResult:
    """
    Settle a previous reservation against the exact same window key.

    Charges `actual_tokens` by atomically adjusting by `reserved - actual`.
    If `actual_tokens == 0` (e.g., provider error or timeout), refunds all
    reserved tokens. Skips Redis if `reservation.failed_open` is True.
    """
    if reservation.failed_open or not reservation.accepted or not reservation.key:
        return reservation

    refund = reservation.reserved_tokens - actual_tokens
    if refund == 0:
        return reservation

    try:
        new_used = int(
            await redis_client.eval(
                _LUA_SETTLE,
                1,
                reservation.key,
                refund,
            )
        )
        remaining_ttl = max(0, reservation.reset_at - int(time.time()))
        return RateLimitResult(
            accepted=True,
            tokens_used=max(0, new_used),
            tokens_limit=reservation.tokens_limit,
            reset_in_seconds=remaining_ttl,
            key=reservation.key,
            reserved_tokens=actual_tokens,
            failed_open=False,
        )
    except Exception as exc:
        logger.warning("Rate limiter settle Redis error: %s", exc)
        return reservation


async def get_current_usage(api_key: str) -> RateLimitResult:
    """
    Return the current token usage without consuming any tokens.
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
            key=key,
        )
    except Exception as exc:
        logger.warning("Rate limiter GET error: %s", exc)
        return RateLimitResult(
            accepted=True,
            tokens_used=0,
            tokens_limit=limit,
            reset_in_seconds=window,
            key=key,
            failed_open=True,
        )
