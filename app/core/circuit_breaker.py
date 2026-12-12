"""
Distributed per-provider circuit breaker backed by Redis (with local fallback).

Features
────────
• Uses Redis server `TIME` inside Lua scripts so cooldowns & probe leases
  never depend on clock sync across replicas.
• Allows only ONE half-open probe across all replicas at a time, guarded by
  a `probe_until` lease expiry so a crashed replica cannot hold it forever.
• Falls back seamlessly to a local in-memory breaker if Redis is unreachable.
"""

import asyncio
import contextlib
import logging
import time
from enum import Enum

from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


_LUA_CB_CAN_ATTEMPT = """
local key = KEYS[1]
local recovery = tonumber(ARGV[1])
local probe_ttl = tonumber(ARGV[2])

local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000.0

local state = redis.call('HGET', key, 'state')
if not state or state == 'closed' then
    return {'closed', 1}
end

if state == 'open' then
    local opened_at = tonumber(redis.call('HGET', key, 'opened_at') or '0')
    if (now - opened_at) >= recovery then
        redis.call('HSET', key, 'state', 'half_open', 'probe_until', tostring(now + probe_ttl))
        return {'half_open', 1}
    end
    return {'open', 0}
end

-- half_open: allow only one probe across all replicas until probe_until expires
local probe_until = tonumber(redis.call('HGET', key, 'probe_until') or '0')
if now < probe_until then
    return {'half_open', 0}
end

-- Previous probe lease expired (e.g. probing replica crashed) -> grant new lease
redis.call('HSET', key, 'probe_until', tostring(now + probe_ttl))
return {'half_open', 1}
"""

_LUA_CB_FAILURE = """
local key = KEYS[1]
local threshold = tonumber(ARGV[1])

local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000.0

local state = redis.call('HGET', key, 'state') or 'closed'
local count = tonumber(redis.call('HINCRBY', key, 'failure_count', 1))

if state == 'half_open' then
    redis.call('HSET', key, 'state', 'open', 'opened_at', tostring(now))
    redis.call('HDEL', key, 'probe_until')
    return {'open', count}
end

if state == 'closed' and count >= threshold then
    redis.call('HSET', key, 'state', 'open', 'opened_at', tostring(now))
    redis.call('HDEL', key, 'probe_until')
    return {'open', count}
end

redis.call('HSET', key, 'state', state)
return {state, count}
"""

_LUA_CB_SUCCESS = """
local key = KEYS[1]
redis.call('HSET', key, 'state', 'closed', 'failure_count', 0)
redis.call('HDEL', key, 'opened_at', 'probe_until')
return 'closed'
"""


class CircuitBreaker:
    """
    Async circuit breaker for a single LLM provider, shared via Redis across replicas.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        probe_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.probe_timeout = probe_timeout
        self._key = f"llm_gateway:cb:{name}"

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._local_probe_until: float = 0.0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._state == CircuitState.OPEN

    async def can_attempt(self) -> bool:
        try:
            raw = await redis_client.eval(  # type: ignore[misc]
                _LUA_CB_CAN_ATTEMPT,
                1,
                self._key,
                self.recovery_timeout,
                self.probe_timeout,
            )
            state_str, allowed = str(raw[0]), bool(int(raw[1]))
            self._state = CircuitState(state_str)
            return allowed
        except Exception as exc:
            logger.warning("CircuitBreaker[%s] Redis unavailable, using local fallback: %s", self.name, exc)
            return await self._local_can_attempt()

    async def _local_can_attempt(self) -> bool:
        async with self._lock:
            now = time.monotonic()
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.OPEN:
                if (now - (self._opened_at or 0.0)) >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._local_probe_until = now + self.probe_timeout
                    return True
                return False
            # HALF_OPEN local single-probe guard
            if now < self._local_probe_until:
                return False
            self._local_probe_until = now + self.probe_timeout
            return True

    async def record_success(self) -> None:
        with contextlib.suppress(Exception):
            await redis_client.eval(_LUA_CB_SUCCESS, 1, self._key)  # type: ignore[misc]
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._local_probe_until = 0.0

    async def record_failure(self) -> None:
        try:
            raw = await redis_client.eval(  # type: ignore[misc]
                _LUA_CB_FAILURE,
                1,
                self._key,
                self.failure_threshold,
            )
            state_str, count = str(raw[0]), int(raw[1])
            self._state = CircuitState(state_str)
            self._failure_count = count
            if self._state == CircuitState.OPEN:
                self._opened_at = time.monotonic()
            return
        except Exception:
            await self._local_record_failure()

    async def _local_record_failure(self) -> None:
        async with self._lock:
            self._failure_count += 1
            if self._state == CircuitState.HALF_OPEN or (
                self._state == CircuitState.CLOSED
                and self._failure_count >= self.failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._local_probe_until = 0.0

    def snapshot(self) -> dict:
        return {
            "state": self._state.value,
            "failure_count": self._failure_count,
            "opened_at": self._opened_at,
        }


_breakers: dict[str, CircuitBreaker] = {}


def get_breaker(alias: str) -> CircuitBreaker:
    if alias not in _breakers:
        _breakers[alias] = CircuitBreaker(
            name=alias,
            failure_threshold=5,
            recovery_timeout=30.0,
            probe_timeout=30.0,
        )
    return _breakers[alias]


def all_breaker_snapshots() -> dict[str, dict]:
    return {alias: cb.snapshot() for alias, cb in _breakers.items()}
