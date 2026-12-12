"""
Redis-backed prompt-level response cache.

Cache key: SHA-256( JSON{ model, messages, temperature, max_tokens } )
  – deterministic across restarts / processes
  – includes generation params so different temperature / token budgets
    get separate entries

A GET before each inference call gives us the ~15-20 % hit rate on
repeated / benchmark prompts reported in the README.
"""

import hashlib
import json
import logging

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


def generate_cache_key(
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> str:
    """Return a stable hex digest that uniquely identifies this request."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    return f"llm_gateway:cache:{digest}"


async def get_cached_response(key: str) -> str | None:
    try:
        val = await redis_client.get(key)
        return str(val) if val is not None else None
    except Exception:
        logger.warning("Redis GET failed for key %s – treating as cache miss", key)
        return None


async def set_cached_response(key: str, response: str) -> None:
    try:
        await redis_client.set(key, response, ex=settings.cache_ttl_seconds)
    except Exception:
        logger.warning("Redis SET failed for key %s – response not cached", key)
