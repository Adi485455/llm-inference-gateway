"""
Redis-backed prompt-level response cache, isolated per tenant.

Cache key: llm_gateway:cache:{tenant_id}:{SHA-256(tenant_id, model, messages, temp, max_tokens)}
Ensures tenants never read or overwrite each other's cached responses.
"""

import hashlib
import json
import logging

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)


def generate_cache_key(
    tenant_id: str,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> str:
    """Return a deterministic, tenant-isolated cache key."""
    payload = {
        "tenant_id": tenant_id,
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    return f"llm_gateway:cache:{tenant_id}:{digest}"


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
