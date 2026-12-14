"""
Per-tenant API-key authentication and admin authentication.

Tenant keys
───────────
Stored in Redis under `apikey:{sha256(raw_key)}` as JSON:
  {
    "tenant_id": "acme-prod",
    "status": "active",
    "budget": 100000,
    "allowed_tiers": ["fast", "balanced", "powerful"]
  }

Auth NEVER fails open: if Redis is unreachable or returns an error,
requests are rejected with HTTP 503.

Admin keys
──────────
Admin endpoints (/admin/*) require the separate `ADMIN_API_KEY` env var.
If `ADMIN_API_KEY` is unset (empty), ALL admin requests are rejected.
"""

import hashlib
import json
import logging
import secrets
from dataclasses import dataclass

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)
bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    budget: int
    allowed_tiers: list[str]
    key_hash: str


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def verify_api_key(
    api_key: str | None = Security(api_key_header),
) -> TenantContext:
    """
    Validate a tenant API key against Redis (`apikey:{sha256}`).
    Never fails open on Redis errors.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )

    digest = hash_api_key(api_key)
    redis_key = f"apikey:{digest}"

    try:
        raw_record = await redis_client.get(redis_key)
    except Exception as exc:
        logger.error("Auth Redis lookup failed (fail-closed): %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service unavailable",
        ) from exc

    if not raw_record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )

    try:
        data = json.loads(str(raw_record))
        tenant_id = str(data["tenant_id"])
        key_status = str(data.get("status", "revoked"))
        budget = int(data.get("budget", settings.token_budget_per_key))
        allowed_tiers = [str(t) for t in data.get("allowed_tiers", [])]
    except (ValueError, KeyError, TypeError) as exc:
        logger.error("Malformed API key record for %s: %s", digest[:12], exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key record",
        ) from exc

    if key_status != "active":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key has been revoked",
        )

    return TenantContext(
        tenant_id=tenant_id,
        budget=budget,
        allowed_tiers=allowed_tiers,
        key_hash=digest,
    )


async def verify_admin_key(
    api_key: str | None = Security(api_key_header),
) -> str:
    """
    Validate the admin key for /admin/* routes.
    Rejects ALL requests if ADMIN_API_KEY is unset.
    """
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin API key is not configured",
        )

    if not api_key or not secrets.compare_digest(api_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin API key",
        )

    return api_key


async def verify_metrics_key(
    api_key: str | None = Security(api_key_header),
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> str:
    """
    Validate the Prometheus scrape key for GET /metrics.
    Accepts Authorization: Bearer <key> or X-API-Key: <key>.
    Rejects ALL scrapes if METRICS_API_KEY is unset.
    """
    if not settings.metrics_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Metrics API key is not configured",
        )

    candidate = bearer.credentials if bearer is not None else api_key
    if not candidate or not secrets.compare_digest(candidate, settings.metrics_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing metrics API key",
        )

    return candidate
