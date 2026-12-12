"""
Monitoring endpoints.

GET /admin/metrics     – aggregate counters + latency percentiles + queue + circuit breakers (ADMIN_API_KEY)
GET /admin/my-usage    – token budget status for a tenant (ADMIN_API_KEY)
GET /metrics           – Prometheus text exposition endpoint (for scraping)
"""

from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.core.circuit_breaker import all_breaker_snapshots
from app.core.metrics import metrics
from app.core.queue import request_queue
from app.core.rate_limiter import get_current_usage
from app.core.security import verify_admin_key, verify_metrics_key

router = APIRouter(
    prefix="/admin",
    tags=["Monitoring"],
    dependencies=[Depends(verify_admin_key)],
)

prom_router = APIRouter(
    tags=["Monitoring"],
    dependencies=[Depends(verify_metrics_key)],
)


@router.get(
    "/metrics",
    summary="Aggregate gateway metrics: counters, latency percentiles, queue, circuit breakers",
)
async def get_metrics():
    snapshot = await metrics.snapshot()
    snapshot["queue"] = {
        "waiting": request_queue.waiting,
        "max_queue_depth": request_queue.max_queue,
    }
    snapshot["circuit_breakers"] = all_breaker_snapshots()
    return snapshot


@router.get(
    "/my-usage",
    summary="Token budget status for a tenant (admin-protected)",
)
async def get_my_usage(tenant_id: str = "default"):
    """
    Returns current token consumption and remaining budget for `tenant_id`.
    """
    rl = await get_current_usage(tenant_id)
    return {
        "tenant_id": tenant_id,
        "token_budget": {
            "limit": rl.tokens_limit,
            "used": rl.tokens_used,
            "remaining": rl.tokens_remaining,
            "reset_at": rl.reset_at,
            "pct_used": round(rl.pct_used * 100, 1),
            "warning": rl.warning,
        },
    }


@prom_router.get(
    "/metrics",
    summary="Prometheus metrics scrape endpoint",
    include_in_schema=True,
)
async def prometheus_metrics():
    """Expose gateway metrics in Prometheus text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
