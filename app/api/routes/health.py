"""
Health and readiness probes.

/health  – liveness   (is the process up?)
/ready   – readiness  (can it serve traffic? checks Redis + LLM backend)
"""

import logging

import httpx
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.redis_client import redis_client

router = APIRouter(tags=["Health"])
logger = logging.getLogger(__name__)


@router.get("/health", summary="Liveness probe")
def health_check():
    return {"status": "ok", "service": "llm-inference-gateway"}


@router.get("/ready", summary="Readiness probe – checks Redis and LLM backend")
async def readiness_check(request: Request):
    checks: dict[str, str] = {}
    healthy = True

    # ── Redis ────────────────────────────────────────────────────────────────
    try:
        await redis_client.ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {exc}"
        healthy = False
        logger.warning("Readiness: Redis unavailable – %s", exc)

    # ── LLM backend (vLLM or Groq) ───────────────────────────────────────────
    if settings.vllm_base_url:
        try:
            client: httpx.AsyncClient = request.app.state.http
            r = await client.get(f"{settings.vllm_base_url}/models", timeout=5.0)
            checks["llm_backend"] = "ok" if r.is_success else f"http_{r.status_code}"
            if not r.is_success:
                healthy = False
        except Exception as exc:
            checks["llm_backend"] = f"error: {exc}"
            healthy = False
            logger.warning("Readiness: vLLM backend unavailable – %s", exc)
    else:
        # Groq is external; skip deep check
        checks["llm_backend"] = "groq_cloud (not checked)"

    code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=code,
        content={"status": "ready" if healthy else "degraded", "checks": checks},
    )
