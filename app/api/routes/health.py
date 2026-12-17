"""
Health and readiness probes.

/health  – liveness   (is the process up?)
/ready   – readiness  (can it serve traffic? checks Redis + vLLM / Groq models)
"""

import logging

import httpx
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.redis_client import redis_client

router = APIRouter(tags=["Health"])
logger = logging.getLogger(__name__)

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"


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

    client: httpx.AsyncClient | None = getattr(request.app.state, "http", None)

    # ── LLM backend (vLLM and/or Groq) ──────────────────────────────────────
    if settings.vllm_base_url:
        try:
            if client is not None:
                r = await client.get(f"{settings.vllm_base_url}/models", timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as tmp:
                    r = await tmp.get(f"{settings.vllm_base_url}/models")
            checks["llm_backend"] = "ok" if r.is_success else f"http_{r.status_code}"
            if not r.is_success:
                healthy = False
        except Exception as exc:
            checks["llm_backend"] = f"error: {exc}"
            healthy = False
            logger.warning("Readiness: vLLM backend unavailable – %s", exc)
    elif settings.groq_api_key:
        try:
            headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
            if client is not None:
                r = await client.get(GROQ_MODELS_URL, headers=headers, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as tmp:
                    r = await tmp.get(GROQ_MODELS_URL, headers=headers)

            if not r.is_success:
                checks["llm_backend"] = f"groq_error: HTTP {r.status_code}"
                healthy = False
            else:
                available = {m.get("id") for m in r.json().get("data", []) if m.get("id")}
                configured = [settings.groq_model_fast, settings.groq_model_balanced]
                missing = [m for m in configured if m not in available]
                if missing:
                    checks["llm_backend"] = (
                        f"model_not_available: {', '.join(missing)} not found in Groq account"
                    )
                    healthy = False
                    logger.warning("Readiness: %s", checks["llm_backend"])
                else:
                    checks["llm_backend"] = "ok"
        except Exception as exc:
            checks["llm_backend"] = f"groq_error: {exc}"
            healthy = False
            logger.warning("Readiness: Groq check failed – %s", exc)
    else:
        checks["llm_backend"] = "not_configured"
        healthy = False

    code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=code,
        content={"status": "ready" if healthy else "degraded", "checks": checks},
    )
