import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.demo import router as demo_router
from app.api.routes.health import router as health_router
from app.api.routes.metrics import prom_router
from app.api.routes.metrics import router as metrics_router
from app.core.config import settings
from app.core.middleware import MaxBodySizeMiddleware, RequestIDFilter, RequestIDMiddleware
from app.core.redis_client import redis_client
from app.core.security import hash_api_key


def _configure_logging() -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s [%(request_id)s] %(name)s – %(message)s",
        force=True,
    )
    req_filter = RequestIDFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(req_filter)


_configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import json

    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(60, connect=5),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )

    if settings.demo_api_key:
        try:
            key_hash = hash_api_key(settings.demo_api_key)
            demo_record = {
                "tenant_id": "public-demo",
                "status": "active",
                "budget": settings.demo_token_budget,
                "allowed_tiers": ["fast", "balanced"],
            }
            await redis_client.set(f"apikey:{key_hash}", json.dumps(demo_record))
            logger.info(
                "Seeded public-demo tenant key (budget=%d, tiers=fast,balanced)",
                settings.demo_token_budget,
            )
        except Exception as exc:
            logger.warning("Could not seed DEMO_API_KEY in Redis on startup: %s", exc)
    logger.info(
        "Starting %s (env=%s, vllm_url=%s)",
        settings.app_name,
        settings.app_env,
        settings.vllm_base_url or "groq-cloud",
    )
    try:
        yield
    finally:
        await app.state.http.aclose()
        await redis_client.aclose()
        logger.info("Shutdown complete.")


app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
    description=(
        "A production-grade API gateway in front of a self-hosted vLLM server "
        "(and Groq cloud tiers). Features: bounded request queue with backpressure, "
        "Redis prompt-level response caching, atomic token rate limiting, "
        "cost-aware multi-LLM routing with circuit breakers, request-ID tracing, "
        "and Prometheus observability."
    ),
    lifespan=lifespan,
)

app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_request_body_bytes)
app.add_middleware(RequestIDMiddleware)

if settings.cors_origins:
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-API-Key", "Cache-Control", "X-Request-ID"],
            expose_headers=[
                "X-Request-ID",
                "X-RateLimit-Limit",
                "X-RateLimit-Remaining",
                "X-RateLimit-Reset",
                "X-Token-Budget-Warning",
            ],
        )

app.include_router(demo_router)
app.include_router(health_router)
app.include_router(chat_router)
app.include_router(metrics_router)
app.include_router(prom_router)
