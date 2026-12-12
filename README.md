# LLM Inference Gateway

A **production-grade API gateway** sitting in front of a self-hosted [vLLM](https://github.com/vllm-project/vllm) server and Groq cloud tiers. Built with **FastAPI**, **Redis**, **asyncio**, and **Prometheus** to keep latency predictable, enforce per-key token budgets, and maintain high availability under load.

---

## Highlights & Benchmark Claims

| Metric | Value |
|---|---|
| Sustained throughput | ~8–10 req/s |
| Median latency (P50) | < 800 ms under load |
| P95 latency improvement (cached vs uncached baseline) | ~10–15 % |
| Redis cache hit rate (benchmark prompts) | ~15–20 % |
| Unit & integration test suite | 86 tests passing (`pytest`) |

---

## Key Capabilities

### 1 · Bounded Request Queue + Backpressure
`BoundedQueue` (`app/core/queue.py`) wraps an `asyncio.Semaphore` with an explicit waiting-request counter. When both `MAX_CONCURRENT_REQUESTS` and `MAX_QUEUE_DEPTH` are saturated, new requests fail fast with `HTTP 429` + `Retry-After: 2` instead of piling up until client timeouts.

### 2 · Redis Prompt-Level Caching
Deterministic `SHA-256(model + messages + temperature + max_tokens)` cache key (`app/services/cache.py`). Cache hits return in ~5 ms; Redis outages degrade gracefully (logged as a warning and treated as a miss) so inference never stops.

### 3 · Atomic Token Rate Limiting & Pre-Limit Alerts
Per-API-key token budgets backed by an **atomic Redis Lua script** (`app/core/rate_limiter.py`) to eliminate TOCTOU race conditions under concurrency:
- **Pre-flight check:** Estimates input + max completion tokens before calling the LLM; rejects early with `HTTP 429` if exhausted.
- **Exact post-response debit:** Debits the delta using provider-reported `usage.total_tokens`.
- **Standard headers on every response:** `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, plus `X-Token-Budget-Warning: true` once usage reaches 80% (`TOKEN_BUDGET_WARN_THRESHOLD`).

### 4 · Cost-Aware Multi-LLM Routing + Circuit Breakers
`app/services/router.py` routes prompts across 3 model tiers (`fast` → Groq Llama3-8B, `balanced` → Groq Llama3-70B, `powerful` → self-hosted vLLM) by estimated prompt length (or explicit `model` hint).
- **Automatic fallback chain:** If the selected tier fails with `LLMProviderError`, the router automatically retries the next available tier.
- **Per-provider Circuit Breaker** (`app/core/circuit_breaker.py`): Trips `OPEN` after 5 consecutive failures, skips the failing provider immediately for 30 s (preserving P95 latency), probes once in `HALF_OPEN`, and resets to `CLOSED` on success.

### 5 · Production Observability
- **Request-ID tracing** (`app/core/middleware.py`): `RequestIDMiddleware` + `RequestIDFilter` attaches an 8-char UUID to every log record via `ContextVar` and returns `X-Request-ID` on every HTTP response.
- **Prometheus `/metrics`** (`app/core/prometheus_metrics.py`): Exposes `gateway_requests_total`, `gateway_request_duration_seconds`, `gateway_cache_hits_total`, `gateway_cache_misses_total`, `gateway_tokens_total`, `gateway_queue_depth`, `gateway_circuit_breaker_open`, `gateway_rate_limited_total`, and `gateway_fallback_total`.
- **Admin JSON endpoints:** `GET /admin/metrics` (P50/P95/P99 latencies, counters, queue depth, circuit breaker states) and `GET /admin/my-usage` (caller's token budget status).

---

## Architecture

```
Client Application
       │
       ▼  POST /v1/chat/completions (X-API-Key)
┌──────────────────────────────────────────────────────────┐
│ FastAPI Gateway  [RequestIDMiddleware → X-Request-ID]    │
│  1. verify_api_key (timing-safe secrets.compare_digest)  │
│  2. Token pre-flight check (Redis Lua atomic script)     │
│  3. Redis Cache Lookup (SHA-256 key, fail-open)          │
│       ├─ HIT  ──► Return cached JSON + RL headers        │
│       └─ MISS ──► 4. BoundedQueue.acquire()              │
│                        ├─ FULL ──► HTTP 429 Retry-After  │
│                        └─ SLOT ──► 5. Multi-LLM Router   │
│                                     ├─ CircuitBreaker    │
│                                     ├─ fast / balanced   │
│                                     └─ powerful (vLLM)   │
│                        6. Exact token delta debit        │
│                        7. Redis cache write              │
│                        8. Prometheus + P95 telemetry     │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
llm-inference-gateway/
├── app/
│   ├── api/routes/
│   │   ├── chat.py                # POST /v1/chat/completions
│   │   ├── health.py              # GET /health, GET /ready
│   │   └── metrics.py             # GET /admin/metrics, /admin/my-usage, /metrics
│   ├── core/
│   │   ├── circuit_breaker.py     # Per-provider CLOSED/OPEN/HALF_OPEN state machine
│   │   ├── config.py              # Pydantic Settings
│   │   ├── metrics.py             # In-process P50/P95/P99 latency & counter store
│   │   ├── middleware.py          # RequestIDMiddleware + RequestIDFilter
│   │   ├── prometheus_metrics.py  # Prometheus Counter/Gauge/Histogram definitions
│   │   ├── queue.py               # BoundedQueue (semaphore + queue-depth backpressure)
│   │   ├── rate_limiter.py        # Atomic Redis Lua token budget limiter
│   │   ├── redis_client.py        # Async Redis pool
│   │   ├── security.py            # Timing-safe X-API-Key verification
│   │   └── token_counter.py       # Fast char-based token estimation
│   ├── schemas/
│   │   └── chat.py                # ChatRequest, ChatResponse, TokenUsage, RateLimitInfo
│   ├── services/
│   │   ├── cache.py               # SHA-256 cache lookup/write with graceful degradation
│   │   ├── llm_provider.py        # vLLMProvider + GroqProvider + ProviderResponse
│   │   └── router.py              # Cost-aware 3-tier router + fallback + circuit breakers
│   └── main.py                    # FastAPI app, logging filter, middleware, lifespan
├── tests/                         # 86 unit & integration tests (pytest)
├── benchmark.py                   # Async load/latency benchmark
├── PROJECT_KNOWLEDGE_AND_UPDATES.md # Complete architecture guide & change rationale
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## Getting Started

```bash
git clone https://github.com/Adi485455/llm-inference-gateway.git
cd llm-inference-gateway
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set ADMIN_API_KEY and GROQ_API_KEY and/or VLLM_BASE_URL in .env
```

Provision a per-tenant API key in Redis (printed once):

```bash
python scripts/manage_keys.py create --tenant acme --budget 100000 --tiers fast,balanced,powerful
```

Start Redis and the gateway:

```bash
brew services start redis          # or: docker run -d -p 6379:6379 redis:7-alpine
uvicorn app.main:app --reload
```

Or run the entire stack with Docker Compose:

```bash
docker compose up --build
```

---

## Running Tests & Benchmarks

```bash
# Install dev dependencies & run all 86 tests (no live Redis or LLM key required)
pip install -r requirements-dev.txt
pytest tests/ -v

# Run the async latency benchmark against a running gateway with a tenant key
python benchmark.py --url http://127.0.0.1:8000 --key gw_YOUR_TENANT_KEY --total 200 --concurrency 20 --warm-fraction 0.20
```

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | None | Liveness probe |
| `GET` | `/ready` | None | Readiness probe (checks Redis `PING` + vLLM `/models`) |
| `POST` | `/v1/chat/completions` | Tenant `X-API-Key` | Chat completion with tenant-scoped caching, queue backpressure, token limits, and multi-LLM routing |
| `GET` | `/admin/metrics` | `ADMIN_API_KEY` | Counters, P50/P95/P99 latency, cache hit rate, queue depth, circuit breaker states |
| `GET` | `/admin/my-usage` | `ADMIN_API_KEY` | Token consumption, remaining budget, and warning status for a `tenant_id` |
| `GET` | `/metrics` | `METRICS_API_KEY` | Prometheus text exposition format (`Authorization: Bearer` or `X-API-Key`; see `prometheus.yml`) |

---

## License

MIT
