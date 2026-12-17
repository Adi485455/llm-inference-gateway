# LLM Inference Gateway

A **production-hardened API gateway** sitting in front of a self-hosted [vLLM](https://github.com/vllm-project/vllm) server and Groq cloud tiers. Built with **FastAPI**, **Redis**, **Nginx**, **asyncio**, and **Prometheus** for predictable latency, multi-tenant token governance, SSE streaming, and horizontal scaling.

---

## Core Capabilities

* **Multi-Replica Admission Control & Deadlines:** `BoundedQueue` (`app/core/queue.py`) divides `MAX_CONCURRENT_REQUESTS` and `MAX_QUEUE_DEPTH` across `REPLICA_COUNT`, shedding excess load immediately with `HTTP 429` (`Retry-After: 2`). Every upstream call is bounded by a single overall `REQUEST_TIMEOUT_SECONDS` deadline (`HTTP 504`).
* **Per-Tenant API Keys & Isolation:** Keys are stored in Redis as `apikey:{sha256}` via `scripts/manage_keys.py` (`create`, `revoke`, `rotate`). Key lookup **never fails open** (`HTTP 503` if Redis is down, `HTTP 401` if invalid/revoked). Rotating a key preserves `tenant_id` so budget usage is not reset.
* **Atomic Token Accounting:** Cache hits return *before* reserving tokens. On cache misses, an atomic Redis Lua script reserves `estimated_prompt + max_tokens` and settles actual usage in a `finally` block (shielded via `asyncio.shield` on client disconnect, with an estimate fallback if upstream omits `usage`). Emits `X-RateLimit-*` headers and `X-Token-Budget-Warning: true` at 80% usage.
* **Tenant-Scoped Caching & Bypass:** Deterministic `SHA-256(tenant_id, model, messages[], temperature, max_tokens)` in Redis (fails open on Redis errors). Supports `bypass_cache: true` and `Cache-Control: no-store` to skip both cache read and write.
* **Cost-Aware Multi-LLM Routing & Distributed Circuit Breakers:** Routes across `fast`, `balanced`, and `powerful` (vLLM) tiers filtered by each tenant's `allowed_tiers` on both primary selection and failover. Circuit breakers (`app/core/circuit_breaker.py`) share state across replicas in Redis using `redis.call('TIME')` and a single `HALF_OPEN` probe lease, with automatic local fallback if Redis is down.
* **SSE Streaming (`stream=true`):** Streams `text/event-stream` (`stream_options: {"include_usage": true}`), pulls the first upstream event before returning `StreamingResponse` (so early failures return `502`/`504` and allow pre-first-chunk failover), emits `event: error` without `[DONE]` on mid-stream failures, replays cache hits as SSE, and releases queue slots / settles tokens on disconnect.
* **HTTP Hardening & TLS Termination:** Nginx (`nginx.conf`) terminates TLS (`443 ssl`), rejects plain HTTP API/admin/metrics requests with `HTTP 403` (never redirecting unencrypted API keys), disables `proxy_buffering` for SSE, and sets `proxy_connect_timeout 2s` + `proxy_next_upstream error timeout` (never retrying `POST` after bytes are sent). Pure ASGI `MaxBodySizeMiddleware` enforces `MAX_REQUEST_BODY_BYTES` on actual bytes received (including chunked requests).
* **Observability:** `RequestIDMiddleware` (`ContextVar`-backed `X-Request-ID` log correlation), `GET /admin/metrics` (`ADMIN_API_KEY`), `GET /admin/my-usage` (`ADMIN_API_KEY`), `GET /metrics` Prometheus exposition (`METRICS_API_KEY`), and `/health` + `/ready` probes.

---

## Architecture

```text
Client (HTTPS :443; plain HTTP :80 API calls -> 403)
  │
  ▼
Nginx Reverse Proxy (TLS termination, proxy_buffering off, proxy_connect_timeout 2s)
  │
  ├──► gateway-1 (:8000) ──┐
  └──► gateway-2 (:8000) ──┼──► [gateway_egress] ──► Groq Cloud API (fast / balanced)
                           │
                    [backend_internal (internal: true, no host ports)]
                           │
                           ├──► Redis 7 (AOF persistence: apikey:*, cache:*, rl:*, cb:*)
                           └──► vLLM Server (powerful, optional GPU backend)
```

---

## Project Structure

```text
llm-inference-gateway/
├── app/
│   ├── api/routes/
│   │   ├── chat.py                # POST /v1/chat/completions (JSON & SSE streaming)
│   │   ├── health.py              # GET /health, GET /ready
│   │   └── metrics.py             # GET /admin/metrics, /admin/my-usage, /metrics
│   ├── core/
│   │   ├── circuit_breaker.py     # Redis TIME distributed circuit breaker + local fallback
│   │   ├── config.py              # Pydantic Settings
│   │   ├── metrics.py             # Bounded deque(maxlen=10_000) P50/P95/P99 store
│   │   ├── middleware.py          # RequestIDMiddleware + MaxBodySizeMiddleware (ASGI)
│   │   ├── prometheus_metrics.py  # Prometheus Counter/Gauge/Histogram definitions
│   │   ├── queue.py               # BoundedQueue divided across REPLICA_COUNT
│   │   ├── rate_limiter.py        # Atomic Redis Lua reserve/settle token budgets
│   │   ├── redis_client.py        # Async Redis pool
│   │   ├── security.py            # Tenant X-API-Key, ADMIN_API_KEY, METRICS_API_KEY
│   │   └── token_counter.py       # Fast char-based token estimation
│   ├── schemas/chat.py            # ChatRequest (max_tokens <= 2048), ChatResponse, etc.
│   ├── services/
│   │   ├── cache.py               # Tenant-isolated SHA-256 cache (fail-open)
│   │   ├── llm_provider.py        # vLLMProvider + GroqProvider (shared httpx client)
│   │   └── router.py              # Cost-aware router + pre-chunk stream failover
│   └── main.py                    # FastAPI app, lifespan httpx pool, optional CORS
├── benchmarks/
│   ├── baseline.md                # Pre-hardening benchmark (simulated 200 ms upstream)
│   └── post_hardening.md          # Post-hardening TLS + 2-replica benchmark (simulated)
├── scripts/
│   ├── manage_keys.py             # CLI: create, revoke, rotate tenant API keys
│   └── soak_test.py               # Sustained load + memory/error soak runner
├── tests/                         # 140 unit, real-Redis integration, and disconnect tests
├── .github/workflows/ci.yml       # Ruff, mypy, and pytest with redis:7-alpine
├── benchmark.py                   # Async latency/throughput benchmark CLI
├── docker-compose.yml             # Redis (internal), 2 gateway replicas, Nginx TLS
├── nginx.conf                     # TLS termination, HTTP 403 API guard, SSE proxy
├── prometheus.yml                 # Multi-replica scrape config using METRICS_API_KEY
├── Dockerfile
├── pyproject.toml                 # Ruff & mypy configuration
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## Setup & Deployment

### 1. Local Python Setup

```bash
git clone https://github.com/Adi485455/llm-inference-gateway.git
cd llm-inference-gateway
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set ADMIN_API_KEY, METRICS_API_KEY, GROQ_API_KEY, GROQ_MODEL_FAST, GROQ_MODEL_BALANCED, and/or VLLM_BASE_URL in .env
```

Start Redis, provision a tenant key, and run the gateway:

```bash
brew services start redis          # or run Redis via Docker
python scripts/manage_keys.py create --tenant acme --budget 100000 --tiers fast,balanced,powerful
uvicorn app.main:app --reload
```

### 2. Multi-Replica Docker Compose (Nginx TLS + Private Redis)

Generate a self-signed certificate locally (`certs/` is gitignored; never commit private keys):

```bash
mkdir -p certs
openssl req -x509 -nodes -newkey rsa:2048 \
  -keyout certs/gateway.key -out certs/gateway.crt -days 365 -subj "/CN=localhost"
docker compose up -d --build
```

Provision a tenant key inside the private `redis` container (which exposes no host ports):

```bash
docker compose exec redis redis-cli PING
# Or run manage_keys.py against your configured Redis instance
```

### 3. Tenant Key Management

```bash
# Create key (raw key is printed once; only SHA-256 hash is stored in Redis)
python scripts/manage_keys.py create --tenant acme --budget 100000 --tiers fast,balanced

# Rotate key (issues new key, revokes old key immediately, keeps tenant_id & budget usage)
python scripts/manage_keys.py rotate --key gw_OLD_KEY

# Revoke key
python scripts/manage_keys.py revoke --key gw_KEY_TO_REVOKE
```

---

## Running Tests & Benchmarks

### Automated Tests, Lint & Type-Check

```bash
pip install -r requirements-dev.txt
ruff check app/ tests/ scripts/ benchmark.py
mypy app/
pytest tests/ -v
```

The test suite contains **140 tests** covering unit invariants, live Redis Lua scripts & TTL expiry (`tests/integration/`), real `uvicorn` TCP streaming disconnect cleanup, Nginx config checks, and tenant isolation.

### Latency Benchmark & Smoke Soak

```bash
# Run against HTTPS Nginx endpoint (use --insecure for local self-signed certs)
python benchmark.py --url https://127.0.0.1 --key gw_YOUR_TENANT_KEY \
  --total 120 --concurrency 30 --warm-fraction 0.20 --insecure

# Soak test (default 3 hours = 10800s)
python scripts/soak_test.py --url https://127.0.0.1 --key gw_YOUR_TENANT_KEY \
  --admin-key YOUR_ADMIN_KEY --duration-seconds 10800 --concurrency 10 --insecure
```

#### Recorded Benchmark Summary *(Simulated Upstream — No GPU)*

All numbers below were measured on macOS against a **simulated OpenAI-compatible upstream** (`200 ms` fixed delay, `--warm-fraction 0.20`, starting from an **empty Redis cache**):

| Concurrency | Baseline (`1` replica, HTTP) | Post-Hardening (`2` replicas, Nginx, TLS) |
|---|---|---|
| **1** (`n=40`) | `4.98 req/s`, P50 `222 ms`, P95 `227 ms`, `0` errors | `4.73 req/s`, P50 `219 ms`, P95 `236 ms`, `0` errors |
| **10** (`n=120`) | `46.14 req/s`, P50 `222 ms`, P95 `263 ms`, `0` errors | `47.72 req/s`, P50 `222 ms`, P95 `256 ms`, `0` errors |
| **30** (`n=120`) | `40.89 req/s`, P50 `780 ms`, P95 `856 ms`, `0` errors | `46.11 req/s`, P50 `624 ms`, P95 `718 ms`, `0` errors |
| **60** (`n=120`) | `36.65 req/s`, P50 `1577 ms`, P95 `1680 ms`, `0` errors | `49.49 req/s`, P50 `1230 ms`, P95 `1341 ms`, `2` (`429` backpressure) |

See [benchmarks/baseline.md](benchmarks/baseline.md) and [benchmarks/post_hardening.md](benchmarks/post_hardening.md) for full details.  
**Soak status:** Only a **20-second smoke soak** (`805/805` OK, `0` errors, steady `~53 MiB` per gateway container) has been executed; a multi-hour soak has not yet been run.

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | None | Liveness probe |
| `GET` | `/ready` | None | Readiness probe (Redis `PING` + vLLM `/models` or Groq `/models` availability check for `GROQ_MODEL_FAST` & `GROQ_MODEL_BALANCED`) |
| `POST` | `/v1/chat/completions` | Tenant `X-API-Key` | Chat completion (JSON or `stream=true` SSE) |
| `GET` | `/admin/metrics` | `ADMIN_API_KEY` | Per-replica JSON counters, P50/P95/P99, queue, breakers |
| `GET` | `/admin/my-usage` | `ADMIN_API_KEY` | Token budget status for a `tenant_id` |
| `GET` | `/metrics` | `METRICS_API_KEY` | Prometheus exposition (`Bearer` or `X-API-Key`) |

---

## Known Limitations

* **Simulated upstream benchmarks only:** No live NVIDIA GPU / vLLM benchmark has been run yet; all recorded benchmarks use a `200 ms` simulated upstream.
* **Short smoke soak only:** Only a 20-second smoke soak was executed locally; a multi-hour soak test remains to be run on a staging/cloud host.
* **Per-replica `/admin/metrics`:** `GatewayMetrics` (`deque(maxlen=10_000)`) is in-process per replica; use Prometheus `/metrics` (`prometheus.yml`) for cluster-wide aggregation.
* **Exact-match caching only:** Semantic similarity caching is not implemented.
* **No OpenTelemetry or CI container scan:** Request tracing uses `X-Request-ID` in logs; OpenTelemetry span export and CI image vulnerability scanning are not implemented.

---

## License

MIT
