# LLM Inference Gateway — Complete Guide, How It Works & All Updates

> **What this file is:** Your single, easy-to-understand reference for the entire **LLM Inference Gateway** project—what it does, why every technology was chosen, every update made from the original starter code to `v2.0.0`, how a request flows through the system step by step, free-tier cloud deployment options, and how to explain it all clearly in an interview.

---

## 1. The Big Picture (In Simple Language)

Imagine you built an AI app and users start sending requests to an LLM (Large Language Model). If your app calls the LLM directly without a gateway:
1. **Traffic spikes crash or freeze the server:** 200 people ask questions at once → the GPU/backend gets overloaded → everyone waits 30+ seconds and times out.
2. **You pay / waste GPU time on repeated questions:** If 20% of users ask *"What is Redis?"* or *"Explain binary search"*, the model recomputes the exact same answer every time.
3. **One user can burn your entire budget:** Someone puts a script in a loop and burns 1,000,000 tokens in 10 minutes.
4. **One model size wastes money or quality:** Sending *"Hi, summarize this 1-line text"* to a massive 70B model wastes money; sending a huge 3,000-token document to a tiny model hits limits or gives weak answers.
5. **If one provider goes down, your whole app breaks:** If Groq or vLLM has a 503 outage, users see errors.

**This FastAPI Gateway solves all 5 problems** by sitting in front of the LLM backends as a smart traffic controller, cache, budget guard, and health monitor.

---

## 2. Why These Technologies? (Plain-English Explanations)

### Why a Self-Hosted LLM (vLLM) instead of just a Cloud API or a CLI tool?
* **Why NOT a CLI LLM (like spawning `claude` CLI via `subprocess`)?**
  Spawning a terminal CLI process for every HTTP request is slow (OS process startup overhead), cannot reuse HTTP/TLS connections, breaks under 20+ concurrent users, and gives messy terminal output instead of structured JSON (`usage.prompt_tokens`, `completion_tokens`). Production gateways always talk over **HTTP APIs** (`httpx.AsyncClient`), never CLI subprocesses.
* **Why do companies self-host open-source models instead of only calling OpenAI/Claude?**
  1. **Privacy & Compliance:** Banks, healthcare, and enterprises often cannot send customer data to external third-party servers. They run open-weights models (like Llama-3) inside their own private cloud.
  2. **Cost at Scale:** At small traffic, paying per-token to Groq/OpenAI/Claude is cheaper. At millions of requests/day, per-token bills explode—renting a GPU has a **fixed hourly cost** (\$0 per token).
  3. **Custom Fine-Tuned Models:** Companies host their own fine-tuned weights.
  4. **Why `BoundedQueue` + GPU benchmarking exist on your resume:** Cloud providers manage their own GPUs. When you **self-host vLLM**, *you* own the GPU. If too many requests hit it simultaneously, VRAM fills up and latency spikes—which is why your gateway needs admission control (`BoundedQueue`) and backpressure.

### Why specifically **vLLM** (and not HuggingFace `transformers` or Ollama)?
* **Llama-3 / Mistral / Qwen** are the *models* (the weights). **vLLM** is the *inference server* that runs them.
* **HuggingFace `transformers` (`model.generate()`):** Built for research/single scripts. Under concurrent load it wastes 60–80% of GPU VRAM on static KV-cache memory.
* **Ollama / `llama.cpp`:** Built for single users on personal laptops/Macs, not multi-tenant production GPU servers.
* **vLLM:** Uses **PagedAttention** (virtualizes KV-cache memory like OS paging so almost zero VRAM is wasted) and **Continuous Batching** (swaps finished requests out and new ones in at every token step). That gives **10–24× higher throughput** on the same GPU—cutting GPU costs dramatically.

### What Model Is Configured & Is vLLM Running Right Now?
* **Configured models:**
  * **vLLM (`powerful` tier):** Defaults to `meta-llama/Llama-3-8b-instruct` (configurable via `VLLM_MODEL` in `.env`).
  * **Groq Cloud (`fast` & `balanced` tiers):** Uses `llama3-8b-8192` (`fast`) and `llama3-70b-8192` (`balanced`).
* **Current local state (Two-Mode Design):**
  * Running vLLM requires an **NVIDIA CUDA GPU** (an 8B model needs ~16 GB VRAM). On a MacBook or GPU-free server, `VLLM_BASE_URL` is left empty in `.env`, so the router automatically skips the vLLM tier and runs smoothly on **Groq**.
  * On a Linux/cloud machine with an NVIDIA GPU, you simply uncomment the `vllm:` service in `docker-compose.yml`, set `HF_TOKEN`, and set `VLLM_BASE_URL=http://localhost:8001/v1` in `.env`—no code changes needed.

---

## 3. All Updates Made (From Starter Code → Production `v2.0.0`)

### What Was in the Original Starter Project
Originally, the repo was a minimal ~280-line prototype:
- Only `GroqProvider` existed (no `vLLMProvider` at all).
- Concurrency was just `asyncio.Semaphore(5)`—excess requests waited in an unbounded queue until timeouts.
- Caching hashed only `(model, single_message)` and crashed the endpoint with `503` if Redis went down.
- Metrics only tracked average latency (no P50/P95/P99 or cache hit rate).
- Zero tests, no `benchmark.py`, no `Dockerfile`, no rate limiting, no multi-LLM routing, no circuit breakers, and no Prometheus/request-ID tracing.

---

### Stage 0 Updates — Matching All Resume Claims
1. **Bounded Queue & Backpressure ([app/core/queue.py](app/core/queue.py)):**
   * Replaced `app/core/limits.py` with `BoundedQueue(max_concurrent=10, max_queue=50)`.
   * **How it works:** Keeps two numbers—active slots (`asyncio.Semaphore`) and waiting requests (`_waiting` protected by `asyncio.Lock`). If `_waiting >= 50`, `acquire()` immediately returns `False` and the API responds with `HTTP 429` + `Retry-After: 2`.
   * **Why:** Prevents thousands of coroutines from piling up in memory and timing out together under load.
2. **Self-Hosted vLLM Support ([app/services/llm_provider.py](app/services/llm_provider.py)):**
   * Added `vLLMProvider` alongside `GroqProvider`, sharing an async `httpx` `_post()` helper and returning a unified `ProviderResponse` dataclass (text + model + exact token counts).
3. **Resilient Redis Caching ([app/services/cache.py](app/services/cache.py)):**
   * Cache key is now `SHA-256(model + full messages[] + temperature + max_tokens)`.
   * **Why:** Changing temperature or the system prompt must produce a different key so users never get wrong cached answers. Wrapped `get`/`set` in `try/except` so a Redis outage **fails open** (logged as a warning, treated as a cache miss) rather than breaking inference.
4. **Latency Percentiles & Health Probes ([app/core/metrics.py](app/core/metrics.py), [app/api/routes/health.py](app/api/routes/health.py)):**
   * Added exact `P50`, `P95`, `P99`, `avg`, and `cache_hit_rate` calculations.
   * Added `GET /ready` to check Redis `PING` and vLLM `/models` (separating liveness `/health` from readiness `/ready`).
5. **Benchmarking & Docker ([benchmark.py](benchmark.py), [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)):**
   * Built an async load test script (`--total`, `--concurrency`, `--warm-fraction 0.20`) that measures throughput (`req/s`), cache hit rate, and cached vs. uncached P50/P95/P99.
   * Added `Dockerfile` and `docker-compose.yml` (FastAPI + Redis 7 + optional GPU vLLM service).

---

### Phase 1 Updates — Token Budgets, Pre-Limit Alerts & Smart Multi-LLM Routing
1. **Fast Token Estimation ([app/core/token_counter.py](app/core/token_counter.py)):**
   * Estimates tokens before calling the LLM using `len(text) // 4` plus per-message overhead (~4 tokens/message). Zero external tokenizer downloads, runs in microseconds.
2. **Atomic Redis Lua Token Rate Limiter ([app/core/rate_limiter.py](app/core/rate_limiter.py)):**
   * **How it works:**
     1. Each API key is hashed (`sha256[:16]`) so raw secrets never appear in Redis keys (`llm_gateway:rl:<hash>`).
     2. A **Redis Lua script (`_LUA_CONSUME`)** checks the current count and increments it (`INCRBY` + `EXPIRE`) in **one atomic server-side step**—eliminating TOCTOU race conditions when many requests arrive at once.
     3. **Two-phase accounting:** Before calling the LLM, `preflight_check()` checks `estimated_prompt + max_tokens` and rejects early with `HTTP 429` if over budget. After the LLM responds, `consume_tokens()` debits any extra tokens using the provider's exact `usage.total_tokens`.
     4. **Pre-limit Alert (80% threshold):** Once usage reaches `TOKEN_BUDGET_WARN_THRESHOLD` (default `0.80`), every response sets `rate_limit.warning = true` in JSON and adds `X-Token-Budget-Warning: true` in HTTP headers alongside `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset`.
     5. **Fail-open:** If Redis fails, requests are allowed through with a warning log.
   * Added `GET /admin/my-usage` ([app/api/routes/metrics.py](app/api/routes/metrics.py)) so callers can inspect their budget without spending tokens.
3. **Cost-Aware Multi-LLM Router ([app/services/router.py](app/services/router.py)):**
   * **How it works:**
     - `< 500` estimated tokens → **`fast`** (`Groq Llama3-8B`, \$0.05/1k tokens)
     - `500–2,000` tokens → **`balanced`** (`Groq Llama3-70B`, \$0.59/1k tokens)
     - `> 2,000` tokens → **`powerful`** (self-hosted `vLLM`, \$0/token, 32k context)
     - Callers can also override auto-routing by passing `"model": "fast" | "balanced" | "powerful"`.
   * **Automatic Fallback:** Builds an ordered fallback chain (`[preferred, ...others]`). If the primary provider raises `LLMProviderError`, it automatically tries the next available tier and records `fallback_count`.

---

### Phase 2 Updates — Circuit Breakers, Request-ID Tracing, Prometheus & 86 Tests
1. **Per-Provider Circuit Breaker ([app/core/circuit_breaker.py](app/core/circuit_breaker.py), wired in [app/services/router.py](app/services/router.py)):**
   * **Why:** Without a circuit breaker, if the primary provider is down, *every* request waits for a timeout before falling back—destroying P95 latency.
   * **How the 3 states work:**
     - **`CLOSED` (Normal):** Requests pass through. Any success resets failure count to `0`.
     - **`OPEN` (Tripped):** After **5 consecutive failures**, the breaker opens for **30 seconds**. The router skips this provider in **0 ms** without making a network call.
     - **`HALF_OPEN` (Probing):** After 30s, 1 probe request is allowed. Success → `CLOSED`; failure → `OPEN` for another 30s.
   * Live breaker states are exposed in `GET /admin/metrics` under `"circuit_breakers"`.
2. **Request-ID Middleware & Correlated Logging ([app/core/middleware.py](app/core/middleware.py), wired in [app/main.py](app/main.py)):**
   * **How it works:** `RequestIDMiddleware` generates an 8-character UUID per request, stores it in a Python `ContextVar` (coroutine-safe—unlike `threading.local`, which breaks in async servers where one thread runs hundreds of requests), and sets `X-Request-ID` on the response.
   * `RequestIDFilter` is attached to root logging handlers so **every** log line across all modules automatically includes `[a1b2c3d4]`.
3. **Prometheus Observability ([app/core/prometheus_metrics.py](app/core/prometheus_metrics.py), wired in [app/api/routes/chat.py](app/api/routes/chat.py) & [app/api/routes/metrics.py](app/api/routes/metrics.py)):**
   * Added `GET /metrics` returning standard Prometheus text format with:
     - `gateway_requests_total` (by `status`, `tier`, `cached`)
     - `gateway_request_duration_seconds` (Histogram with buckets `0.05s` to `5.0s`)
     - `gateway_cache_hits_total` & `gateway_cache_misses_total`
     - `gateway_tokens_total` (by `tier`)
     - `gateway_queue_depth` (Gauge)
     - `gateway_circuit_breaker_open` (Gauge per provider)
     - `gateway_rate_limited_total` & `gateway_fallback_total`
4. **Automated Test Suite (`tests/` — 86 Passing Tests):**
   * Added unit & HTTP integration tests covering every component with mocked Redis/LLM calls (`pytest tests/ -v` passes **86/86 in 0.55s**).

---

## 4. How One Request Flows Through the System (Step-by-Step)

```
Client sends POST /v1/chat/completions  (Header: X-API-Key)
  │
  ├─► 1. RequestIDMiddleware
  │       Creates 8-char request_id → binds to ContextVar → adds X-Request-ID header
  │
  ├─► 2. verify_api_key()
  │       Timing-safe secrets.compare_digest() check → 401 if invalid
  │
  ├─► 3. preflight_check() [Redis Lua]
  │       Estimates tokens → checks atomic Redis budget → 429 if exhausted
  │
  ├─► 4. Redis Cache Lookup
  │       SHA-256(model + messages + temp + max_tokens)
  │       ├─ HIT  → returns JSON immediately (~5 ms, cached=true) + rate-limit headers
  │       └─ MISS → continues
  │
  ├─► 5. BoundedQueue.acquire()
  │       Checks _waiting < max_queue_depth, then awaits Semaphore
  │       └─ FULL → instant HTTP 429 + Retry-After: 2 (backpressure)
  │
  ├─► 6. Multi-LLM Router + Circuit Breakers (under asyncio.wait_for 60s timeout)
  │       Picks tier (fast / balanced / powerful) → checks CircuitBreaker
  │       ├─ Breaker OPEN → skips in 0 ms to next tier
  │       ├─ Provider succeeds → breaker.record_success()
  │       └─ Provider fails → breaker.record_failure() → tries fallback tier (or 502/504)
  │       (finally block ALWAYS calls request_queue.release() so slots never leak)
  │
  ├─► 7. Exact Token Debit & Cache Write
  │       Debits any delta (actual_tokens - estimated) in Redis; saves response with TTL
  │
  └─► 8. Telemetry & Response
          Records P50/P95/P99 sample + Prometheus metrics → returns ChatResponse + headers
```

---

## 5. Free-Tier Cloud Deployment Options (GCP & AWS)

- **FastAPI Gateway + Redis + Groq** **CAN** run at **\$0/month** on free tiers:
  - **GCP Always-Free (Best):** **GCP Cloud Run** (for the FastAPI Docker container, 2M req/month free) + **Upstash Redis** (free serverless Redis) + **Groq API** (free tier). Or a single **GCP `e2-micro`** Always-Free VM running `docker compose up` (FastAPI + Redis).
  - **AWS 12-Month Free Tier:** **EC2 `t2.micro` / `t3.micro`** running `docker compose up` (FastAPI + Redis) + **Groq API**.
- **Self-hosted vLLM** **CANNOT** run on always-free tiers because neither AWS nor GCP gives free GPUs permanently (you can only spin up a GPU VM temporarily using **GCP \$300 free trial credits** to run `benchmark.py` and capture GPU utilization stats).

---

## 6. Complete API & Configuration Reference

### HTTP Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | None | Liveness probe — returns `{"status": "ok", "service": "llm-inference-gateway"}` |
| `GET` | `/ready` | None | Readiness probe — checks `redis_client.ping()` and vLLM `/models` (`503` if degraded) |
| `POST` | `/v1/chat/completions` | `X-API-Key` | Main inference endpoint (caching, queue backpressure, token limits, multi-LLM routing) |
| `GET` | `/admin/metrics` | `X-API-Key` | JSON snapshot: counters, `cache_hit_rate`, `p50`/`p95`/`p99`/`avg`, `queue`, `circuit_breakers` |
| `GET` | `/admin/my-usage` | `X-API-Key` | Caller's token budget status (`limit`, `used`, `remaining`, `reset_at`, `pct_used`, `warning`) |
| `GET` | `/metrics` | None | Prometheus text exposition format |

### Environment Variables (`app/core/config.py`)

| Variable | Default | Purpose |
|---|---|---|
| `GATEWAY_API_KEY` | *(required)* | Secret checked via `secrets.compare_digest` on `X-API-Key` |
| `VLLM_BASE_URL` | `""` | Base URL for self-hosted vLLM (`http://localhost:8001/v1`); enables `powerful` tier |
| `VLLM_MODEL` | `meta-llama/Llama-3-8b-instruct` | Model ID sent to vLLM |
| `GROQ_API_KEY` | `""` | Groq API key; enables `fast` (`llama3-8b-8192`) and `balanced` (`llama3-70b-8192`) tiers |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string for caching & token rate limiting |
| `CACHE_TTL_SECONDS` | `300` | Redis cache expiration in seconds |
| `MAX_CONCURRENT_REQUESTS` | `10` | `BoundedQueue` semaphore width (max simultaneous upstream LLM calls) |
| `MAX_QUEUE_DEPTH` | `50` | Max waiting requests before backpressure rejects with `HTTP 429` |
| `REQUEST_TIMEOUT_SECONDS` | `60.0` | `asyncio.wait_for` deadline per upstream inference call (`HTTP 504` on timeout) |
| `TOKEN_BUDGET_PER_KEY` | `100000` | Per-API-key token quota per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `86400` | Token budget reset window (24h default) |
| `TOKEN_BUDGET_WARN_THRESHOLD` | `0.80` | Fraction of budget that triggers `warning: true` and `X-Token-Budget-Warning: true` |

---

## 7. Complete File Map & Automated Test Coverage (86 Tests)

### Application Modules (`app/`)
- `app/main.py` — FastAPI app, `lifespan`, `RequestIDMiddleware`, root handler `RequestIDFilter`, router mounting
- `app/core/config.py` — `pydantic-settings` configuration loader
- `app/core/security.py` — Timing-safe `X-API-Key` validation
- `app/core/redis_client.py` — Shared `redis.asyncio` client pool
- `app/core/queue.py` — `BoundedQueue` (semaphore + `_waiting` cap + backpressure)
- `app/core/token_counter.py` — Fast char-based token estimation for routing & pre-flight
- `app/core/rate_limiter.py` — Atomic Redis Lua token budget (`preflight_check`, `consume_tokens`, `get_current_usage`)
- `app/core/circuit_breaker.py` — Per-provider `CLOSED` / `OPEN` / `HALF_OPEN` state machine
- `app/core/middleware.py` — `RequestIDMiddleware` (`ContextVar` + `X-Request-ID`) & `RequestIDFilter`
- `app/core/metrics.py` — In-process `GatewayMetrics` (`p50`/`p95`/`p99` & hit rate)
- `app/core/prometheus_metrics.py` — Prometheus `Counter`, `Histogram`, and `Gauge` instrumentation
- `app/schemas/chat.py` — `ChatRequest`, `ChatResponse`, `TokenUsage`, `RateLimitInfo`
- `app/services/cache.py` — Deterministic SHA-256 cache key + fail-open Redis `get`/`set`
- `app/services/llm_provider.py` — `vLLMProvider`, `GroqProvider`, `ProviderResponse`, `_post()`
- `app/services/router.py` — Cost-aware 3-tier router, fallback chain, and circuit-breaker integration
- `app/api/routes/chat.py` — `POST /v1/chat/completions` full 8-step lifecycle
- `app/api/routes/health.py` — `GET /health` and `GET /ready`
- `app/api/routes/metrics.py` — `GET /admin/metrics`, `GET /admin/my-usage`, and `GET /metrics`

### Tooling & Tests
- `benchmark.py` — Async load generator measuring throughput, cache hit rate, and cached vs. uncached P50/P95/P99
- `Dockerfile` & `docker-compose.yml` — Reproducible container stack (Gateway + Redis + optional GPU vLLM)
- `tests/` — **86 passing tests** (`pytest tests/ -v`):
  - `tests/test_cache.py` (14) · `tests/test_queue.py` (8) · `tests/test_rate_limiter.py` (16) · `tests/test_router.py` (12) · `tests/test_routes.py` (12) · `tests/test_token_counter.py` (11) · `tests/test_circuit_breaker.py` (9) · `tests/test_phase2.py` (4)

---

## 8. Key Interview Talking Points & Honest Trade-Offs

1. **Why Lua for rate limiting instead of `GET` + `INCRBY`?**
   Two separate Redis commands create a TOCTOU race condition under concurrency. Putting both inside a Redis Lua script makes the check-and-increment atomic across all async coroutines and horizontally scaled gateway instances.
2. **Known rate-limiter trade-offs (great to mention proactively):**
   - *Tumbling window vs. Sorted Set sliding window:* Fixed-TTL `INCRBY` + `EXPIRE` uses $O(1)$ Redis memory per key instead of $O(N)$ for a Redis `ZSET`, which is the right trade-off for daily token budgets.
   - *Fail-open + conservative pre-flight:* If Redis is down, requests are allowed through (availability over strict quota). Also, if `actual_tokens < estimated_tokens` (or on a cache hit), the pre-flight reservation is conservatively kept rather than issuing a separate `DECRBY` refund.
3. **Why `ContextVar` instead of `threading.local` for `request_id`?**
   FastAPI runs hundreds of concurrent requests on a single OS thread inside one `asyncio` event loop. `threading.local` would leak IDs across coroutines; `contextvars.ContextVar` isolates `request_id` per coroutine across `await` boundaries.
4. **How to scale to 10× traffic:**
   The gateway is stateless except for in-process `GatewayMetrics`, `BoundedQueue`, and `CircuitBreaker`. You can scale horizontally behind a load balancer (Redis already shares cache & rate limits), move circuit-breaker failure counters into Redis so all replicas trip together, and let Prometheus aggregate latency histograms across pods.
