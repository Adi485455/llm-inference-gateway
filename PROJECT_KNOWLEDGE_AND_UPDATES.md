# LLM Inference Gateway — Complete Guide, Architecture, Updates & Interview Prep

> **Who this is for:** This is your complete, plain-English master guide to the **LLM Inference Gateway** (`main` branch, `v2.0.0`). It explains **what** the project does, **why** every piece exists, **every single update** from the starter prototype to the production-hardened multi-replica system, **real bugs we caught and fixed**, and **how to explain every design decision in a 30–45 minute interview**.

---

## 1. The Big Picture (In Plain English)

Imagine you build an AI application where users send prompts to a Large Language Model (LLM). If your app lets users call an LLM directly without a gateway in the middle, five things break quickly in the real world:

1. **Traffic spikes overload the GPU / backend:** If 200 users send requests at once, the backend tries to process all 200 together, VRAM fills up, latency jumps from 500 ms to 30+ seconds, and everyone times out.
2. **Repeated questions waste compute and money:** In real traffic, ~15–20% of prompts repeat (FAQs, common coding questions, benchmark prompts). Without caching, the model recomputes the exact same answer every time.
3. **One noisy user or bug can burn your entire budget:** A single client script stuck in a loop can consume millions of tokens in minutes unless you enforce per-tenant token limits.
4. **One model size does not fit every prompt:** Sending *"What is Redis?"* to a massive 70B model wastes money and latency; sending a 3,000-token document to a small 8B model hits limits or drops quality.
5. **If one provider goes down, your whole app goes down:** Without automatic failover and circuit breakers, a 503 outage on one LLM backend breaks all your users.

**This gateway sits in front of your LLM backends and solves all five problems.** It acts as:
* An **admission controller** (`BoundedQueue` + backpressure)
* A **per-tenant security & token budget enforcer** (Redis API keys + atomic Lua token accounting)
* A **response cache** (tenant-isolated Redis SHA-256 cache)
* A **smart multi-LLM router** (cost-aware tiers + fallback + distributed Redis circuit breakers)
* An **SSE streaming proxy** (`text/event-stream` with single overall deadline and disconnect cleanup)
* An **observable, TLS-terminated, multi-replica service** (Nginx + 2 FastAPI replicas + Prometheus + Request-ID logs)

---

## 2. Why These Technologies? (Interview Fundamentals)

### Why use a Self-Hosted LLM (**vLLM**) instead of only calling Cloud APIs or a CLI tool?
* **Why NOT wrap a CLI LLM (e.g., running `claude` CLI via `subprocess`)?**
  Spawning an OS subprocess on every HTTP request adds startup overhead, cannot pool TCP/TLS connections, chokes under 20+ concurrent users, and outputs human terminal text instead of structured JSON with exact `usage.prompt_tokens` and `completion_tokens`. Gateways always talk over **HTTP APIs** (`httpx.AsyncClient`), never CLI subprocesses.
* **Why do companies self-host open-source models instead of only paying OpenAI/Claude?**
  1. **Data Privacy & Compliance:** Banks, healthcare apps, and enterprises often cannot legally send customer PII or proprietary code to external third-party servers. They run open-weights models inside their own private network.
  2. **Cost at Scale:** At small traffic, pay-per-token APIs (Groq/OpenAI/Claude) are cheaper than renting GPUs 24/7. At millions of requests/day, per-token bills explode—renting a GPU has a **fixed hourly cost** (\$0 marginal cost per token).
  3. **Custom Fine-Tuned Models:** You can serve your own fine-tuned weights.
  4. **Why `BoundedQueue` and GPU benchmarking matter:** Cloud APIs manage their own GPUs. When you **self-host vLLM**, *your server owns the GPU*. Protecting that GPU from overload with a bounded queue and measuring latency/GPU utilization is the core systems problem.

### Why specifically **vLLM** (and not HuggingFace `transformers` or Ollama)?
* **Llama-3 / Mistral / Qwen** are the *models* (the weights). **vLLM** is the *inference server* that runs them.
* **HuggingFace `transformers` (`model.generate()`):** Built for single-request scripts/research. It pre-allocates huge contiguous KV-cache blocks per request, wasting **60–80% of GPU VRAM**, and stalls under concurrent traffic.
* **Ollama / `llama.cpp`:** Great for **single users** on personal laptops/Macs, not built for high-concurrency multi-tenant GPU clusters.
* **vLLM:** Built for production multi-user GPU serving using **PagedAttention** (virtualizes KV-cache memory like OS paging so almost zero VRAM is wasted) and **Continuous Batching** (swaps finished sequences out and new requests in at every token step). This delivers **10–24× higher throughput** on the same GPU.

### What Models Are Configured & How Does Local Dev Work Without a GPU?
* **Configured models:**
  * `powerful` tier (**vLLM**): Defaults to `meta-llama/Llama-3-8b-instruct` (`VLLM_MODEL` in `.env`).
  * `fast` tier (**Groq Cloud**): `llama3-8b-8192` (\$0.05 / 1k tokens).
  * `balanced` tier (**Groq Cloud**): `llama3-70b-8192` (\$0.59 / 1k tokens).
* **Two-mode design:** Running vLLM requires an NVIDIA CUDA GPU (~16 GB VRAM for an 8B FP16 model). On a MacBook or GPU-free server, leaving `VLLM_BASE_URL` empty makes `router.py` skip the `powerful` tier and run on Groq (or a local simulated OpenAI-compatible server for testing). On a GPU host, setting `VLLM_BASE_URL` enables vLLM with zero code changes.

---

## 3. Complete Evolution: From Starter Prototype to Hardened `main` (`v2.0.0`)

### What Was in the Original Prototype
Before our work, the repository was a minimal ~280-line prototype:
* Only `GroqProvider` existed (no `vLLMProvider` at all).
* Concurrency used a bare `asyncio.Semaphore(5)`—excess requests waited unboundedly in memory until client timeouts.
* Caching hashed only `(model, single_message)` and crashed with `503` if Redis went down.
* Metrics tracked only average latency (no P50/P95/P99 or cache hit rate).
* No token rate limiting, no multi-LLM routing, no circuit breakers, no streaming, no request-ID logging, no Prometheus, no Docker, no benchmark script, and **0 tests**.

---

### Step-by-Step Summary of Every Change & Why It Was Needed

#### Phase 0 — Snapshot & Baseline Measurement
* **Step 1 — Save State & Secret Hygiene:** Verified `.env` is ignored in `.gitignore` and no API keys exist in tracked files; created branch `hardening` and snapshotted the baseline.
* **Step 2 — Record Baseline (`benchmarks/baseline.md`):** Measured throughput, P50, P95, errors, and cache hit rate at concurrency `1, 10, 30, 60` against **real local Redis** and a **simulated `200 ms` OpenAI-compatible upstream** (clearly labeled *No GPU*).

#### Phase 1 — Critical Production Fixes
* **Step 3 — Shared `httpx.AsyncClient` (`app/main.py`, `app/services/llm_provider.py`):**
  * *What changed:* Created a single `app.state.http = httpx.AsyncClient(timeout=Timeout(60, connect=5), limits=Limits(max_connections=20, max_keepalive_connections=10))` inside FastAPI `lifespan`, closed cleanly on shutdown, and passed it through `router.py` to `_post()` and `_stream_post()`.
  * *Why:* Opening `async with httpx.AsyncClient()` per request forces a fresh TCP + TLS handshake on every cache miss, inflating tail latency and risking ephemeral port exhaustion under load.
* **Step 4 — Bounded Latency Samples (`app/core/metrics.py`):**
  * *What changed:* Replaced `self._latency_samples: list[float]` with `deque(maxlen=10_000)`.
  * *Why:* An unbounded `list` leaks memory over days/weeks of traffic and makes `sorted(...)` slower on every `/admin/metrics` scrape. `deque(maxlen=10_000)` bounds memory and computes percentiles over the most recent 10,000 requests.
* **Step 5 — Cache-First Order & Atomic Token Accounting (`app/api/routes/chat.py`, `app/core/rate_limiter.py`):**
  * *What changed:*
    1. Reordered request lifecycle to: **authenticate → validate → check cache → reserve → queue → call model → settle in `finally`**.
    2. Cache hits return *before* reserving tokens (cache hits never burn token quota).
    3. `reserve_tokens()` atomically checks & reserves `estimated_prompt + max_tokens` via Lua `_LUA_CONSUME`, saving the exact window `key` and `failed_open` flag on `RateLimitResult`.
    4. `settle_tokens()` runs in `finally:` wrapped in **`asyncio.shield(...)`**, atomically adjusting by `reserved - actual` via Lua `_LUA_SETTLE` against the exact same key (skipping if `failed_open=True`, refunding 100% if `actual_tokens == 0`).
  * *Real bugs caught & fixed:*
    * **Cancellation bug:** When a client disconnects (`asyncio.CancelledError`), awaiting Redis directly inside `finally:` can be aborted mid-flight; `asyncio.shield` ensures settlement still finishes.
    * **Missing `usage` bug:** If an upstream provider succeeds but omits `usage` (or returns `total_tokens: 0`), charging `0` would make the request free! Fixed `_compute_actual_tokens()` to fall back to `estimate_tokens_messages(messages) + estimate_tokens_text(output_text)`, guaranteeing a positive charge on every successful completion.
* **Step 6 — Real Integration Tests & CI (`tests/integration/`, `.github/workflows/ci.yml`, `pyproject.toml`):**
  * *What changed:* Added GitHub Actions CI with a `redis:7-alpine` service container running `ruff`, `mypy`, unit tests, and live Redis integration tests (testing Lua scripts, concurrent reservations, TTL expiry, and full HTTP round-trips against a real TCP fake model server).
* **Step 7 — Per-Tenant API Keys & Isolation (`app/core/security.py`, `scripts/manage_keys.py`, `docker-compose.yml`):**
  * *What changed:*
    1. Removed the old single shared `GATEWAY_API_KEY` completely.
    2. Stored per-tenant keys in Redis under `apikey:{sha256}` (`tenant_id`, `status`, `budget`, `allowed_tiers`), enabled Redis AOF persistence (`--appendonly yes`) + `redis_data` volume.
    3. Auth **never fails open**: Redis errors return `HTTP 503`; missing/invalid/revoked keys return `HTTP 401`.
    4. Built `scripts/manage_keys.py` (`create`, `revoke`, `rotate`). Raw keys are shown **only once**. Rotating a key revokes the old key immediately (old key returns `401`) while keeping the **exact same `tenant_id`** so `llm_gateway:rl:{tenant_id}` budget usage does not reset.
    5. Scoped cache keys (`llm_gateway:cache:{tenant_id}:{digest}`), rate limits (`llm_gateway:rl:{tenant_id}`), and failover (`allowed_tiers` enforced on both primary selection and failover) per tenant.
    6. Protected `/admin/*` with a separate `ADMIN_API_KEY`; all admin requests are rejected if `ADMIN_API_KEY` is unset.

#### Phase 2 — Security, Streaming, Multi-Replica Scale & TLS
* **Step 8 — Harden Access (`app/core/security.py`, `app/core/middleware.py`, `app/schemas/chat.py`, `app/main.py`, `prometheus.yml`):**
  * *What changed:*
    1. Added a separate `METRICS_API_KEY` (`Authorization: Bearer` or `X-API-Key`) for `GET /metrics`; scrapes are rejected (`401`) if unset, so Prometheus never holds admin rights.
    2. Added `bypass_cache: bool` and `Cache-Control: no-store` header support to skip **both** cache read and write for sensitive prompts.
    3. Built pure ASGI `MaxBodySizeMiddleware` (`MAX_REQUEST_BODY_BYTES=131072`) enforcing the limit on **actual bytes received** (works even for chunked requests without `Content-Length`), and capped `ChatRequest.max_tokens <= 2048`. *(Why pure ASGI instead of `BaseHTTPMiddleware`? `BaseHTTPMiddleware` buffers the whole body before running `dispatch()`.)*
    4. Added optional `CORSMiddleware` (`CORS_ORIGINS`) as the **outermost** middleware so browser preflight `OPTIONS` requests succeed without auth and allow `Authorization`, `X-API-Key`, `Content-Type`, `Cache-Control`, and `X-Request-ID`.
* **Step 9 — SSE Streaming (`app/services/llm_provider.py`, `app/services/router.py`, `app/api/routes/chat.py`):**
  * *What changed:*
    1. Upstream streaming sends `stream: true` and `stream_options: {"include_usage": true}`.
    2. Pulls the **first** upstream event (`route_stream`) *before* returning `StreamingResponse`, so early failures still return `HTTP 502` / `504` and allow pre-first-chunk failover. Once streaming starts, failover is disabled.
    3. Enforces **one overall `monotonic()` deadline** (`REQUEST_TIMEOUT_SECONDS`) across the whole stream (never reset per chunk).
    4. Mid-stream failures or premature EOF emit `event: error` with **no `[DONE]`** and **no cache write**.
    5. Complete streams (`[DONE]` received) cache the assembled text and settle exact upstream `usage` (or estimate). Cache hits with `stream=True` replay as SSE without reserving tokens.
    6. Idempotent `cleanup()` runs in **both** `event_stream()`'s `finally:` and Starlette's `BackgroundTask(cleanup)`, guaranteeing queue release and token settlement even if the client disconnects *before* the generator starts.
* **Step 10 — Multiple Replicas (`app/core/circuit_breaker.py`, `app/core/queue.py`, `nginx.conf`, `docker-compose.yml`, `prometheus.yml`):**
  * *What changed:*
    1. Moved `CircuitBreaker` state (`CLOSED` / `OPEN` / `HALF_OPEN`) into Redis Hash `llm_gateway:cb:{name}` using **Redis server `TIME`** inside Lua scripts (no clock-skew bugs across replicas) and a **single `HALF_OPEN` probe lease (`probe_until`)** so only one replica probes at a time and a crashed replica's lease expires cleanly. Falls back to a local breaker if Redis is down.
    2. Divided `MAX_CONCURRENT_REQUESTS` and `MAX_QUEUE_DEPTH` across `REPLICA_COUNT` (`per_replica_limits()`), so 2 replicas with `10` / `50` each get `5` / `25` and never overload the GPU together.
    3. Added `nginx.conf` load balancing `gateway-1:8000` and `gateway-2:8000` with `proxy_buffering off;` (gradual SSE streaming), `proxy_read_timeout 90s;` (> 60s request deadline), `proxy_connect_timeout 2s;`, and `proxy_next_upstream error timeout;` **without `non_idempotent`** (so Nginx fails over fast on connect timeout when a replica is stopped, but **never** retries a `POST` after bytes have been sent on a read timeout).
    4. Configured `prometheus.yml` to scrape both `gateway-1:8000` and `gateway-2:8000`.
  * *Real bugs caught & fixed during live Docker testing:*
    * **`curl` missing in `python:3.11-slim`:** Docker healthchecks (`curl -f ...`) failed until replaced with Python's built-in `urllib.request`.
    * **504 on stopped `gateway-1`:** Nginx logs showed `upstream timed out while connecting to upstream` (default 60s connect timeout). Adding `proxy_connect_timeout 2s;` + `proxy_next_upstream error timeout;` fixed failover to 4/4 `HTTP 200`, while a live read-timeout test confirmed `{"calls":1}` (zero duplicate `POST` retries).
* **Step 11 — Deploy Hardening, TLS & Post-Hardening Benchmark (`nginx.conf`, `docker-compose.yml`, `benchmarks/post_hardening.md`, `scripts/soak_test.py`):**
  * *What changed:*
    1. Added Nginx TLS termination (`listen 443 ssl;` with self-signed certs in gitignored `certs/`).
    2. Configured plain HTTP `:80` to **reject** `/v1/`, `/admin/`, and `/metrics` with `HTTP 403` (never redirecting unencrypted API keys).
    3. Removed all host ports from `redis`, `gateway-1`, and `gateway-2`; isolated `redis` (and vLLM) on `backend_internal` (`internal: true`), keeping `gateway_egress` for outbound Groq calls and Nginx ingress.
    4. Added `--insecure` to `benchmark.py`, wrote `scripts/soak_test.py`, recorded `benchmarks/post_hardening.md`, and merged **PR #1** into `main` (`c0d617d`) + aligned `README.md` (`93cc15b`).

---

## 4. End-to-End Request Lifecycle (How Everything Connects)

```text
1. Client sends HTTPS POST https://host/v1/chat/completions  (Header: X-API-Key)
   (Plain HTTP :80 API requests are immediately rejected by Nginx with 403)
   │
   ▼
2. Nginx (:443 TLS)
   • Terminates TLS 1.2/1.3
   • `proxy_buffering off` for SSE; `proxy_connect_timeout 2s` for fast replica failover
   • Routes to gateway-1 or gateway-2 (never retries POST after request bytes are sent)
   │
   ▼
3. FastAPI Middlewares (outermost → innermost)
   • CORSMiddleware (optional, only if CORS_ORIGINS set; handles OPTIONS preflight)
   • RequestIDMiddleware (creates 8-char UUID → ContextVar + X-Request-ID header)
   • MaxBodySizeMiddleware (pure ASGI byte counter → 413 if > MAX_REQUEST_BODY_BYTES)
   │
   ▼
4. verify_api_key() [Fail-Closed]
   • Hashes key -> looks up `apikey:{sha256}` in Redis
   • Redis error -> 503 | Missing/revoked -> 401 | Valid -> TenantContext
   │
   ▼
5. Validate & Check Tier Permission
   • Validates ChatRequest (max_tokens <= 2048)
   • If explicit model hint not in tenant.allowed_tiers -> 403
   │
   ▼
6. Tenant-Scoped Redis Cache (unless bypass_cache=true or Cache-Control: no-store)
   • Key: llm_gateway:cache:{tenant_id}:{SHA-256(tenant_id, model, messages, temp, max_tokens)}
   • HIT -> return JSON (or replay SSE if stream=true) WITHOUT reserving tokens
   │
   ▼
7. Atomic Token Reservation [Redis Lua _LUA_CONSUME]
   • Key: llm_gateway:rl:{tenant_id}
   • Reserves estimated_prompt + max_tokens; rejects with 429 if over tenant.budget
   │
   ▼
8. BoundedQueue Admission [Per-Replica Limits]
   • Checks _waiting < per_replica_queue, awaits Semaphore(per_replica_concurrent)
   • Full -> settle(0) + HTTP 429 Retry-After: 2
   │
   ▼
9. Multi-LLM Router + Distributed Redis Circuit Breakers
   • Picks tier (fast < 500, balanced 500–2000, powerful > 2000), filtered by allowed_tiers
   • Checks Redis CircuitBreaker (`TIME` + single HALF_OPEN probe lease)
   • Non-streaming: `route()` under single deadline -> JSON + settle actual tokens
   • Streaming: `route_stream()` pulls first chunk before StreamingResponse -> SSE chunks
   • `finally` (+ BackgroundTask for streams) ALWAYS releases queue & shields settle_tokens()
   │
   ▼
10. Cache Write & Telemetry
    • Writes complete responses to Redis (skipped on bypass_cache or incomplete stream)
    • Records P50/P95/P99 in deque(maxlen=10_000), Prometheus metrics, X-RateLimit-* headers
```

---

## 5. Real Observed Benchmarks & Verification

### Benchmark Comparison *(Simulated `200 ms` Upstream — No NVIDIA GPU, Empty Initial Cache, `--warm-fraction 0.20`)*

| Concurrency | Baseline (`1` replica, HTTP) | Post-Hardening (`2` replicas, Nginx, TLS) |
|---:|---|---|
| **1** (`n=40`) | `4.98 req/s`, P50 `222 ms`, P95 `227 ms`, `0` errors | `4.73 req/s`, P50 `219 ms`, P95 `236 ms`, `0` errors |
| **10** (`n=120`) | `46.14 req/s`, P50 `222 ms`, P95 `263 ms`, `0` errors | `47.72 req/s`, P50 `222 ms`, P95 `256 ms`, `0` errors |
| **30** (`n=120`) | `40.89 req/s`, P50 `780 ms`, P95 `856 ms`, `0` errors | `46.11 req/s`, P50 `624 ms`, P95 `718 ms`, `0` errors |
| **60** (`n=120`) | `36.65 req/s`, P50 `1577 ms`, P95 `1680 ms`, `0` errors | `49.49 req/s`, P50 `1230 ms`, P95 `1341 ms`, `2` (`429` backpressure) |

### Live Container & CI Verification
* **Automated suite:** `140 passed` (`pytest`), `ruff` clean, `mypy` clean across all 24 source files, GitHub Actions CI green on `main` (`49342314363`).
* **Gradual SSE streaming via Nginx (`curl -N`):** Chunks arrived at `0.30s`, `0.55s`, `0.81s`, `1.05s`, `[DONE]` at `1.06s`.
* **Live failover (`docker compose stop gateway-1` over TLS):** All 4 post-stop `POST` requests returned `HTTP 200` via `gateway-2`.
* **Read-timeout non-retry:** `proxy_read_timeout 1s` on a `5s` upstream returned `HTTP 504` with `{"calls":1}` on the upstream counter—proving `POST`s are never retried after bytes are sent.
* **Plain HTTP rejection:** `POST http://127.0.0.1/v1/chat/completions` returned `HTTP 403`.
* **Soak test status:** Ran a **20-second smoke soak** (`805/805` OK, `0` errors, steady `~53 MiB` per gateway container). A multi-hour soak (`scripts/soak_test.py --duration-seconds 10800`) has **not** yet been run.

---

## 6. Interview Q&A Cheat Sheet (30–45 Min Deep-Dive)

1. **Why reserve `prompt + max_tokens` upfront and settle in `finally`?**
   You don't know `completion_tokens` until inference finishes, yet you must stop exhausted tenants before spending GPU compute. Reserving upfront prevents concurrent over-spending; settling `reserved - actual` in a `finally` block (wrapped in `asyncio.shield` so client disconnects don't abort Redis) refunds unused tokens on short answers, errors, or disconnects.
2. **Why did you check cache *before* reserving tokens?**
   Cache hits don't hit the LLM or cost GPU/API money, so charging quota for a cache hit would penalize users unfairly.
3. **Why use Redis Lua scripts instead of `GET` + `INCRBY`?**
   Two separate commands create a TOCTOU race under concurrent requests. A Lua script executes atomically on the Redis server across all coroutines and all gateway replicas.
4. **How do you prevent a crashed replica from locking the `HALF_OPEN` circuit breaker?**
   The Lua script uses `redis.call('TIME')` (no replica clock skew) and sets a `probe_until = now + probe_timeout` lease when granting the single `HALF_OPEN` probe. Other replicas see `now < probe_until` and skip, and if the probing replica crashes without calling `record_success`/`record_failure`, another replica automatically takes over once `probe_until` expires.
5. **Why did Nginx return `504` when stopping `gateway-1`, and why did you NOT add `non_idempotent`?**
   Nginx logs showed `upstream timed out while connecting to upstream` (default 60s connect timeout). Setting `proxy_connect_timeout 2s;` and `proxy_next_upstream error timeout;` (without `non_idempotent`) makes Nginx fail over in 2s when a replica isn't reachable *before* sending bytes, while **never** retrying a `POST` after the request was already sent (preventing duplicate LLM charges).
6. **Why pure ASGI for `MaxBodySizeMiddleware` instead of `BaseHTTPMiddleware`?**
   Starlette's `BaseHTTPMiddleware` buffers the request stream before `dispatch()` runs and can interfere with streaming/cancellation. A pure ASGI middleware intercepts `receive()` chunk-by-chunk, enforcing `MAX_REQUEST_BODY_BYTES` on actual bytes received—even for chunked requests without `Content-Length`.
7. **Why `ContextVar` instead of `threading.local` for `X-Request-ID`?**
   FastAPI runs hundreds of concurrent requests on one OS thread inside a single `asyncio` event loop. `threading.local` would leak IDs across interleaved coroutines; `contextvars.ContextVar` isolates `request_id` per coroutine across `await` points.
8. **What happens if Redis goes down?**
   * **Auth (`verify_api_key`):** Fails **closed** (`HTTP 503`)—security never fails open.
   * **Cache / Rate Limiter / Circuit Breaker:** Fail **open** / fall back to local in-memory state so a Redis hiccup doesn't cause a total inference outage.
9. **What are the known limitations and what would you build next?**
   * Run `benchmark.py` against a real NVIDIA GPU + vLLM instance and run a 3+ hour soak test (`scripts/soak_test.py`) on staging.
   * Add OpenTelemetry distributed tracing spans, CI container vulnerability scanning (Trivy), and tenant-scoped semantic caching.

---

## 7. Quick API & Environment Reference

| Endpoint | Auth Header | Purpose |
|---|---|---|
| `GET /health` | None | Liveness probe |
| `GET /ready` | None | Readiness probe (Redis `PING` + vLLM `/models`) |
| `POST /v1/chat/completions` | Tenant `X-API-Key` | Chat completion (JSON or `stream=true` SSE; supports `bypass_cache` & `Cache-Control: no-store`) |
| `GET /admin/metrics` | `ADMIN_API_KEY` | Per-replica JSON counters, P50/P95/P99, queue depth, circuit breakers |
| `GET /admin/my-usage` | `ADMIN_API_KEY` | Token budget status for `?tenant_id=...` |
| `GET /metrics` | `METRICS_API_KEY` | Prometheus text exposition (`Authorization: Bearer` or `X-API-Key`) |

Key env vars (`.env.example`): `ADMIN_API_KEY`, `METRICS_API_KEY`, `VLLM_BASE_URL`, `VLLM_MODEL`, `GROQ_API_KEY`, `REDIS_URL`, `CACHE_TTL_SECONDS`, `REPLICA_COUNT`, `MAX_CONCURRENT_REQUESTS`, `MAX_QUEUE_DEPTH`, `REQUEST_TIMEOUT_SECONDS`, `MAX_REQUEST_BODY_BYTES`, `CORS_ORIGINS`, `TOKEN_BUDGET_PER_KEY`, `RATE_LIMIT_WINDOW_SECONDS`, `TOKEN_BUDGET_WARN_THRESHOLD`.
