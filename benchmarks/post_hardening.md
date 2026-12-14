# Post-Hardening Benchmark Report (2 Replicas + Nginx + TLS)

> **Important Label:** **No GPU available on this machine.** Measurements were collected against the **same local simulated OpenAI-compatible vLLM upstream** (`200 ms` fixed inference delay, same `WARM_PROMPTS` + `COLD_TEMPLATE`, `--warm-fraction 0.20`, starting with an **empty Redis cache** before each concurrency run).
>
> **Topology difference vs. Baseline:** Traffic now flows over **HTTPS (TLS 1.3/1.2 self-signed cert)** → **Nginx** (`:443`) → **2 Gateway Replicas** (`gateway-1`, `gateway-2`, `REPLICA_COUNT=2`, `5` concurrent + `25` queue each) → **Private Redis** (AOF on `backend_internal`, zero host ports).

---

## Security & Network Verification

* Plain HTTP `POST http://127.0.0.1/v1/chat/completions` → **`HTTP 403`** (rejected, not redirected, so API keys never travel twice).
* Host ports published: **only `80` and `443` on `nginx`** (Redis, vLLM, and gateway replicas expose zero host ports).

---

## Results Comparison (Baseline vs. Post-Hardening)

| Concurrency | Baseline Throughput | Post-Hardening Throughput | Baseline P50 / P95 | Post-Hardening P50 / P95 | Post-Hardening Errors | Cache Hits |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 4.98 req/s | **4.73 req/s** | 222 / 227 ms | **219 / 236 ms** | 0 | 2 (5.0%) |
| **10** | 46.14 req/s | **47.72 req/s** | 222 / 263 ms | **222 / 256 ms** | 0 | 12 (10.0%) |
| **30** | 40.89 req/s | **46.11 req/s** | 780 / 856 ms | **624 / 718 ms** | 0 | 9 (7.5%) |
| **60** | 36.65 req/s | **49.49 req/s** | 1577 / 1680 ms | **1230 / 1341 ms** | 2 (`429` backpressure) | 8 (6.7%) |

### Key Observations
1. **Throughput & Latency Improved Under Load (`concurrency = 30` and `60`):** Shared `httpx.AsyncClient` connection pooling + 2-replica event-loop parallelism pushed `concurrency=60` throughput from `36.65 req/s` → `49.49 req/s` and dropped P95 from `1680 ms` → `1341 ms`.
2. **Per-Replica Backpressure Works as Designed:** At `concurrency=60`, 2 requests hit `HTTP 429` when round-robin skewed slightly above one replica's `5 active + 25 queue` cap, protecting tail latency.
3. **Cache Hits Stay Fast Over TLS + Nginx:** Cache-hit P50 remained `7–15 ms` even through Nginx TLS termination.

---

## Soak Test Status

* **Executed here (20-second smoke soak only):** `scripts/soak_test.py` at `concurrency=10` completed **805 / 805** requests with **`0` errors**, P95 `1.0653s`, and stable container memory (`gateway-1: 52.69 MiB`, `gateway-2: 53.14 MiB`, `redis: 11.14 MiB`, `nginx: 4.38 MiB`).
* **Multi-hour soak test (run on staging/cloud host):**
  ```bash
  python scripts/soak_test.py \
    --url https://127.0.0.1 \
    --key gw_YOUR_TENANT_KEY \
    --admin-key YOUR_ADMIN_KEY \
    --duration-seconds 10800 \
    --concurrency 10 \
    --insecure
  ```
