# Baseline Benchmark Report (Pre-Hardening)

> **Important Label:** **No GPU available on this machine.** These baseline measurements were collected against a **local simulated OpenAI-compatible vLLM upstream** (`200 ms` simulated inference delay per completion) and a **real local Redis** instance (`127.0.0.1:6379`) on macOS.

---

## Test Environment

| Parameter | Value |
|---|---|
| **Date** | 2026-12-12 |
| **Git Branch / Base Commit** | `hardening` (`3fcf4cc`) |
| **Hardware / GPU** | MacBook (Apple Silicon, **No NVIDIA GPU** — fake upstream used) |
| **Upstream Backend** | Simulated OpenAI-compatible vLLM (`http://127.0.0.1:8001/v1`, `200 ms` fixed inference sleep) |
| **Model** | `meta-llama/Llama-3-8b-instruct` (simulated) |
| **Redis** | Real local `redis-server` (`127.0.0.1:6379`), cache & RL keys flushed before each concurrency run |
| **Gateway Config** | `MAX_CONCURRENT_REQUESTS=10`, `MAX_QUEUE_DEPTH=50`, `REQUEST_TIMEOUT_SECONDS=60.0`, `CACHE_TTL_SECONDS=300` |
| **Workload** | `benchmark.py` with `--warm-fraction 0.20`, `temperature=0.0`, `max_tokens=256` |

### Prompts Used
* **Warm Prompts (20% of traffic, sampled with replacement from `WARM_PROMPTS` in `benchmark.py`):**
  1. `"Explain the difference between TCP and UDP in one paragraph."`
  2. `"What is a binary search tree? Give a brief definition."`
  3. `"Summarise the CAP theorem in two sentences."`
  4. `"What does idempotent mean in the context of HTTP methods?"`
  5. `"Describe the purpose of a load balancer."`
  6. `"What is the difference between a process and a thread?"`
  7. `"Explain what a semaphore is and when you would use one."`
  8. `"What is Redis and why is it fast?"`
  9. `"Define P50, P95, and P99 latency percentiles."`
  10. `"What is backpressure in a distributed system?"`
* **Cold Prompts (80% of traffic):** `"Generate a unique UUID and explain step {n}: why is {topic} important?"`

---

## Results Summary

| Concurrency | Total Requests | Throughput | P50 Latency | P95 Latency | P99 Latency | Errors | Cache Hits | Cache-Hit P50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 40 | 4.98 req/s | 222 ms | 227 ms | 230 ms | 0 | 4 (10.0%) | 4 ms |
| **10** | 120 | 46.14 req/s | 222 ms | 263 ms | 265 ms | 0 | 12 (10.0%) | 10 ms |
| **30** | 120 | 40.89 req/s | 780 ms | 856 ms | 856 ms | 0 | 10 (8.3%) | 8 ms |
| **60** | 120 | 36.65 req/s | 1577 ms | 1680 ms | 1682 ms | 0 | 3 (2.5%) | 9 ms |

---

## Key Baseline Observations

1. **Throughput peaks at `concurrency = 10` (`46.14 req/s`)**, matching `MAX_CONCURRENT_REQUESTS=10`.
2. **Queueing delay appears cleanly at `concurrency = 30` and `60`:** P50 jumps from `222 ms` → `780 ms` → `1577 ms` because 10 slots process `200 ms` calls while remaining requests wait in `BoundedQueue` (`MAX_QUEUE_DEPTH=50`, so `concurrency=60` sits right at `10 active + 50 waiting` with 0 `429` rejections).
3. **Cache hit latency stays under `10 ms` (`4–10 ms` P50)** across all concurrency levels.
4. **Cold-start thundering herd on warm prompts:** At `concurrency=60` on a fresh Redis cache, hit rate dropped to `2.5%` because duplicate warm prompts arrived in parallel before the first miss finished writing to Redis.
5. **Improvement targets for Phase 1:**
   * Step 3 (shared `httpx.AsyncClient`) will eliminate per-request TCP client setup overhead inside `_post()`.
   * Step 4 (`deque(maxlen=10_000)`) will bound `GatewayMetrics` memory.
   * Step 5 (cache-first + atomic reserve/settle) will ensure cache hits no longer consume token quota.
