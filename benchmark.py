"""
Latency benchmark for the LLM Inference Gateway.

Sends a mix of repeated ("warm") and unique ("cold") prompts concurrently
to simulate realistic traffic and measure:
  - Median (P50), P95, P99 end-to-end latency
  - Throughput (req/s)
  - Cache hit rate
  - Error rate

Usage
-----
    # 1. Provision a tenant key in Redis:
    python scripts/manage_keys.py create --tenant bench --budget 10000000

    # 2. Run the benchmark with the printed tenant key:
    python benchmark.py --url http://127.0.0.1:8000 \
                        --key gw_YOUR_TENANT_KEY \
                        --total 200 \
                        --concurrency 20 \
                        --warm-fraction 0.20

Requires: httpx, rich  (pip install httpx rich)
"""

import argparse
import asyncio
import random
import statistics
import time
from dataclasses import dataclass

import httpx

try:
    from rich.console import Console

    console = Console()
except ImportError:
    console = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Benchmark prompts
# ---------------------------------------------------------------------------

WARM_PROMPTS = [
    "Explain the difference between TCP and UDP in one paragraph.",
    "What is a binary search tree? Give a brief definition.",
    "Summarise the CAP theorem in two sentences.",
    "What does idempotent mean in the context of HTTP methods?",
    "Describe the purpose of a load balancer.",
    "What is the difference between a process and a thread?",
    "Explain what a semaphore is and when you would use one.",
    "What is Redis and why is it fast?",
    "Define P50, P95, and P99 latency percentiles.",
    "What is backpressure in a distributed system?",
]

COLD_TEMPLATE = "Generate a unique UUID and explain step {n}: why is {topic} important?"
COLD_TOPICS = [
    "observability", "caching", "rate limiting", "circuit breaking",
    "graceful degradation", "idempotency", "eventual consistency",
    "content addressable storage", "zero-copy networking", "NUMA awareness",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Result:
    latency_ms: float
    status_code: int
    cached: bool = False
    error: str = ""


@dataclass
class BenchmarkConfig:
    url: str
    api_key: str
    total: int = 200
    concurrency: int = 20
    warm_fraction: float = 0.20
    timeout: float = 30.0
    insecure: bool = False


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

async def _send_one(
    client: httpx.AsyncClient,
    cfg: BenchmarkConfig,
    prompt: str,
    sem: asyncio.Semaphore,
) -> Result:
    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{cfg.url}/v1/chat/completions",
                headers={
                    "X-API-Key": cfg.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if resp.status_code == 200:
                body = resp.json()
                return Result(
                    latency_ms=elapsed_ms,
                    status_code=200,
                    cached=body.get("cached", False),
                )
            return Result(latency_ms=elapsed_ms, status_code=resp.status_code, error=resp.text[:120])

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return Result(latency_ms=elapsed_ms, status_code=0, error=str(exc)[:120])


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def run_benchmark(cfg: BenchmarkConfig) -> list[Result]:
    n_warm = int(cfg.total * cfg.warm_fraction)
    n_cold = cfg.total - n_warm

    # Warm prompts are sampled with replacement so they repeat → cache hits
    warm = [random.choice(WARM_PROMPTS) for _ in range(n_warm)]
    cold = [
        COLD_TEMPLATE.format(n=i, topic=random.choice(COLD_TOPICS))
        for i in range(n_cold)
    ]
    all_prompts = warm + cold
    random.shuffle(all_prompts)

    sem = asyncio.Semaphore(cfg.concurrency)
    limits = httpx.Limits(max_connections=cfg.concurrency + 5, max_keepalive_connections=cfg.concurrency)

    async with httpx.AsyncClient(timeout=cfg.timeout, limits=limits, verify=not cfg.insecure) as client:
        t_start = time.perf_counter()
        tasks = [_send_one(client, cfg, p, sem) for p in all_prompts]
        results: list[Result] = await asyncio.gather(*tasks)
        wall_time = time.perf_counter() - t_start

    return results, wall_time


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _pct(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    idx = max(0, int(p / 100 * len(samples)) - 1)
    return sorted(samples)[idx]


def report(results: list[Result], wall_time: float, cfg: BenchmarkConfig) -> None:
    ok = [r for r in results if r.status_code == 200]
    errors = [r for r in results if r.status_code != 200]
    cached = [r for r in ok if r.cached]
    uncached = [r for r in ok if not r.cached]

    all_lat = [r.latency_ms for r in ok]
    cached_lat = [r.latency_ms for r in cached]
    uncached_lat = [r.latency_ms for r in uncached]

    throughput = len(results) / wall_time

    lines = [
        "",
        "═" * 56,
        "  LLM Inference Gateway – Benchmark Results",
        "═" * 56,
        f"  Total requests    : {cfg.total}",
        f"  Concurrency       : {cfg.concurrency}",
        f"  Warm fraction     : {cfg.warm_fraction:.0%}",
        f"  Wall time         : {wall_time:.2f}s",
        f"  Throughput        : {throughput:.2f} req/s",
        "",
        f"  Successful        : {len(ok)} / {len(results)}",
        f"  Errors            : {len(errors)}",
        f"  Cache hits        : {len(cached)} ({len(cached)/len(results)*100:.1f}%)",
        "",
        "  ── All successful requests ──────────────────────",
        f"  P50 latency       : {_pct(all_lat, 50):.0f} ms",
        f"  P95 latency       : {_pct(all_lat, 95):.0f} ms",
        f"  P99 latency       : {_pct(all_lat, 99):.0f} ms",
        f"  Avg latency       : {statistics.mean(all_lat):.0f} ms" if all_lat else "",
    ]

    if cached_lat:
        lines += [
            "",
            "  ── Cache-HIT requests ───────────────────────────",
            f"  P50 latency       : {_pct(cached_lat, 50):.0f} ms",
            f"  P95 latency       : {_pct(cached_lat, 95):.0f} ms",
            f"  Avg latency       : {statistics.mean(cached_lat):.0f} ms",
        ]
    if uncached_lat:
        lines += [
            "",
            "  ── Cache-MISS requests ──────────────────────────",
            f"  P50 latency       : {_pct(uncached_lat, 50):.0f} ms",
            f"  P95 latency       : {_pct(uncached_lat, 95):.0f} ms",
            f"  Avg latency       : {statistics.mean(uncached_lat):.0f} ms",
        ]

    if errors:
        from collections import Counter
        codes = Counter(r.status_code for r in errors)
        lines += ["", "  ── Error breakdown ──────────────────────────────"]
        for code, cnt in codes.most_common():
            lines.append(f"  HTTP {code}            : {cnt}")

    lines += ["", "═" * 56, ""]

    for line in lines:
        if console:
            console.print(line)
        else:
            print(line)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> BenchmarkConfig:
    p = argparse.ArgumentParser(description="Benchmark the LLM Inference Gateway")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Gateway base URL")
    p.add_argument("--key", required=True, help="Tenant API key (X-API-Key, created via scripts/manage_keys.py)")
    p.add_argument("--total", type=int, default=200, help="Total requests to send")
    p.add_argument("--concurrency", type=int, default=20, help="Max parallel requests")
    p.add_argument("--warm-fraction", type=float, default=0.20,
                   help="Fraction of requests using repeated warm prompts (drives cache hits)")
    p.add_argument("--timeout", type=float, default=30.0, help="Per-request HTTP timeout (s)")
    p.add_argument("--insecure", action="store_true", help="Skip TLS verification (self-signed certs)")
    args = p.parse_args()
    return BenchmarkConfig(
        url=args.url,
        api_key=args.key,
        total=args.total,
        concurrency=args.concurrency,
        warm_fraction=args.warm_fraction,
        timeout=args.timeout,
        insecure=args.insecure,
    )


if __name__ == "__main__":
    cfg = parse_args()
    results, wall_time = asyncio.run(run_benchmark(cfg))
    report(results, wall_time, cfg)
