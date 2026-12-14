"""
Long-running soak test for the LLM Inference Gateway.

Sends sustained concurrent traffic for `--duration-seconds` (default: 10800 = 3 hours),
periodically polling `/admin/metrics` and `docker stats --no-stream` to watch
memory growth and error rates over time.

Usage
-----
    python scripts/soak_test.py \
        --url https://127.0.0.1 \
        --key gw_YOUR_TENANT_KEY \
        --admin-key YOUR_ADMIN_KEY \
        --duration-seconds 10800 \
        --concurrency 10 \
        --insecure
"""

import argparse
import asyncio
import random
import subprocess
import time

import httpx

WARM_PROMPTS = [
    "Explain the difference between TCP and UDP in one paragraph.",
    "What is a binary search tree? Give a brief definition.",
    "What is backpressure in a distributed system?",
]


async def _worker(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    stop_at: float,
    stats: dict,
) -> None:
    i = 0
    while time.monotonic() < stop_at:
        i += 1
        prompt = (
            random.choice(WARM_PROMPTS)
            if random.random() < 0.20
            else f"Soak request {i}-{random.randint(1, 1_000_000)}"
        )
        try:
            r = await client.post(
                f"{url}/v1/chat/completions",
                headers={"X-API-Key": api_key},
                json={"message": prompt, "max_tokens": 128},
            )
            stats["total"] += 1
            if r.status_code == 200:
                stats["ok"] += 1
            else:
                stats["errors"] += 1
        except Exception:
            stats["total"] += 1
            stats["errors"] += 1
        await asyncio.sleep(0.05)


async def run_soak(args: argparse.Namespace) -> None:
    stop_at = time.monotonic() + args.duration_seconds
    stats = {"total": 0, "ok": 0, "errors": 0}
    limits = httpx.Limits(max_connections=args.concurrency + 5)

    async with httpx.AsyncClient(
        timeout=30.0, limits=limits, verify=not args.insecure
    ) as client:
        workers = [
            asyncio.create_task(_worker(client, args.url, args.key, stop_at, stats))
            for _ in range(args.concurrency)
        ]

        while time.monotonic() < stop_at:
            await asyncio.sleep(min(args.report_interval, max(1.0, stop_at - time.monotonic())))
            mem = ""
            try:
                out = subprocess.check_output(
                    ["docker", "stats", "--no-stream", "--format", "{{.Name}}:{{.MemUsage}}"],
                    text=True,
                    timeout=5,
                )
                mem = " | ".join(line.strip() for line in out.splitlines() if "gateway" in line)
            except Exception:
                mem = "docker stats unavailable"

            p95 = "n/a"
            if args.admin_key:
                try:
                    m = await client.get(
                        f"{args.url}/admin/metrics",
                        headers={"X-API-Key": args.admin_key},
                    )
                    if m.status_code == 200:
                        p95 = f"{m.json()['latency_seconds']['p95']}s"
                except Exception:
                    pass

            print(
                f"[soak] total={stats['total']} ok={stats['ok']} errors={stats['errors']} "
                f"p95={p95} mem=[{mem}]",
                flush=True,
            )

        await asyncio.gather(*workers)

    print(f"Soak finished: {stats}")


def main() -> None:
    p = argparse.ArgumentParser(description="Soak test the LLM Inference Gateway")
    p.add_argument("--url", default="https://127.0.0.1")
    p.add_argument("--key", required=True)
    p.add_argument("--admin-key", default="")
    p.add_argument("--duration-seconds", type=int, default=10800)
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--report-interval", type=int, default=60)
    p.add_argument("--insecure", action="store_true")
    asyncio.run(run_soak(p.parse_args()))


if __name__ == "__main__":
    main()
