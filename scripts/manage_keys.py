"""
CLI for managing per-tenant API keys stored in Redis (`apikey:{sha256}`).

Usage
-----
    python scripts/manage_keys.py create --tenant acme --budget 100000 --tiers fast,balanced
    python scripts/manage_keys.py revoke --key-hash <sha256>
    python scripts/manage_keys.py rotate --key-hash <sha256>

Raw keys are printed ONLY ONCE at creation or rotation and are never stored
in plaintext in Redis. Rotating a key preserves the exact same `tenant_id`
so token budget usage in `llm_gateway:rl:{tenant_id}` does not reset.
"""

import argparse
import asyncio
import json
import os
import secrets
import sys
from pathlib import Path

import redis.asyncio as aioredis

# Allow running from repo root without PYTHONPATH=.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.security import hash_api_key  # noqa: E402


async def create_key(
    redis: aioredis.Redis,
    tenant_id: str,
    budget: int = 100_000,
    allowed_tiers: list[str] | None = None,
) -> tuple[str, str]:
    raw_key = f"gw_{secrets.token_urlsafe(32)}"
    key_hash = hash_api_key(raw_key)
    record = {
        "tenant_id": tenant_id,
        "status": "active",
        "budget": budget,
        "allowed_tiers": allowed_tiers if allowed_tiers is not None else ["fast", "balanced", "powerful"],
    }
    await redis.set(f"apikey:{key_hash}", json.dumps(record))
    return raw_key, key_hash


async def revoke_key(
    redis: aioredis.Redis,
    key_hash: str | None = None,
    raw_key: str | None = None,
) -> bool:
    digest = key_hash or (hash_api_key(raw_key) if raw_key else "")
    if not digest:
        raise ValueError("Must provide --key-hash or --key")

    raw = await redis.get(f"apikey:{digest}")
    if not raw:
        return False

    record = json.loads(raw)
    record["status"] = "revoked"
    await redis.set(f"apikey:{digest}", json.dumps(record))
    return True


async def rotate_key(
    redis: aioredis.Redis,
    key_hash: str | None = None,
    raw_key: str | None = None,
) -> tuple[str, str, str]:
    """
    Issue a new key for the same tenant_id, budget, and allowed_tiers,
    and revoke the old key. Budget usage for `tenant_id` is preserved.
    """
    old_digest = key_hash or (hash_api_key(raw_key) if raw_key else "")
    if not old_digest:
        raise ValueError("Must provide --key-hash or --key")

    raw = await redis.get(f"apikey:{old_digest}")
    if not raw:
        raise LookupError(f"API key not found for hash {old_digest}")

    old_record = json.loads(raw)
    tenant_id = str(old_record["tenant_id"])
    budget = int(old_record["budget"])
    allowed_tiers = list(old_record.get("allowed_tiers", ["fast", "balanced", "powerful"]))

    new_raw, new_digest = await create_key(
        redis,
        tenant_id=tenant_id,
        budget=budget,
        allowed_tiers=allowed_tiers,
    )
    old_record["status"] = "revoked"
    await redis.set(f"apikey:{old_digest}", json.dumps(old_record))
    return new_raw, new_digest, tenant_id


async def _main(args: argparse.Namespace) -> int:
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    redis = aioredis.from_url(redis_url, decode_responses=True)
    try:
        if args.command == "create":
            tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
            raw_key, key_hash = await create_key(redis, args.tenant, args.budget, tiers)
            print(f"Created key for tenant '{args.tenant}' (hash={key_hash})")
            print("Save this API key now — it will NOT be shown again:")
            print(raw_key)
        elif args.command == "revoke":
            ok = await revoke_key(redis, key_hash=args.key_hash, raw_key=args.key)
            if not ok:
                print("Error: key not found.", file=sys.stderr)
                return 1
            print("Key revoked.")
        elif args.command == "rotate":
            new_raw, new_hash, tenant_id = await rotate_key(
                redis, key_hash=args.key_hash, raw_key=args.key
            )
            print(f"Rotated key for tenant '{tenant_id}' (new_hash={new_hash}); old key revoked.")
            print("Save this new API key now — it will NOT be shown again:")
            print(new_raw)
    finally:
        await redis.aclose()
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Manage per-tenant gateway API keys in Redis")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("create", help="Create a new tenant API key")
    c.add_argument("--tenant", required=True, help="Tenant identifier")
    c.add_argument("--budget", type=int, default=100_000, help="Token budget per window")
    c.add_argument("--tiers", default="fast,balanced,powerful", help="Comma-separated allowed tiers")

    rv = sub.add_parser("revoke", help="Revoke an existing API key")
    rv.add_argument("--key-hash", default=None, help="SHA-256 hash of key")
    rv.add_argument("--key", default=None, help="Raw API key")

    rt = sub.add_parser("rotate", help="Rotate an API key (keeps tenant_id and budget usage)")
    rt.add_argument("--key-hash", default=None, help="SHA-256 hash of old key")
    rt.add_argument("--key", default=None, help="Raw old API key")

    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(parse_args())))
