"""
Tests for Phase 2 — Step 10 (Multiple replicas):
  - Concurrency & queue division across REPLICA_COUNT
  - Shared Redis CircuitBreaker state across two independent replica instances
  - Multi-replica Nginx & docker-compose config presence
"""
import asyncio
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import redis.asyncio as aioredis

import app.core.circuit_breaker as cb_module
from app.core.circuit_breaker import CircuitBreaker, CircuitState
from app.core.queue import per_replica_limits


class TestReplicaConcurrencyDivision:
    def test_divides_evenly_across_two_replicas(self):
        c, q = per_replica_limits(max_concurrent=10, max_queue=50, replica_count=2)
        assert c == 5
        assert q == 25

    def test_clamps_minimum_to_one(self):
        c, q = per_replica_limits(max_concurrent=2, max_queue=3, replica_count=10)
        assert c == 1
        assert q == 1

    def test_single_replica_keeps_full_limits(self):
        c, q = per_replica_limits(max_concurrent=10, max_queue=50, replica_count=1)
        assert c == 10
        assert q == 50


class TestSharedRedisCircuitBreakerAcrossReplicas:
    @pytest.fixture
    async def live_redis(self):
        url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        client = aioredis.from_url(url, decode_responses=True)
        try:
            await client.ping()
        except Exception as exc:
            await client.aclose()
            pytest.skip(f"Live Redis not available: {exc}")
        yield client
        keys = [k async for k in client.scan_iter("llm_gateway:cb:*")]
        if keys:
            await client.delete(*keys)
        await client.aclose()

    async def test_two_replicas_share_open_half_open_and_closed_state(self, live_redis):
        replica1 = CircuitBreaker("shared-fast", failure_threshold=3, recovery_timeout=0.1)
        replica2 = CircuitBreaker("shared-fast", failure_threshold=3, recovery_timeout=0.1)

        with patch.object(cb_module, "redis_client", live_redis):
            assert await replica1.can_attempt() is True
            assert await replica2.can_attempt() is True

            # Replica 1 experiences 3 consecutive failures -> trips OPEN in Redis
            for _ in range(3):
                await replica1.record_failure()
            assert replica1.state == CircuitState.OPEN

            # Replica 2 immediately sees OPEN without experiencing any local failures
            assert await replica2.can_attempt() is False
            assert replica2.state == CircuitState.OPEN

            # Wait past recovery_timeout -> Replica 2 transitions to HALF_OPEN and succeeds
            await asyncio.sleep(0.15)
            assert await replica2.can_attempt() is True
            assert replica2.state == CircuitState.HALF_OPEN
            await replica2.record_success()

            # Replica 1 immediately sees CLOSED again
            assert await replica1.can_attempt() is True
            assert replica1.state == CircuitState.CLOSED


class TestMultiReplicaDeploymentConfigs:
    def test_nginx_and_compose_configs_present(self):
        root = Path(__file__).resolve().parent.parent
        nginx = (root / "nginx.conf").read_text()
        compose = (root / "docker-compose.yml").read_text()
        prom = (root / "prometheus.yml").read_text()

        assert "gateway-1:8000" in nginx
        assert "gateway-2:8000" in nginx
        assert "proxy_buffering off;" in nginx
        assert "proxy_next_upstream" in nginx

        assert "gateway-1:" in compose
        assert "gateway-2:" in compose
        assert "REPLICA_COUNT" in compose
        assert "nginx:" in compose

        assert "gateway-1:8000" in prom
        assert "gateway-2:8000" in prom
