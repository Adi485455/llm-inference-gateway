"""
Tests for app/core/metrics.py (Step 4: bounded latency samples).
"""
from app.core.metrics import GatewayMetrics


class TestGatewayMetricsBoundedSamples:
    async def test_latency_samples_capped_at_10000(self):
        gm = GatewayMetrics()
        for i in range(10_001):
            await gm.record_latency(float(i) * 0.001)

        assert len(gm._latency_samples) == 10_000

        snap = await gm.snapshot()
        assert snap["latency_seconds"]["samples"] == 10_000
        assert snap["counters"]["completed_requests"] == 10_001
        # Oldest sample (0.0) should have been evicted; first remaining is 0.001
        assert gm._latency_samples[0] == 0.001
