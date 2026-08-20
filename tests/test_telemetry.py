import time
import pytest
from core.telemetry import TelemetryTimer, calculate_cost, LatencyBreakdown, TokenUsage


def test_telemetry_timer():
    with TelemetryTimer() as timer:
        time.sleep(0.05)
    assert timer.elapsed_ms >= 40.0
    assert timer.elapsed_ms < 500.0


def test_calculate_cost_gpt4o_mini():
    cost = calculate_cost(
        model="gpt-4o-mini",
        prompt_tokens=10_000,
        completion_tokens=2_000,
        embedding_model="text-embedding-3-small",
        embedding_tokens=5_000
    )
    # prompt: 10k * $0.15/1M = $0.0015
    # completion: 2k * $0.60/1M = $0.0012
    # embedding: 5k * $0.02/1M = $0.0001
    # total = 0.0028
    assert abs(cost.prompt_cost_usd - 0.0015) < 1e-5
    assert abs(cost.completion_cost_usd - 0.0012) < 1e-5
    assert abs(cost.embedding_cost_usd - 0.0001) < 1e-5
    assert abs(cost.total_cost_usd - 0.0028) < 1e-5


def test_calculate_cost_gemini():
    cost = calculate_cost(
        model="gemini-1.5-flash",
        prompt_tokens=100_000,
        completion_tokens=10_000
    )
    # prompt: 100k * $0.075/1M = $0.0075
    # completion: 10k * $0.30/1M = $0.003
    # total = 0.0105
    assert abs(cost.prompt_cost_usd - 0.0075) < 1e-5
    assert abs(cost.completion_cost_usd - 0.0030) < 1e-5
    assert abs(cost.total_cost_usd - 0.0105) < 1e-5
