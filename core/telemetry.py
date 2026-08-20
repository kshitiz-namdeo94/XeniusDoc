import time
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from core.config import settings


class LatencyBreakdown(BaseModel):
    """Detailed timing breakdown for pipeline stages (in milliseconds)."""
    document_processing_ms: float = 0.0
    embedding_ms: float = 0.0
    vector_search_ms: float = 0.0
    llm_generation_ms: float = 0.0
    total_latency_ms: float = 0.0


class TokenUsage(BaseModel):
    """Token accounting across the request."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    embedding_tokens: int = 0


class CostEstimate(BaseModel):
    """Estimated costs in USD."""
    prompt_cost_usd: float = 0.0
    completion_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class ExecutionTelemetry(BaseModel):
    """Combined telemetry profile for an operation."""
    provider: str
    model: str
    embedding_model: str
    latencies: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    cost: CostEstimate = Field(default_factory=CostEstimate)
    additional_metadata: Dict[str, Any] = Field(default_factory=dict)


class TelemetryTimer:
    """Context manager for timing pipeline operations with millisecond precision."""

    def __init__(self):
        self.start_time: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = round((time.perf_counter() - self.start_time) * 1000.0, 2)


def calculate_cost(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    embedding_model: Optional[str] = None,
    embedding_tokens: int = 0
) -> CostEstimate:
    """Compute estimated USD cost based on token counts and model pricing."""
    pricing = settings.PRICING_TABLE.get(model, {"input_per_million": 0.15, "output_per_million": 0.60})
    prompt_cost = (prompt_tokens / 1_000_000.0) * pricing.get("input_per_million", 0.0)
    completion_cost = (completion_tokens / 1_000_000.0) * pricing.get("output_per_million", 0.0)

    emb_cost = 0.0
    if embedding_model and embedding_tokens > 0:
        emb_pricing = settings.PRICING_TABLE.get(embedding_model, {"input_per_million": 0.02, "output_per_million": 0.0})
        emb_cost = (embedding_tokens / 1_000_000.0) * emb_pricing.get("input_per_million", 0.0)

    total_cost = prompt_cost + completion_cost + emb_cost

    return CostEstimate(
        prompt_cost_usd=round(prompt_cost, 7),
        completion_cost_usd=round(completion_cost, 7),
        embedding_cost_usd=round(emb_cost, 7),
        total_cost_usd=round(total_cost, 7)
    )
