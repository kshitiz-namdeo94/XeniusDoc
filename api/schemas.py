from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from core.telemetry import ExecutionTelemetry


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    configured_providers: Dict[str, bool]
    vector_stores: Dict[str, bool]
    environment: str = "production"


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    total_pages: int
    extracted_characters: int
    total_chunks: int
    warning: Optional[str] = None
    telemetry: ExecutionTelemetry


class QueryRequest(BaseModel):
    question: str = Field(..., description="Natural language question to ask against the document")
    doc_id: Optional[str] = Field(None, description="Optional doc_id filter to scope search")
    top_k: int = Field(4, description="Number of context chunks to retrieve", ge=1, le=20)
    provider: Optional[str] = Field(None, description="LLM provider: 'openai' or 'gemini'")
    model_name: Optional[str] = Field(None, description="Specific model override")
    store_type: str = Field("qdrant", description="Vector store backend: 'qdrant' or 'faiss'")
    collection_name: Optional[str] = Field(None, description="Collection / Index name")
    temperature: float = Field(0.2, description="Sampling temperature", ge=0.0, le=1.0)


class SourceCitation(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]
    telemetry: ExecutionTelemetry


class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    total_chunks: int
    pages: List[int] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    documents: List[DocumentMetadata]
    total_count: int


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    success: bool
    message: str


class BenchmarkRequest(BaseModel):
    questions: List[str] = Field(..., min_length=1, description="List of benchmark questions to evaluate")
    doc_id: Optional[str] = Field(None, description="Optional document ID to query against")
    providers: List[str] = Field(default_factory=lambda: ["gemini", "openai"], description="Providers to benchmark")
    top_k: int = Field(4, ge=1, le=10)
    iterations_per_query: int = Field(1, ge=1, le=5)


class ProviderBenchmarkSummary(BaseModel):
    provider: str
    model: str
    total_queries: int
    avg_total_latency_ms: float
    avg_search_latency_ms: float
    avg_llm_latency_ms: float
    total_tokens: int
    total_cost_usd: float
    estimated_throughput_qps: float


class BenchmarkResponse(BaseModel):
    benchmark_id: str
    total_queries_executed: int
    summaries: List[ProviderBenchmarkSummary]
    detailed_runs: List[Dict[str, Any]]
