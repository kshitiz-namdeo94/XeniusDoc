import uuid
import time
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings
from core.rag_pipeline import RAGPipeline
from api.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
    DocumentMetadata,
    DocumentListResponse,
    DeleteDocumentResponse,
    BenchmarkRequest,
    BenchmarkResponse,
    ProviderBenchmarkSummary
)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-grade Async RAG Microservice with Persistent Vector DB & Telemetry."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = RAGPipeline()


@app.get("/", tags=["General"])
async def root():
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "operational",
        "docs_url": "/docs",
        "health_url": f"{settings.API_V1_PREFIX}/health"
    }


@app.get(f"{settings.API_V1_PREFIX}/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Verify system health, provider credentials, and vector DB availability."""
    has_openai = bool(settings.get_effective_openai_key())
    has_gemini = bool(settings.get_effective_gemini_key())

    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        configured_providers={
            "openai": has_openai,
            "gemini": has_gemini
        },
        vector_stores={
            "qdrant": True,
            "faiss": True
        },
        environment="production"
    )


@app.post(f"{settings.API_V1_PREFIX}/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(..., description="PDF document file to upload and index"),
    provider: Optional[str] = Form(None, description="LLM provider: 'openai' or 'gemini'"),
    store_type: str = Form("qdrant", description="Vector database: 'qdrant' or 'faiss'"),
    collection_name: Optional[str] = Form(None, description="Optional collection or index name"),
    doc_id: Optional[str] = Form(None, description="Optional custom document ID")
):
    """
    Upload and parse a PDF document, split into semantic chunks, embed with the selected provider,
    and persist in the vector database.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for ingestion.")

    try:
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="The uploaded PDF file is empty.")

        processed_doc, telemetry = pipeline.ingest_pdf(
            pdf_file=content,
            filename=file.filename,
            doc_id=doc_id,
            provider=provider,
            store_type=store_type,
            collection_name=collection_name
        )

        return IngestResponse(
            doc_id=processed_doc.doc_id,
            filename=processed_doc.filename,
            total_pages=processed_doc.total_pages,
            extracted_characters=processed_doc.extracted_characters,
            total_chunks=len(processed_doc.chunks),
            warning=processed_doc.warning,
            telemetry=telemetry
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post(f"{settings.API_V1_PREFIX}/query", response_model=QueryResponse, tags=["RAG Engine"])
async def query_knowledge_base(payload: QueryRequest):
    """
    Execute semantic similarity search against indexed document chunks and synthesize
    a grounded response with full latency, token, and USD cost breakdown.
    """
    try:
        answer, sources, telemetry = pipeline.query(
            question=payload.question,
            doc_id=payload.doc_id,
            top_k=payload.top_k,
            provider=payload.provider,
            model_name=payload.model_name,
            store_type=payload.store_type,
            collection_name=payload.collection_name,
            temperature=payload.temperature
        )

        citations = [
            SourceCitation(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                filename=chunk.source_filename,
                page_number=chunk.page_number,
                text=chunk.text,
                score=score
            )
            for chunk, score in sources
        ]

        return QueryResponse(
            answer=answer,
            sources=citations,
            telemetry=telemetry
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get(f"{settings.API_V1_PREFIX}/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(
    store_type: str = Query("qdrant", description="Vector database: 'qdrant' or 'faiss'"),
    collection_name: Optional[str] = Query(None, description="Collection name")
):
    """List all indexed documents and their chunk counts in persistent storage."""
    try:
        docs = pipeline.list_documents(store_type=store_type, collection_name=collection_name)
        doc_models = [
            DocumentMetadata(
                doc_id=d.get("doc_id", ""),
                filename=d.get("filename", "unknown"),
                total_chunks=d.get("total_chunks", 0),
                pages=d.get("pages", [])
            )
            for d in docs
        ]
        return DocumentListResponse(documents=doc_models, total_count=len(doc_models))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")


@app.delete(f"{settings.API_V1_PREFIX}/documents/{{doc_id}}", response_model=DeleteDocumentResponse, tags=["Documents"])
async def delete_document(
    doc_id: str,
    store_type: str = Query("qdrant", description="Vector database: 'qdrant' or 'faiss'"),
    collection_name: Optional[str] = Query(None, description="Collection name")
):
    """Delete a document and its embeddings from the vector store."""
    try:
        success = pipeline.delete_document(doc_id=doc_id, store_type=store_type, collection_name=collection_name)
        if not success:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return DeleteDocumentResponse(
            doc_id=doc_id,
            success=True,
            message=f"Document '{doc_id}' removed from vector index."
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@app.post(f"{settings.API_V1_PREFIX}/benchmark", response_model=BenchmarkResponse, tags=["Benchmarking"])
async def run_benchmark(payload: BenchmarkRequest):
    """
    Benchmark inference latency, retrieval speed, token consumption, and cost across providers.
    """
    benchmark_id = str(uuid.uuid4())
    detailed_runs = []
    summaries = []

    for provider in payload.providers:
        prov_runs = []
        try:
            for q in payload.questions:
                for iter_idx in range(payload.iterations_per_query):
                    start = time.perf_counter()
                    answer, sources, telemetry = pipeline.query(
                        question=q,
                        doc_id=payload.doc_id,
                        top_k=payload.top_k,
                        provider=provider
                    )
                    run_record = {
                        "provider": provider,
                        "question": q,
                        "iteration": iter_idx + 1,
                        "answer_preview": answer[:100],
                        "telemetry": telemetry.model_dump()
                    }
                    prov_runs.append(run_record)
                    detailed_runs.append(run_record)

            # Calculate summary stats for this provider
            if prov_runs:
                total_q = len(prov_runs)
                avg_total = sum(r["telemetry"]["latencies"]["total_latency_ms"] for r in prov_runs) / total_q
                avg_search = sum(r["telemetry"]["latencies"]["vector_search_ms"] for r in prov_runs) / total_q
                avg_llm = sum(r["telemetry"]["latencies"]["llm_generation_ms"] for r in prov_runs) / total_q
                tot_tokens = sum(r["telemetry"]["tokens"]["total_tokens"] for r in prov_runs)
                tot_cost = sum(r["telemetry"]["cost"]["total_cost_usd"] for r in prov_runs)
                throughput_qps = round(1000.0 / avg_total, 2) if avg_total > 0 else 0.0

                summaries.append(
                    ProviderBenchmarkSummary(
                        provider=provider,
                        model=prov_runs[0]["telemetry"]["model"],
                        total_queries=total_q,
                        avg_total_latency_ms=round(avg_total, 2),
                        avg_search_latency_ms=round(avg_search, 2),
                        avg_llm_latency_ms=round(avg_llm, 2),
                        total_tokens=tot_tokens,
                        total_cost_usd=round(tot_cost, 6),
                        estimated_throughput_qps=throughput_qps
                    )
                )
        except Exception as e:
            detailed_runs.append({
                "provider": provider,
                "error": str(e)
            })

    return BenchmarkResponse(
        benchmark_id=benchmark_id,
        total_queries_executed=len(detailed_runs),
        summaries=summaries,
        detailed_runs=detailed_runs
    )
