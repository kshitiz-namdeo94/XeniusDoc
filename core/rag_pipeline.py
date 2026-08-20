import io
import time
from typing import List, Dict, Any, Optional, Tuple, Union
from core.config import settings
from core.document_processor import DocumentProcessor, ProcessedDocument, DocumentChunk
from core.llm_provider import LLMProviderFactory
from core.vector_store import PersistentQdrantStore, PersistentFAISSStore, VectorStoreBase
from core.telemetry import (
    ExecutionTelemetry,
    LatencyBreakdown,
    TokenUsage,
    CostEstimate,
    TelemetryTimer,
    calculate_cost
)


class RAGPipeline:
    """End-to-end RAG orchestrator integrating ingestion, indexing, retrieval, generation, and telemetry."""

    def __init__(
        self,
        chunk_size: int = settings.DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = settings.DEFAULT_CHUNK_OVERLAP,
        default_store_type: str = "qdrant"
    ):
        self.doc_processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.default_store_type = default_store_type

    def _get_vector_store(
        self,
        store_type: Optional[str] = None,
        collection_name: Optional[str] = None
    ) -> VectorStoreBase:
        stype = (store_type or self.default_store_type).lower()
        if stype == "qdrant":
            return PersistentQdrantStore(collection_name=collection_name)
        elif stype == "faiss":
            return PersistentFAISSStore(index_name=collection_name)
        else:
            raise ValueError(f"Unknown vector store type: '{stype}'. Supported: 'qdrant', 'faiss'")

    def ingest_pdf(
        self,
        pdf_file: Union[bytes, io.BytesIO, str],
        filename: str,
        doc_id: Optional[str] = None,
        provider: Optional[str] = None,
        store_type: Optional[str] = None,
        collection_name: Optional[str] = None,
        api_key: Optional[str] = None
    ) -> Tuple[ProcessedDocument, ExecutionTelemetry]:
        """
        Ingests a PDF: extracts pages, splits into chunks, computes embeddings,
        and saves to persistent vector storage while capturing latency and token metrics.
        """
        latencies = LatencyBreakdown()
        start_total = time.perf_counter()

        # Step 1: Safe extraction & chunking
        with TelemetryTimer() as proc_timer:
            processed_doc = self.doc_processor.process_pdf(
                pdf_file=pdf_file,
                filename=filename,
                doc_id=doc_id
            )
        latencies.document_processing_ms = proc_timer.elapsed_ms

        if not processed_doc.chunks:
            latencies.total_latency_ms = round((time.perf_counter() - start_total) * 1000.0, 2)
            prov = provider or settings.DEFAULT_PROVIDER
            telemetry = ExecutionTelemetry(
                provider=prov,
                model="none",
                embedding_model="none",
                latencies=latencies,
                tokens=TokenUsage(),
                cost=CostEstimate()
            )
            return processed_doc, telemetry

        # Step 2: Embedding computation & indexing
        embeddings, emb_model_name = LLMProviderFactory.get_embeddings(
            provider=provider,
            api_key=api_key
        )
        store = self._get_vector_store(store_type=store_type, collection_name=collection_name)

        # Estimate embedding tokens
        total_emb_text = " ".join([c.text for c in processed_doc.chunks])
        emb_tokens = LLMProviderFactory.estimate_tokens(total_emb_text)

        with TelemetryTimer() as emb_timer:
            store.add_chunks(processed_doc.chunks, embeddings)
        latencies.embedding_ms = emb_timer.elapsed_ms

        latencies.total_latency_ms = round((time.perf_counter() - start_total) * 1000.0, 2)

        prov = provider or settings.DEFAULT_PROVIDER
        cost = calculate_cost(
            model=settings.OPENAI_MODEL if prov == "openai" else settings.GEMINI_MODEL,
            embedding_model=emb_model_name,
            embedding_tokens=emb_tokens
        )

        telemetry = ExecutionTelemetry(
            provider=prov,
            model="none",
            embedding_model=emb_model_name,
            latencies=latencies,
            tokens=TokenUsage(
                embedding_tokens=emb_tokens,
                total_tokens=emb_tokens
            ),
            cost=cost,
            additional_metadata={
                "chunks_indexed": len(processed_doc.chunks),
                "store_type": store_type or self.default_store_type
            }
        )

        return processed_doc, telemetry

    def query(
        self,
        question: str,
        doc_id: Optional[str] = None,
        top_k: int = settings.DEFAULT_TOP_K,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        store_type: Optional[str] = None,
        collection_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2
    ) -> Tuple[str, List[Tuple[DocumentChunk, float]], ExecutionTelemetry]:
        """
        Queries the knowledge base: retrieves top-k similar chunks, constructs grounded prompt,
        generates answer with LLM, and calculates latency breakdown & cost.
        """
        latencies = LatencyBreakdown()
        start_total = time.perf_counter()

        prov = provider or settings.DEFAULT_PROVIDER
        embeddings, emb_model_name = LLMProviderFactory.get_embeddings(
            provider=prov,
            api_key=api_key
        )
        store = self._get_vector_store(store_type=store_type, collection_name=collection_name)

        # Step 1: Similarity Search
        with TelemetryTimer() as search_timer:
            retrieved_chunks_and_scores = store.similarity_search(
                query=question,
                embeddings=embeddings,
                top_k=top_k,
                doc_id=doc_id
            )
        latencies.vector_search_ms = search_timer.elapsed_ms

        if not retrieved_chunks_and_scores:
            latencies.total_latency_ms = round((time.perf_counter() - start_total) * 1000.0, 2)
            telemetry = ExecutionTelemetry(
                provider=prov,
                model=model_name or (settings.OPENAI_MODEL if prov == "openai" else settings.GEMINI_MODEL),
                embedding_model=emb_model_name,
                latencies=latencies,
                tokens=TokenUsage(),
                cost=CostEstimate()
            )
            return "No relevant context found in the document to answer your question.", [], telemetry

        # Step 2: Prompt Formatting & Context Safeguards
        context_texts = [chunk.text for chunk, _ in retrieved_chunks_and_scores]
        messages = LLMProviderFactory.format_qa_prompt(context_texts, question)

        # Estimate Prompt Tokens
        full_prompt_str = " ".join([m.content for m in messages if isinstance(m.content, str)])
        prompt_tokens = LLMProviderFactory.estimate_tokens(full_prompt_str)

        # Step 3: LLM Generation
        llm, active_model = LLMProviderFactory.get_chat_model(
            provider=prov,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature
        )

        with TelemetryTimer() as gen_timer:
            ai_message = llm.invoke(messages)
        latencies.llm_generation_ms = gen_timer.elapsed_ms

        if isinstance(ai_message.content, str):
            response_text = ai_message.content
        elif isinstance(ai_message.content, list):
            extracted = []
            for part in ai_message.content:
                if isinstance(part, str):
                    extracted.append(part)
                elif isinstance(part, dict) and "text" in part:
                    extracted.append(part["text"])
                elif hasattr(part, "text"):
                    extracted.append(part.text)
                else:
                    extracted.append(str(part))
            response_text = "\n".join(extracted)
        else:
            response_text = str(ai_message.content)

        # Token counting from usage_metadata if available, else estimate
        completion_tokens = 0
        if hasattr(ai_message, "usage_metadata") and ai_message.usage_metadata:
            meta = ai_message.usage_metadata
            prompt_tokens = meta.get("input_tokens", prompt_tokens)
            completion_tokens = meta.get("output_tokens", 0)
        else:
            completion_tokens = LLMProviderFactory.estimate_tokens(response_text)

        total_tokens = prompt_tokens + completion_tokens
        latencies.total_latency_ms = round((time.perf_counter() - start_total) * 1000.0, 2)

        cost = calculate_cost(
            model=active_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_model=emb_model_name,
            embedding_tokens=LLMProviderFactory.estimate_tokens(question)
        )

        telemetry = ExecutionTelemetry(
            provider=prov,
            model=active_model,
            embedding_model=emb_model_name,
            latencies=latencies,
            tokens=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                embedding_tokens=LLMProviderFactory.estimate_tokens(question)
            ),
            cost=cost,
            additional_metadata={
                "retrieved_chunks_count": len(retrieved_chunks_and_scores),
                "store_type": store_type or self.default_store_type
            }
        )

        return response_text, retrieved_chunks_and_scores, telemetry

    def list_documents(
        self,
        store_type: Optional[str] = None,
        collection_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List all indexed documents in the active vector database."""
        store = self._get_vector_store(store_type=store_type, collection_name=collection_name)
        return store.list_documents()

    def delete_document(
        self,
        doc_id: str,
        store_type: Optional[str] = None,
        collection_name: Optional[str] = None
    ) -> bool:
        """Delete document from active vector database."""
        store = self._get_vector_store(store_type=store_type, collection_name=collection_name)
        return store.delete_document(doc_id=doc_id)
