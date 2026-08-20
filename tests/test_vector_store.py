import os
import shutil
import pytest
from typing import List
from langchain_core.embeddings import Embeddings
from core.document_processor import DocumentChunk
from core.vector_store import PersistentQdrantStore, PersistentFAISSStore


class MockEmbeddings(Embeddings):
    """Deterministic mock embeddings for testing vector stores without external API calls."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # 16-dimensional deterministic embedding based on string hash & length
        vectors = []
        for text in texts:
            val = float(len(text) % 10) / 10.0
            vec = [val] * 16
            vectors.append(vec)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        val = float(len(text) % 10) / 10.0
        return [val] * 16


def test_qdrant_store_lifecycle(tmp_path):
    collection_name = "test_qdrant_lifecycle"
    store = PersistentQdrantStore(collection_name=collection_name)
    embeddings = MockEmbeddings()

    chunks = [
        DocumentChunk(
            doc_id="doc_test_1",
            source_filename="test_policy.pdf",
            page_number=1,
            text="Employee health benefits and coverage policy."
        ),
        DocumentChunk(
            doc_id="doc_test_1",
            source_filename="test_policy.pdf",
            page_number=2,
            text="Annual leave, sick days, and vacation guidelines."
        )
    ]

    # Add chunks
    added_count = store.add_chunks(chunks, embeddings)
    assert added_count == 2

    # Search
    results = store.similarity_search("health benefits", embeddings, top_k=2)
    assert len(results) > 0
    top_chunk, score = results[0]
    assert top_chunk.source_filename == "test_policy.pdf"

    # List documents
    docs = store.list_documents()
    assert len(docs) >= 1
    assert any(d["doc_id"] == "doc_test_1" for d in docs)

    # Delete
    deleted = store.delete_document("doc_test_1")
    assert deleted is True


def test_faiss_store_lifecycle(tmp_path):
    index_name = "test_faiss_lifecycle"
    store = PersistentFAISSStore(index_name=index_name)
    embeddings = MockEmbeddings()

    chunks = [
        DocumentChunk(
            doc_id="doc_faiss_1",
            source_filename="manual.pdf",
            page_number=1,
            text="Installation instructions for database connector."
        )
    ]

    added = store.add_chunks(chunks, embeddings)
    assert added == 1

    results = store.similarity_search("database connector", embeddings, top_k=1)
    assert len(results) == 1
    assert results[0][0].doc_id == "doc_faiss_1"
