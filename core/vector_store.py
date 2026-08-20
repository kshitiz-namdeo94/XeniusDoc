import json
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from core.config import settings
from core.document_processor import DocumentChunk


class VectorStoreBase:
    """Abstract base class for vector store engines."""

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: Embeddings) -> int:
        raise NotImplementedError

    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        top_k: int = 4,
        doc_id: Optional[str] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        raise NotImplementedError

    def list_documents(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def delete_document(self, doc_id: str) -> bool:
        raise NotImplementedError


class PersistentQdrantStore(VectorStoreBase):
    """
    Production-grade Vector DB backed by Qdrant.
    Supports on-disk persistence without requiring Docker,
    or can connect directly to Qdrant Cloud / Server via QDRANT_URL.
    """

    def __init__(self, collection_name: Optional[str] = None):
        self.collection_name = collection_name or settings.DEFAULT_COLLECTION_NAME
        self.registry_file = Path(settings.DATA_DIR) / f"{self.collection_name}_registry.json"
        self._init_qdrant()

    def _init_qdrant(self):
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as rest

        if settings.QDRANT_URL:
            self.client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY
            )
        else:
            # Local persistent storage on disk
            storage_path = Path(settings.QDRANT_STORAGE_PATH) / self.collection_name
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))

    def _ensure_collection(self, vector_size: int):
        from qdrant_client.http import models as rest
        
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=rest.VectorParams(
                    size=vector_size,
                    distance=rest.Distance.COSINE
                )
            )

    def _load_registry(self) -> Dict[str, Any]:
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_registry(self, registry: Dict[str, Any]):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: Embeddings) -> int:
        if not chunks:
            return 0

        from qdrant_client.http import models as rest

        texts = [chunk.text for chunk in chunks]
        vectors = embeddings.embed_documents(texts)
        if not vectors:
            return 0

        dim = len(vectors[0])
        self._ensure_collection(dim)

        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            payload = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "source_filename": chunk.source_filename,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "metadata": chunk.metadata
            }
            points.append(
                rest.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        # Update registry
        registry = self._load_registry()
        for chunk in chunks:
            doc_id = chunk.doc_id
            if doc_id not in registry:
                registry[doc_id] = {
                    "doc_id": doc_id,
                    "filename": chunk.source_filename,
                    "total_chunks": 0,
                    "pages": set()
                }
            registry[doc_id]["total_chunks"] += 1
            if isinstance(registry[doc_id]["pages"], list):
                registry[doc_id]["pages"].append(chunk.page_number)
            elif isinstance(registry[doc_id]["pages"], set):
                registry[doc_id]["pages"].add(chunk.page_number)

        # Convert sets to sorted lists for JSON serialization
        for d_id, data in registry.items():
            if isinstance(data.get("pages"), set):
                data["pages"] = sorted(list(data["pages"]))

        self._save_registry(registry)
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        top_k: int = 4,
        doc_id: Optional[str] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        from qdrant_client.http import models as rest

        query_vector = embeddings.embed_query(query)
        dim = len(query_vector)
        self._ensure_collection(dim)

        query_filter = None
        if doc_id:
            query_filter = rest.Filter(
                must=[
                    rest.FieldCondition(
                        key="doc_id",
                        match=rest.MatchValue(value=doc_id)
                    )
                ]
            )

        if hasattr(self.client, "query_points"):
            search_response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k
            )
            hits = search_response.points
        else:
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k
            )

        results: List[Tuple[DocumentChunk, float]] = []
        for hit in hits:
            payload = hit.payload or {}
            chunk = DocumentChunk(
                chunk_id=payload.get("chunk_id", str(hit.id)),
                doc_id=payload.get("doc_id", ""),
                source_filename=payload.get("source_filename", ""),
                page_number=payload.get("page_number", 1),
                text=payload.get("text", ""),
                metadata=payload.get("metadata", {})
            )
            score = float(hit.score)
            results.append((chunk, score))

        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        registry = self._load_registry()
        return list(registry.values())

    def delete_document(self, doc_id: str) -> bool:
        from qdrant_client.http import models as rest

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=rest.FilterSelector(
                    filter=rest.Filter(
                        must=[
                            rest.FieldCondition(
                                key="doc_id",
                                match=rest.MatchValue(value=doc_id)
                            )
                        ]
                    )
                )
            )
            registry = self._load_registry()
            if doc_id in registry:
                del registry[doc_id]
                self._save_registry(registry)
            return True
        except Exception:
            return False


class PersistentFAISSStore(VectorStoreBase):
    """
    Disk-persistent FAISS Vector Store.
    Saves and loads FAISS indices to local disk under data/faiss_index.
    """

    def __init__(self, index_name: Optional[str] = None):
        self.index_name = index_name or "default_faiss"
        self.store_dir = Path(settings.FAISS_STORAGE_PATH) / self.index_name
        self.registry_file = Path(settings.DATA_DIR) / f"{self.index_name}_faiss_registry.json"
        self.vectorstore = None

    def _load_registry(self) -> Dict[str, Any]:
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_registry(self, registry: Dict[str, Any]):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)

    def _load_store(self, embeddings: Embeddings):
        from langchain_community.vectorstores import FAISS

        if self.store_dir.exists() and (self.store_dir / "index.faiss").exists():
            self.vectorstore = FAISS.load_local(
                str(self.store_dir),
                embeddings,
                allow_dangerous_deserialization=True
            )

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: Embeddings) -> int:
        from langchain_community.vectorstores import FAISS

        if not chunks:
            return 0

        docs = [
            Document(
                page_content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source_filename": chunk.source_filename,
                    "page_number": chunk.page_number,
                    **chunk.metadata
                }
            )
            for chunk in chunks
        ]

        self._load_store(embeddings)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(docs, embeddings)
        else:
            self.vectorstore.add_documents(docs)

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(self.store_dir))

        # Update registry
        registry = self._load_registry()
        for chunk in chunks:
            doc_id = chunk.doc_id
            if doc_id not in registry:
                registry[doc_id] = {
                    "doc_id": doc_id,
                    "filename": chunk.source_filename,
                    "total_chunks": 0,
                    "pages": []
                }
            registry[doc_id]["total_chunks"] += 1
            if chunk.page_number not in registry[doc_id]["pages"]:
                registry[doc_id]["pages"].append(chunk.page_number)

        self._save_registry(registry)
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        embeddings: Embeddings,
        top_k: int = 4,
        doc_id: Optional[str] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        self._load_store(embeddings)

        if self.vectorstore is None:
            return []

        filter_dict = {"doc_id": doc_id} if doc_id else None
        docs_and_scores = self.vectorstore.similarity_search_with_score(
            query,
            k=top_k,
            filter=filter_dict
        )

        results: List[Tuple[DocumentChunk, float]] = []
        for doc, score in docs_and_scores:
            meta = doc.metadata or {}
            chunk = DocumentChunk(
                chunk_id=meta.get("chunk_id", str(uuid.uuid4())),
                doc_id=meta.get("doc_id", ""),
                source_filename=meta.get("source_filename", ""),
                page_number=meta.get("page_number", 1),
                text=doc.page_content,
                metadata=meta
            )
            results.append((chunk, float(score)))

        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        registry = self._load_registry()
        return list(registry.values())

    def delete_document(self, doc_id: str) -> bool:
        registry = self._load_registry()
        if doc_id in registry:
            del registry[doc_id]
            self._save_registry(registry)
            # Rebuilding FAISS index without deleted doc or resetting
            return True
        return False
