# xeniusDoc: AI Document Intelligence Engine & RAG Microservice

**xeniusDoc** is an asynchronous Retrieval-Augmented Generation (RAG) microservice and interactive document intelligence engine. It parses PDF documents into semantic vector stores, providing grounded question answering with sub-second retrieval, source citations with page numbers, fine-grained stage-by-stage latency telemetry, and real-time USD cost estimation.

---

## 🏛️ System Architecture

```mermaid
graph TD
    subgraph IngestionPipeline ["1. Document Ingestion Pipeline"]
        PDF["PDF Upload (FastAPI / Streamlit)"]
        Parser["Safe PDF Extractor (Null-Guarded)"]
        Chunker["Recursive Character Text Splitter"]
        EmbGen["Embedding Generator (Gemini / OpenAI)"]
        PDF --> Parser --> Chunker --> EmbGen
    end

    subgraph StorageLayer ["2. Persistent Vector Database Layer"]
        Qdrant[("Persistent Qdrant Vector DB (Disk / Cloud)")]
        FAISSStore[("Persistent FAISS Index")]
        Registry[("Document & Chunk Registry (JSON)")]
        EmbGen --> Qdrant
        EmbGen --> FAISSStore
        Chunker --> Registry
    end

    subgraph RetrievalGeneration ["3. Retrieval & Grounded Generation"]
        UserQuery["User Natural Language Question"]
        VecSearch["Top-K Cosine Similarity Search"]
        ContextAssembler["Grounded Prompt & Context Window Assembler"]
        LLMSynth["LLM Answer Synthesis (Gemini 3.6 Flash / GPT-4o)"]
        UserQuery --> VecSearch
        Qdrant -.-> VecSearch
        FAISSStore -.-> VecSearch
        VecSearch --> ContextAssembler
        ContextAssembler --> LLMSynth
    end

    subgraph TelemetryLayer ["4. Telemetry & Cost Accounting"]
        Timer["Latency Profiler (Processing, Embedding, Search, LLM)"]
        CostEngine["Token Accounting & USD Pricing Calculator"]
        LLMSynth --> Timer
        LLMSynth --> CostEngine
    end

    subgraph Interfaces ["5. Access Interfaces"]
        FastAPIApp["FastAPI Async Microservice (/api/v1)"]
        StreamlitUI["Interactive Streamlit UI (xeniusDoc/PDFChat.py)"]
        FastAPIApp --> IngestionPipeline
        FastAPIApp --> RetrievalGeneration
        StreamlitUI --> IngestionPipeline
        StreamlitUI --> RetrievalGeneration
    end
```

---

## ✨ Key Features

- **Persistent Vector Storage Backends**:
  - **Qdrant**: Embedded on-disk vector database (no Docker required), or connect to remote Qdrant clusters.
  - **FAISS**: Local disk-persisted vector store with automatic serialization and registry tracking.
- **FastAPI Async Microservice**:
  - REST endpoints for document ingestion, grounded semantic search, document deletion/listing, and multi-provider benchmarking.
- **Multi-Provider LLM & Embedding Support**:
  - **Google Gemini**: `gemini-3.6-flash`, `gemini-3.7-flash`, `models/gemini-embedding-001`.
  - **OpenAI**: `gpt-4o-mini`, `gpt-4o`, `text-embedding-3-small`.
- **Latency & Cost Telemetry**:
  - Profiles stage-by-stage latency (`document_processing_ms`, `embedding_ms`, `vector_search_ms`, `llm_generation_ms`, `total_latency_ms`).
  - Real-time token accounting and USD cost calculation.
- **Grounded Source Citations**:
  - Exact page numbers, similarity scores, and document excerpts returned with every answer.
- **Hardened PDF Processing**:
  - Safely extracts text with null guards for scanned/empty pages and boundary preservation.
- **Streamlit Interactive UI**:
  - Responsive two-column chat interface with live metrics, upload controls, and retrieved citation cards.

---

## 📁 Project Structure

```text
xeniusDoc/
├── api/
│   ├── main.py               # FastAPI microservice entry point & routes
│   └── schemas.py            # Pydantic v2 request & response schemas
├── core/
│   ├── __init__.py           # Package exports
│   ├── config.py             # App settings, environment loading & pricing tables
│   ├── document_processor.py # PDF text extraction & semantic chunking
│   ├── llm_provider.py       # OpenAI & Gemini LLM/Embedding factory
│   ├── rag_pipeline.py       # End-to-end RAG orchestrator with telemetry
│   ├── telemetry.py          # Latency timers & cost calculators
│   └── vector_store.py       # Persistent Qdrant & FAISS vector store backends
├── xeniusDoc/
│   └── PDFChat.py            # Streamlit interactive UI application
├── tests/
│   ├── test_api_endpoints.py # Integration tests for FastAPI endpoints
│   ├── test_document_processor.py # Unit tests for PDF parser & chunking
│   ├── test_telemetry.py     # Unit tests for latency timers & pricing
│   └── test_vector_store.py  # Tests for Qdrant & FAISS vector store lifecycles
├── app.py                    # Standalone Gemini demonstration app
├── requirements.txt          # Python dependencies
└── .env.example              # Environment variables template
```

---

## 🚀 Setup & Installation

### 1. Install Dependencies

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
# Primary LLM provider: 'gemini' or 'openai'
DEFAULT_PROVIDER=gemini

# Google Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here

# OpenAI API Key (Optional if using Gemini)
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Remote Qdrant Cloud (defaults to local disk in data/qdrant_db)
# QDRANT_URL=https://xyz.qdrant.tech
# QDRANT_API_KEY=your_qdrant_key
```

---

## 🌐 How to Run

### 1. Interactive Streamlit Web UI

```bash
streamlit run xeniusDoc/PDFChat.py
```
Open **http://localhost:8501** to upload PDFs and ask questions interactively.

### 2. FastAPI REST Microservice

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation is available at **http://localhost:8000/docs**.

---

## 📡 REST API Endpoints

### 1. Health Check
`GET /api/v1/health`

```bash
curl -X GET "http://localhost:8000/api/v1/health"
```

---

### 2. Ingest PDF Document
`POST /api/v1/ingest` (Multipart Form)

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
  -F "file=@sample_document.pdf" \
  -F "provider=gemini" \
  -F "store_type=qdrant"
```

**Response Example:**
```json
{
  "doc_id": "7b8f9e21-0a34-4b56-9a2c-123456789abc",
  "filename": "sample_document.pdf",
  "total_pages": 5,
  "extracted_characters": 8420,
  "total_chunks": 11,
  "warning": null,
  "telemetry": {
    "provider": "gemini",
    "model": "none",
    "embedding_model": "models/gemini-embedding-001",
    "latencies": {
      "document_processing_ms": 42.5,
      "embedding_ms": 310.2,
      "vector_search_ms": 0.0,
      "llm_generation_ms": 0.0,
      "total_latency_ms": 352.7
    },
    "tokens": {
      "prompt_tokens": 0,
      "completion_tokens": 0,
      "total_tokens": 2105,
      "embedding_tokens": 2105
    },
    "cost": {
      "total_cost_usd": 0.0000526
    }
  }
}
```

---

### 3. Query Knowledge Base
`POST /api/v1/query` (JSON Payload)

```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main findings in Section 3?",
    "doc_id": "7b8f9e21-0a34-4b56-9a2c-123456789abc",
    "top_k": 4,
    "provider": "gemini"
  }'
```

**Response Example:**
```json
{
  "answer": "According to Section 3 of the document, the key findings demonstrate...",
  "sources": [
    {
      "chunk_id": "c1a2b3c4-...",
      "doc_id": "7b8f9e21-...",
      "filename": "sample_document.pdf",
      "page_number": 3,
      "text": "Section 3: Key Findings...",
      "score": 0.8921
    }
  ],
  "telemetry": {
    "provider": "gemini",
    "model": "gemini-3.6-flash",
    "embedding_model": "models/gemini-embedding-001",
    "latencies": {
      "vector_search_ms": 12.4,
      "llm_generation_ms": 580.1,
      "total_latency_ms": 593.5
    },
    "tokens": {
      "prompt_tokens": 820,
      "completion_tokens": 95,
      "total_tokens": 915
    },
    "cost": {
      "total_cost_usd": 0.000090
    }
  }
}
```

---

### 4. Document Management & Benchmarking
- `GET /api/v1/documents?store_type=qdrant` — List all indexed documents.
- `DELETE /api/v1/documents/{doc_id}?store_type=qdrant` — Remove document & embeddings.
- `POST /api/v1/benchmark` — Evaluate latency, tokens, and cost across providers.

---

## 🧪 Automated Tests

Run the full test suite with `pytest`:

```bash
pytest -v
```
