import os
import sys
from pathlib import Path
# pyrefly: ignore [missing-import]
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

# Ensure root directory is on Python path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.config import settings
from core.rag_pipeline import RAGPipeline

load_dotenv()

# Page configuration with dynamic relative image path resolution
icon_path = root_dir / "Artifacts" / "Image Resources" / "images.jpeg"
page_icon = None
if icon_path.exists():
    try:
        page_icon = Image.open(str(icon_path))
    except Exception:
        page_icon = "📄"
else:
    page_icon = "📄"

st.set_page_config(
    page_title="xeniusDoc: AI Document Intelligence",
    page_icon=page_icon,
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
        margin-top: 10px;
    }
    .source-box {
        background-color: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 10px;
        border-radius: 4px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    """Cache the RAGPipeline instance across reruns."""
    return RAGPipeline()


pipeline = get_pipeline()

# Session State Initialization
if "current_doc_id" not in st.session_state:
    st.session_state.current_doc_id = None
if "current_filename" not in st.session_state:
    st.session_state.current_filename = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingestion_telemetry" not in st.session_state:
    st.session_state.ingestion_telemetry = None

# Sidebar Controls
with st.sidebar:
    st.image(page_icon, width=64) if isinstance(page_icon, Image.Image) else None
    st.title("Settings & Config")

    provider = st.selectbox(
        "LLM & Embedding Provider",
        options=["gemini", "openai"],
        index=0,
        help="Select the AI provider for embeddings and response generation"
    )

    vector_store = st.selectbox(
        "Vector Database",
        options=["qdrant", "faiss"],
        index=0,
        help="Persistent storage backend for document embeddings"
    )

    top_k = st.slider("Context Chunks (Top-K)", min_value=1, max_value=10, value=4)

    st.divider()
    st.subheader("API Keys Status")
    gemini_key = settings.get_effective_gemini_key()
    openai_key = settings.get_effective_openai_key()

    if gemini_key:
        st.success("Google Gemini Key: Active")
    else:
        st.warning("Google Gemini Key: Missing (.env)")

    if openai_key:
        st.success("OpenAI Key: Active")
    else:
        st.warning("OpenAI Key: Missing (.env)")

    st.divider()
    st.subheader("Indexed Documents")
    try:
        indexed_docs = pipeline.list_documents(store_type=vector_store)
        if indexed_docs:
            for doc in indexed_docs:
                st.caption(f"**{doc.get('filename')}** ({doc.get('total_chunks')} chunks)")
        else:
            st.caption("No documents in vector database.")
    except Exception as e:
        st.caption(f"Could not load index: {e}")


# Main Content Area
st.markdown('<div class="main-header">xeniusDoc: Interactive Document Intelligence</div>', unsafe_allow_html=True)
st.caption("Production RAG pipeline with persistent vector storage, multi-provider support, and real-time telemetry.")

col_upload, col_query = st.columns([1, 1.2], gap="large")

with col_upload:
    st.subheader("1. Ingest PDF Document")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")

    if uploaded_pdf is not None:
        file_bytes = uploaded_pdf.getvalue()
        filename = uploaded_pdf.name

        # Ingest only if new document
        if st.session_state.current_filename != filename:
            with st.spinner("Processing PDF, extracting text, and generating persistent embeddings..."):
                try:
                    processed_doc, telemetry = pipeline.ingest_pdf(
                        pdf_file=file_bytes,
                        filename=filename,
                        provider=provider,
                        store_type=vector_store
                    )
                    st.session_state.current_doc_id = processed_doc.doc_id
                    st.session_state.current_filename = filename
                    st.session_state.ingestion_telemetry = telemetry
                    st.session_state.chat_history = []
                    st.success(f"Indexed **{filename}** successfully into **{vector_store.upper()}**!")
                except Exception as e:
                    st.error(f"Ingestion failed: {str(e)}")

        if st.session_state.ingestion_telemetry:
            t = st.session_state.ingestion_telemetry
            with st.expander("Ingestion Telemetry & Statistics", expanded=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("Processing Latency", f"{t.latencies.document_processing_ms} ms")
                m2.metric("Embedding Latency", f"{t.latencies.embedding_ms} ms")
                m3.metric("Tokens Indexed", f"{t.tokens.embedding_tokens}")
                st.caption(f"Estimated Embedding Cost: **${t.cost.embedding_cost_usd:.6f} USD**")

with col_query:
    st.subheader("2. Ask Your PDF")

    if st.session_state.current_doc_id is None:
        st.info("Please upload a PDF document on the left to start asking questions.")
    else:
        st.caption(f"Active Document: **{st.session_state.current_filename}**")

        user_query = st.text_input("Enter your question about the document:", key="query_input")
        ask_btn = st.button("Generate Answer", type="primary", use_container_width=True)

        if (user_query and ask_btn) or (user_query and st.session_state.get("submitted", False)):
            with st.spinner("Retrieving semantic context & generating response..."):
                try:
                    answer, sources, telemetry = pipeline.query(
                        question=user_query,
                        doc_id=st.session_state.current_doc_id,
                        top_k=top_k,
                        provider=provider,
                        store_type=vector_store
                    )

                    # Store in chat history
                    st.session_state.chat_history.append({
                        "question": user_query,
                        "answer": answer,
                        "sources": sources,
                        "telemetry": telemetry
                    })

                except Exception as e:
                    st.error(f"Query generation failed: {str(e)}")

        # Display Chat History & Telemetry
        if st.session_state.chat_history:
            for item in reversed(st.session_state.chat_history):
                with st.chat_message("user"):
                    st.write(item["question"])
                with st.chat_message("assistant"):
                    st.write(item["answer"])

                    # Performance telemetry pills
                    t = item["telemetry"]
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("Vector Search", f"{t.latencies.vector_search_ms} ms")
                    col_m2.metric("LLM Latency", f"{t.latencies.llm_generation_ms} ms")
                    col_m3.metric("Total Tokens", f"{t.tokens.total_tokens}")
                    col_m4.metric("Est. Cost", f"${t.cost.total_cost_usd:.6f}")

                    # Source Citations
                    if item.get("sources"):
                        with st.expander("Retrieved Source Citations", expanded=False):
                            for idx, (chunk, score) in enumerate(item["sources"]):
                                st.markdown(
                                    f"**Excerpt {idx+1}** (Page {chunk.page_number}, Score: {score:.4f}):\n"
                                    f"> {chunk.text}"
                                )
                st.divider()
