import pytest
from core.document_processor import DocumentProcessor, DocumentChunk, ProcessedDocument


def test_chunking_logic():
    processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    sample_text = (
        "DocRAG is an enterprise-grade document intelligence pipeline. "
        "It splits long PDFs into semantic chunks, indexes them into a persistent vector store, "
        "and retrieves the most relevant context to ground LLM completions."
    )
    chunks = processor.text_splitter.split_text(sample_text)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 150  # within reasonable bound with separators


def test_document_chunk_model():
    chunk = DocumentChunk(
        doc_id="doc_123",
        source_filename="sample.pdf",
        page_number=1,
        text="This is a test chunk."
    )
    assert chunk.doc_id == "doc_123"
    assert chunk.source_filename == "sample.pdf"
    assert chunk.page_number == 1
    assert chunk.text == "This is a test chunk."
    assert chunk.chunk_id is not None


def test_pdf_extraction_and_empty_guard():
    import io
    from pypdf import PdfWriter

    writer = PdfWriter()
    # Add a blank page (simulating empty/scanned page without text stream)
    writer.add_blank_page(width=100, height=100)
    
    stream = io.BytesIO()
    writer.write(stream)
    stream.seek(0)

    processor = DocumentProcessor()
    processed = processor.process_pdf(stream.getvalue(), filename="empty_scanned.pdf")
    assert processed.total_pages == 1
    assert processed.extracted_characters == 0
    assert processed.has_scanned_pages is True
    assert processed.warning is not None

