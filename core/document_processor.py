import io
import uuid
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunk(BaseModel):
    """Represents a discrete chunk of text extracted from a document."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    source_filename: str
    page_number: int
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProcessedDocument(BaseModel):
    """Container for the output of document extraction and chunking."""
    doc_id: str
    filename: str
    total_pages: int
    extracted_characters: int
    chunks: List[DocumentChunk]
    has_scanned_pages: bool = False
    warning: Optional[str] = None


class DocumentProcessor:
    """Handles PDF ingestion, safe text extraction, and recursive chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len
        )

    def extract_text_by_pages(self, pdf_file: Union[bytes, io.BytesIO, str]) -> Dict[int, str]:
        """
        Safely extract text page-by-page from a PDF stream or file path.
        Guards against None returns on scanned or image-only pages.
        """
        if isinstance(pdf_file, bytes):
            stream = io.BytesIO(pdf_file)
        elif isinstance(pdf_file, str):
            stream = open(pdf_file, "rb")
        else:
            stream = pdf_file

        reader = PdfReader(stream)
        pages_text: Dict[int, str] = {}

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            try:
                raw_text = page.extract_text()
                if raw_text is not None and raw_text.strip():
                    pages_text[page_num] = raw_text.strip()
                else:
                    pages_text[page_num] = ""
            except Exception:
                # Catch any unexpected extraction parser errors on corrupt/non-standard pages
                pages_text[page_num] = ""

        return pages_text

    def process_pdf(
        self,
        pdf_file: Union[bytes, io.BytesIO, str],
        filename: str,
        doc_id: Optional[str] = None
    ) -> ProcessedDocument:
        """
        Full ingestion pipeline: extracts pages, detects empty/scanned pages,
        splits text into overlapping chunks, and attaches metadata.
        """
        document_id = doc_id or str(uuid.uuid4())
        pages_text = self.extract_text_by_pages(pdf_file)
        total_pages = len(pages_text)

        chunks: List[DocumentChunk] = []
        total_chars = 0
        empty_pages = 0

        for page_num, text in pages_text.items():
            if not text:
                empty_pages += 1
                continue

            total_chars += len(text)
            page_chunks = self.text_splitter.split_text(text)

            for c_idx, chunk_text in enumerate(page_chunks):
                chunk = DocumentChunk(
                    doc_id=document_id,
                    source_filename=filename,
                    page_number=page_num,
                    text=chunk_text,
                    metadata={
                        "chunk_index": c_idx,
                        "doc_id": document_id,
                        "filename": filename,
                        "page_number": page_num,
                        "total_pages": total_pages,
                        "char_length": len(chunk_text)
                    }
                )
                chunks.append(chunk)

        has_scanned = empty_pages > 0
        warning = None
        if empty_pages == total_pages and total_pages > 0:
            warning = "All pages appear to be scanned images or empty without extractable text."
        elif empty_pages > 0:
            warning = f"{empty_pages} out of {total_pages} pages contained no extractable text."

        return ProcessedDocument(
            doc_id=document_id,
            filename=filename,
            total_pages=total_pages,
            extracted_characters=total_chars,
            chunks=chunks,
            has_scanned_pages=has_scanned,
            warning=warning
        )
