"""
ArabicDoc Intelligence - Database Entity Models
===============================================
Dataclasses representing Document, DocumentPage, and DocumentChunk domain objects.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List
import numpy as np


@dataclass
class User:
    """Represents a registered application user account."""
    id: Optional[int] = None
    full_name: str = ""
    email: str = ""
    password_hash: str = ""
    created_at: Optional[str] = None


@dataclass
class DocumentPage:
    """Represents a single extracted or OCR'd page of a PDF document."""
    id: Optional[int] = None
    document_id: Optional[int] = None
    page_number: int = 1
    original_text: str = ""
    normalized_text: str = ""
    extraction_method: str = "direct"  # 'direct', 'ocr'
    created_at: Optional[str] = None

    @property
    def word_count(self) -> int:
        return len(self.original_text.split())

    @property
    def char_count(self) -> int:
        return len(self.original_text)


@dataclass
class DocumentChunk:
    """Represents a semantic passage chunk with page provenance and optional embedding vector."""
    id: Optional[int] = None
    document_id: Optional[int] = None
    page_number: int = 1
    chunk_index: int = 0
    raw_text: str = ""
    clean_text: str = ""
    word_count: int = 0
    char_count: int = 0
    embedding_index: int = -1
    embedding: Optional[bytes] = None  # Serialized float32 NumPy array
    created_at: Optional[str] = None

    @property
    def embedding_vector(self) -> Optional[np.ndarray]:
        """Convert stored BLOB bytes back into a 1D float32 NumPy array."""
        if self.embedding:
            try:
                return np.frombuffer(self.embedding, dtype=np.float32)
            except Exception:
                return None
        return None

    def set_embedding_vector(self, vec: np.ndarray) -> None:
        """Serialize a 1D float32 NumPy array to bytes for BLOB storage."""
        if vec is not None:
            self.embedding = vec.astype(np.float32).tobytes()
        else:
            self.embedding = None


@dataclass
class Document:
    """Represents an ingested Arabic PDF document and its metadata."""
    id: Optional[int] = None
    original_filename: str = ""
    extracted_title: str = ""
    confirmed_title: Optional[str] = None
    final_filename: str = ""
    file_path: str = ""
    page_count: int = 0
    file_size_bytes: int = 0
    extraction_method: str = "direct"  # 'direct', 'ocr', 'mixed'
    processing_status: str = "completed"
    has_ocr: bool = False
    ocr_page_count: int = 0
    full_text: str = ""
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    pages: List[DocumentPage] = field(default_factory=list)
    chunks: List[DocumentChunk] = field(default_factory=list)

    @property
    def display_title(self) -> str:
        """User-friendly title prioritizing confirmed title over extracted title."""
        if self.confirmed_title and self.confirmed_title.strip():
            return self.confirmed_title.strip()
        if self.extracted_title and self.extracted_title.strip():
            return self.extracted_title.strip()
        return self.original_filename

    @property
    def file_size_display(self) -> str:
        """Format file size in KB or MB for human readability."""
        size_kb = self.file_size_bytes / 1024.0
        if size_kb < 1024:
            return f"{size_kb:.1f} KB"
        return f"{size_kb / 1024.0:.2f} MB"
