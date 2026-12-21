"""
ArabicDoc Intelligence - Document Orchestration Service
========================================================
Coordinates the end-to-end two-stage processing pipeline:
Stage 1: PDF Extraction -> OCR -> Title Discovery & Candidate Ranking (Pre-save preview)
Stage 2: User Title Confirmation -> Physical File Renaming -> Storage -> Pages Table ->
         Chunking -> Dense Embeddings (BLOB + .npy) -> DB Registration.
"""

import io
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from PIL import Image

from database.db_manager import DatabaseManager
from database.models import Document, DocumentChunk, DocumentPage
from backend.pdf_processor import PDFProcessor
from backend.ocr_engine import ArabicOCREngine
from backend.title_extractor import ArabicTitleExtractor
from backend.file_manager import FileManager
from backend.chunking import ArabicChunker
from backend.embedding_engine import EmbeddingEngine
from backend.text_preprocessor import ArabicTextPreprocessor
from utils.validators import is_image_file, validate_image_bytes

logger = logging.getLogger(__name__)


class DocumentService:
    """High-level service coordinating Arabic document lifecycle and pipelines."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
        ocr_engine: Optional[ArabicOCREngine] = None,
        file_manager: Optional[FileManager] = None
    ):
        self.db = db_manager or DatabaseManager()
        self.ocr = ocr_engine or ArabicOCREngine()
        self.pdf_proc = PDFProcessor(ocr_engine=self.ocr)
        self.title_ext = ArabicTitleExtractor()
        self.file_mgr = file_manager or FileManager()
        self.preproc = ArabicTextPreprocessor()
        self.chunker = ArabicChunker(preprocessor=self.preproc)
        self.embedder = embedding_engine or EmbeddingEngine()

    def _process_uploaded_image(self, file_source: Any, filename: str) -> Dict[str, Any]:
        """
        Preprocess and run Arabic OCR on an uploaded image (PNG, JPG, JPEG, WEBP, BMP, TIFF).
        Supports multi-frame TIFFs, preserves clean RTL reading order & line breaks, and
        validates that readable Arabic/document text was actually extracted.
        """
        if isinstance(file_source, (str, Path)):
            file_bytes = Path(file_source).read_bytes()
        elif isinstance(file_source, bytes):
            file_bytes = file_source
        elif hasattr(file_source, "read"):
            file_bytes = file_source.read()
        else:
            raise ValueError("Unsupported image source type.")

        is_valid, err_msg = validate_image_bytes(file_bytes, filename=filename)
        if not is_valid:
            raise ValueError(err_msg)

        if not self.ocr.is_configured:
            raise RuntimeError(
                "Arabic OCR engine is not configured. Please ensure Tesseract with Arabic ('ara') language data is installed."
            )

        pages_data: List[Dict[str, Any]] = []
        with Image.open(io.BytesIO(file_bytes)) as img:
            frame_count = max(1, int(getattr(img, "n_frames", 1)))
            for frame_idx in range(frame_count):
                if frame_count > 1:
                    img.seek(frame_idx)
                frame_copy = img.copy()
                extracted_text = self.ocr.extract_text_from_image(
                    frame_copy,
                    lang="ara",
                    enhance=True,
                    is_uploaded_image=True
                )
                pages_data.append({
                    "page_number": frame_idx + 1,
                    "text": extracted_text,
                    "extraction_method": "ocr",
                    "is_scanned": True,
                    "char_count": len(extracted_text),
                    "word_count": len(extracted_text.split())
                })

        full_text = "\n\n".join(p["text"] for p in pages_data if p["text"].strip()).strip()
        if not self.ocr.has_readable_text(full_text):
            raise ValueError(
                "No readable Arabic text was detected in this image. "
                "Please upload a clearer, well-lit image containing Arabic text."
            )

        return {
            "page_count": len(pages_data),
            "file_size_bytes": len(file_bytes),
            "extraction_method": "ocr",
            "has_ocr": True,
            "ocr_page_count": len(pages_data),
            "direct_page_count": 0,
            "pages": pages_data,
            "full_text": full_text,
            "first_page_blocks": [],
            "file_bytes": file_bytes,
            "file_type": "image"
        }

    def stage_1_analyze(
        self,
        file_source: Any,
        filename: str = "document.pdf"
    ) -> Dict[str, Any]:
        """
        Stage 1: Pre-save Analysis and Candidate Title Discovery.
        Handles BOTH Arabic PDFs (direct text + automatic OCR fallback) and uploaded
        Arabic Images (PNG, JPG, JPEG, WEBP, BMP, TIFF -> preprocessing -> Arabic OCR).
        """
        logger.info(f"Stage 1 analysis initiated for '{filename}'...")
        image_mode = is_image_file(filename)

        if image_mode:
            proc_result = self._process_uploaded_image(file_source, filename=filename)
        else:
            proc_result = self.pdf_proc.process_pdf(file_source, filename=filename)

        first_page_text = proc_result["pages"][0]["text"] if proc_result["pages"] else ""
        first_page_blocks = proc_result.get("first_page_blocks", [])

        # If page 1 was OCR'd (scanned PDF or uploaded image), use clean OCR text for title discovery
        is_first_page_ocr = (
            image_mode or
            (proc_result["pages"][0].get("extraction_method") == "ocr" if proc_result["pages"] else False)
        )
        blocks_to_use = [] if is_first_page_ocr else first_page_blocks

        # Extract title candidates using the same title extractor for PDFs and images
        candidates = self.title_ext.get_title_candidates(
            first_page_blocks=blocks_to_use,
            first_page_text=first_page_text,
            original_filename=filename
        )
        primary = candidates[0] if candidates else {
            "title": Path(filename).stem,
            "confidence": 0.30,
            "source": "Filename Fallback"
        }

        # Proposed safe filename preserving original extension (.pdf or image ext)
        proposed_filename = self.file_mgr.preview_safe_filename(primary["title"], filename)

        logger.info(f"Stage 1 complete for '{filename}': Detected '{primary['title']}' ({primary['confidence']:.0%})")

        return {
            "file_bytes": proc_result["file_bytes"],
            "original_filename": filename,
            "file_type": "image" if image_mode else "pdf",
            "extracted_title": primary["title"],
            "title_confidence": primary["confidence"],
            "title_method": primary["source"],
            "title_candidates": candidates,
            "proposed_filename": proposed_filename,
            "page_count": proc_result["page_count"],
            "file_size_bytes": proc_result["file_size_bytes"],
            "extraction_method": proc_result["extraction_method"],
            "has_ocr": proc_result["has_ocr"],
            "ocr_page_count": proc_result["ocr_page_count"],
            "pages": proc_result["pages"],
            "full_text": proc_result["full_text"],
            "status": "analyzed"
        }

    def stage_2_confirm_and_save(
        self,
        analysis_result: Dict[str, Any],
        confirmed_title: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Stage 2: Confirmation, File Renaming, Storage, Pages Table, Chunking, and Embeddings.
        Takes the verified title from user or auto-defaults, renames physical PDF,
        populates documents, pages, and chunks tables, and caches dense vectors.
        """
        original_filename = analysis_result["original_filename"]
        extracted_title = analysis_result["extracted_title"]
        effective_title = (confirmed_title or extracted_title).strip()
        if not effective_title:
            effective_title = extracted_title

        logger.info(f"Stage 2 initiated: Committing '{original_filename}' as '{effective_title}'...")

        # 1. Physically save and rename PDF with confirmed title
        final_filename, final_path = self.file_mgr.save_and_rename_pdf(
            file_bytes=analysis_result["file_bytes"],
            extracted_title=effective_title,
            original_filename=original_filename
        )

        # 2. Insert Document record
        doc = Document(
            original_filename=original_filename,
            extracted_title=extracted_title,
            confirmed_title=effective_title,
            final_filename=final_filename,
            file_path=str(final_path),
            page_count=analysis_result["page_count"],
            file_size_bytes=analysis_result["file_size_bytes"],
            extraction_method=analysis_result["extraction_method"],
            processing_status="completed",
            has_ocr=analysis_result["has_ocr"],
            ocr_page_count=analysis_result["ocr_page_count"],
            full_text=analysis_result["full_text"]
        )
        doc_id = self.db.insert_document(doc)
        doc.id = doc_id

        # 3. Insert Page records into 'pages' table
        pages_to_insert = []
        for p in analysis_result["pages"]:
            page_raw = p.get("text", "")
            page_norm = self.preproc.normalize_arabic(page_raw)
            pages_to_insert.append(DocumentPage(
                document_id=doc_id,
                page_number=p["page_number"],
                original_text=page_raw,
                normalized_text=page_norm,
                extraction_method=p.get("extraction_method", p.get("method", "direct"))
            ))
        if pages_to_insert:
            self.db.insert_pages(pages_to_insert)

        # 4. Chunk text with page provenance (guaranteed >= 1 chunk if text exists)
        chunks = self.chunker.chunk_document_pages(
            pages_data=analysis_result["pages"],
            document_id=doc_id
        )
        if not chunks and (analysis_result.get("full_text") or "").strip():
            raw_fallback = analysis_result["full_text"].strip()
            chunks = [
                DocumentChunk(
                    document_id=doc_id,
                    page_number=1,
                    chunk_index=0,
                    raw_text=raw_fallback,
                    clean_text=self.preproc.preprocess_for_embedding(raw_fallback),
                    word_count=len(raw_fallback.split()),
                    char_count=len(raw_fallback),
                    embedding_index=0
                )
            ]

        # 5. Generate and store embeddings (SQLite BLOB + .npy file)
        embeddings_count = 0
        if chunks:
            chunk_texts = [c.clean_text or c.raw_text for c in chunks]
            embeddings = self.embedder.embed_passages(chunk_texts)

            # Attach serialized float32 BLOB to each chunk
            for idx, c in enumerate(chunks):
                if idx < len(embeddings):
                    c.embedding = self.embedder.vector_to_bytes(embeddings[idx])
                    embeddings_count += 1

            # Batch insert chunks into SQLite
            self.db.insert_chunks(chunks)

            # Persist .npy matrix for high-speed batch linear algebra
            self.embedder.save_document_embeddings(doc_id, embeddings)

        # Verify persisted chunks & embeddings in SQLite immediately after indexing
        stored_chunks = self.db.get_chunks_for_document(doc_id)
        verified_chunks = len(stored_chunks)
        verified_embeddings = sum(1 for c in stored_chunks if c.embedding is not None)

        logger.info(
            f"Successfully stored Doc ID {doc_id} ('{effective_title}'): "
            f"Pages: {len(pages_to_insert)}, Chunks: {verified_chunks}, Embeddings: {verified_embeddings}."
        )

        return {
            "document_id": doc_id,
            "original_filename": original_filename,
            "extracted_title": extracted_title,
            "confirmed_title": effective_title,
            "title_confidence": analysis_result.get("title_confidence", 0.85),
            "title_method": analysis_result.get("title_method", "Direct"),
            "final_filename": final_filename,
            "file_path": str(final_path),
            "page_count": doc.page_count,
            "pages_stored": len(pages_to_insert),
            "extraction_method": doc.extraction_method,
            "has_ocr": doc.has_ocr,
            "ocr_page_count": doc.ocr_page_count,
            "chunks_count": verified_chunks,
            "embeddings_count": verified_embeddings,
            "status": "success"
        }

    def process_and_ingest_document(
        self,
        file_source: Any,
        original_filename: str
    ) -> Dict[str, Any]:
        """
        Unified end-to-end ingestion pipeline (Auto-confirms detected title).
        Preserves backward compatibility for CLI commands, batch scripts, and tests.
        """
        analysis = self.stage_1_analyze(file_source=file_source, filename=original_filename)
        return self.stage_2_confirm_and_save(analysis, confirmed_title=analysis["extracted_title"])

    def delete_document(self, doc_id: int) -> bool:
        """Completely remove a document, physical renamed PDF, pages, chunks, and embeddings."""
        doc = self.db.get_document_by_id(doc_id)
        if not doc:
            return False

        # 1. Delete physical PDF
        self.file_mgr.delete_pdf(doc.final_filename)

        # 2. Delete embedding vectors (.npy)
        self.embedder.delete_document_embeddings(doc_id)

        # 3. Delete database record (cascades to pages and chunks)
        return self.db.delete_document(doc_id)

    def get_document_details(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve document metadata, its pages, and its chunks."""
        doc = self.db.get_document_by_id(doc_id)
        if not doc:
            return None

        pages = self.db.get_pages_for_document(doc_id)
        chunks = self.db.get_chunks_for_document(doc_id)
        return {
            "document": doc,
            "pages": pages,
            "chunks": chunks
        }
