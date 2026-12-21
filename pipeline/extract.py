"""
ArabicDoc Intelligence - Pipeline Extraction Interface
======================================================
Provides clean functional wrappers for PDF processing and text extraction.
"""

from pathlib import Path
from typing import Dict, Any, Union
from backend.pdf_processor import PDFProcessor
from backend.ocr_engine import ArabicOCREngine


def extract_document(
    pdf_path_or_bytes: Union[str, Path, bytes],
    filename: str = "document.pdf",
    ocr_engine: ArabicOCREngine = None
) -> Dict[str, Any]:
    """
    Extracts text from an Arabic PDF document.
    Automatically applies OCR to pages with insufficient text (<30 chars).
    """
    proc = PDFProcessor(ocr_engine=ocr_engine)
    return proc.process_pdf(pdf_path_or_bytes, filename=filename)
