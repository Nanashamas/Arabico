"""
ArabicDoc Intelligence - PDF Processing Engine
==============================================
Uses PyMuPDF (fitz) to extract text, detect scanned pages, render page images,
and invoke Arabic OCR when direct extraction is insufficient.
"""

import io
import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from PIL import Image

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

from backend.ocr_engine import ArabicOCREngine
from utils.arabic_utils import is_scanned_page, clean_arabic_text
from utils.validators import validate_pdf_bytes
from config.settings import OCR_DPI, MIN_PAGE_TEXT_CHARS, MIN_PAGE_ARABIC_RATIO

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Processes PDF documents, extracting text and applying Arabic OCR as needed."""

    def __init__(self, ocr_engine: Optional[ArabicOCREngine] = None):
        self.ocr_engine = ocr_engine or ArabicOCREngine()

    def process_pdf(
        self,
        pdf_source: Any,  # file path (str/Path) or bytes
        filename: str = "document.pdf"
    ) -> Dict[str, Any]:
        """
        Comprehensive PDF ingestion pipeline:
        1. Open PDF document with PyMuPDF.
        2. Per-page text extraction and scanned detection.
        3. Dynamic OCR fallback for scanned pages.
        4. Block-level font metadata for title extraction.
        5. Aggregate document-level extraction method ('direct', 'ocr', 'mixed').
        """
        if fitz is None:
            raise ImportError("PyMuPDF (fitz) is not installed. Please install pymupdf.")

        if isinstance(pdf_source, (str, Path)):
            file_bytes = Path(pdf_source).read_bytes()
        elif isinstance(pdf_source, bytes):
            file_bytes = pdf_source
        else:
            # File-like object (e.g. Streamlit UploadedFile)
            file_bytes = pdf_source.read()

        is_valid, err_msg = validate_pdf_bytes(file_bytes)
        if not is_valid:
            raise ValueError(f"Invalid PDF file '{filename}': {err_msg}")

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as e:
            raise ValueError(f"Could not open PDF '{filename}' (corrupted or encrypted): {e}") from e

        page_count = len(doc)
        pages_data: List[Dict[str, Any]] = []
        direct_count = 0
        ocr_count = 0

        # Page 1 block data for title extraction
        first_page_blocks: List[Dict[str, Any]] = []

        for page_idx in range(page_count):
            page_num = page_idx + 1
            page = doc[page_idx]

            # Step 1: Attempt direct text extraction
            raw_text_direct = page.get_text("text") or ""
            
            # Step 2: Determine if page is scanned/image-based or has corrupt font stream
            is_scanned, reason = is_scanned_page(
                raw_text_direct,
                min_chars=MIN_PAGE_TEXT_CHARS,
                min_arabic_ratio=MIN_PAGE_ARABIC_RATIO
            )
            
            # Clean direct text
            raw_text = clean_arabic_text(raw_text_direct, strip_diacritics=False, auto_fix_bidi=True)
            blocks = page.get_text("blocks") or []

            if page_idx == 0:
                first_page_blocks = self._extract_block_metadata(page)

            extraction_method = "direct"
            page_text = raw_text

            if is_scanned:
                logger.info(f"Page {page_num} detected as scanned or corrupted ({reason}). Applying Arabic OCR...")
                ocr_text = self._ocr_page(page)
                extraction_method = "ocr"
                ocr_count += 1
                if len(ocr_text.strip()) > 0:
                    page_text = ocr_text
                else:
                    # Keep extraction_method='ocr' so scanned pages are never mislabeled as direct text
                    page_text = raw_text
            else:
                direct_count += 1

            pages_data.append({
                "page_number": page_num,
                "text": page_text,
                "extraction_method": extraction_method,
                "is_scanned": is_scanned,
                "char_count": len(page_text),
                "word_count": len(page_text.split())
            })

        # Determine overall document extraction method
        if ocr_count == 0:
            doc_method = "direct"
        elif direct_count == 0:
            doc_method = "ocr"
        else:
            doc_method = "mixed"

        full_text = "\n\n".join(p["text"] for p in pages_data)

        doc.close()

        return {
            "page_count": page_count,
            "file_size_bytes": len(file_bytes),
            "extraction_method": doc_method,
            "has_ocr": ocr_count > 0,
            "ocr_page_count": ocr_count,
            "direct_page_count": direct_count,
            "pages": pages_data,
            "full_text": full_text,
            "first_page_blocks": first_page_blocks,
            "file_bytes": file_bytes
        }

    def _ocr_page(self, page: Any) -> str:
        """Render page as high-DPI image and extract Arabic text with OCR engine."""
        try:
            pix = page.get_pixmap(dpi=OCR_DPI)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return self.ocr_engine.extract_text_from_image(img, lang="ara")
        except Exception as e:
            logger.error(f"Failed to OCR page: {e}")
            return ""

    def _extract_block_metadata(self, page: Any) -> List[Dict[str, Any]]:
        """
        Extract detailed text block metadata including font size and coordinates
        from page 1 for intelligent title identification.
        """
        extracted_blocks = []
        try:
            # "dict" mode provides spans with font name, size, flags, text
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") == 0:  # text block
                    block_text = ""
                    max_font_size = 0.0
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            block_text += span.get("text", "") + " "
                            max_font_size = max(max_font_size, span.get("size", 0.0))
                    
                    clean = block_text.strip()
                    if clean:
                        extracted_blocks.append({
                            "text": clean,
                            "font_size": max_font_size,
                            "bbox": block.get("bbox", [0, 0, 0, 0])
                        })
        except Exception as e:
            logger.warning(f"Failed to extract block dict: {e}")

        return extracted_blocks

    def get_page_count(self, pdf_path: str) -> int:
        """Return total page count of a PDF file."""
        if fitz is None:
            return 1
        try:
            doc = fitz.open(pdf_path)
            count = len(doc)
            doc.close()
            return count
        except Exception as e:
            logger.error(f"Error getting page count: {e}")
            return 1

    def render_page_image(self, pdf_path: str, page_number: int, dpi: int = 150) -> Optional[bytes]:
        """Render a specific page to PNG bytes for embedded viewer display."""
        if fitz is None:
            return None
        try:
            doc = fitz.open(pdf_path)
            if 1 <= page_number <= len(doc):
                page = doc[page_number - 1]
                pix = page.get_pixmap(dpi=dpi)
                png_bytes = pix.tobytes("png")
                doc.close()
                return png_bytes
            doc.close()
        except Exception as e:
            logger.error(f"Error rendering page image: {e}")
        return None
