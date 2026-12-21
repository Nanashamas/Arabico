"""
ArabicDoc Intelligence - File Management & Renaming Service
===========================================================
Handles physical file persistence (Arabic PDFs and uploaded Arabic images:
PNG, JPG, JPEG, WEBP, BMP, TIFF), Windows filename sanitization, automatic
renaming to extracted internal titles, and collision resolution.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional

from config.settings import PDF_STORAGE_DIR
from utils.validators import (
    sanitize_filename,
    ensure_unique_filename,
    SUPPORTED_DOCUMENT_EXTENSIONS
)

logger = logging.getLogger(__name__)


class FileManager:
    """Manages file storage, renaming, and lifecycle of ingested Arabic PDFs and images."""

    def __init__(self, storage_dir: Path = PDF_STORAGE_DIR):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def sanitize_filename(self, title: str) -> str:
        """Sanitize an Arabic title string for valid Windows file naming."""
        return sanitize_filename(title, max_length=100, fallback="مستند")

    @staticmethod
    def _resolve_extension(original_filename: str) -> str:
        """Preserve supported file extension (.pdf or image extensions); default to .pdf."""
        ext = Path(original_filename or "").suffix.lower()
        if ext in SUPPORTED_DOCUMENT_EXTENSIONS:
            return ext
        return ".pdf"

    def preview_safe_filename(self, extracted_title: str, original_filename: str = "document.pdf") -> str:
        """Return the sanitized proposed filename (preserving .pdf or image extension) before saving."""
        safe_title = sanitize_filename(extracted_title, max_length=100, fallback="مستند")
        ext = self._resolve_extension(original_filename)
        return f"{safe_title}{ext}"

    def save_and_rename_pdf(
        self,
        file_bytes: bytes,
        extracted_title: str,
        original_filename: str
    ) -> Tuple[str, Path]:
        """
        Rename stored PDF or image document using its extracted internal title:
        1. Sanitize the extracted title to create a valid Windows filename.
        2. Preserve the original extension (.pdf, .png, .jpg, .jpeg, .webp, .bmp, .tiff).
        3. Resolve collisions safely (e.g., 'title (1).png').
        4. Write bytes to storage.

        Returns:
            (final_filename, absolute_file_path)
        """
        candidate_filename = self.preview_safe_filename(extracted_title, original_filename)
        final_filename = ensure_unique_filename(self.storage_dir, candidate_filename)
        final_path = self.storage_dir / final_filename

        final_path.write_bytes(file_bytes)
        logger.info(f"Stored and renamed: '{original_filename}' -> '{final_filename}' at {final_path}")

        return final_filename, final_path

    # Alias for clarity when handling both PDFs and images
    save_and_rename_document = save_and_rename_pdf

    def delete_pdf(self, final_filename: str) -> bool:
        """Safely delete stored PDF or image file from disk."""
        target = self.storage_dir / final_filename
        if target.exists() and target.is_file():
            try:
                target.unlink()
                logger.info(f"Deleted physical file: {target}")
                return True
            except Exception as e:
                logger.error(f"Failed to delete file {target}: {e}")
                return False
        return False

    def get_pdf_bytes(self, final_filename: str) -> Optional[bytes]:
        """Read stored document binary data for downloads or viewer."""
        target = self.storage_dir / final_filename
        if target.exists() and target.is_file():
            return target.read_bytes()
        return None
