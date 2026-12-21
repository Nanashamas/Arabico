"""
ArabicDoc Intelligence - Input & File Validators
================================================
Validates uploaded files, security boundaries, and Windows-safe filename sanitization.
"""

import re
import os
from pathlib import Path
from typing import Tuple

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf"} | SUPPORTED_IMAGE_EXTENSIONS

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".pdf": "application/pdf",
}


def is_image_file(filename: str) -> bool:
    """Return True if filename has a supported uploaded image extension."""
    return Path(filename or "").suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def get_file_mime_type(filename: str) -> str:
    """Return the HTTP MIME type for a PDF or supported image file."""
    return IMAGE_MIME_TYPES.get(Path(filename or "").suffix.lower(), "application/octet-stream")


# Windows reserved characters for filenames: < > : " / \ | ? *
WINDOWS_FORBIDDEN_CHARS_REGEX = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4",
    "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2",
    "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"
}


def sanitize_filename(name: str, max_length: int = 120, fallback: str = "document") -> str:
    """
    Sanitize an extracted title or string into a valid, safe Windows filename.
    Preserves Arabic characters while removing forbidden OS symbols.
    """
    if not name or not name.strip():
        name = fallback

    # Remove Windows forbidden characters
    clean = WINDOWS_FORBIDDEN_CHARS_REGEX.sub("_", name)

    # Normalize whitespace to single space or underscores
    clean = re.sub(r"\s+", " ", clean).strip()

    # Avoid trailing dots or spaces which Windows forbids
    clean = clean.strip(". ")

    # Check if empty after cleaning
    if not clean:
        clean = fallback

    # Check Windows reserved device names
    base_upper = clean.upper().split(".")[0]
    if base_upper in WINDOWS_RESERVED_NAMES:
        clean = f"_{clean}"

    # Truncate length if needed
    if len(clean) > max_length:
        clean = clean[:max_length].strip(". ")

    return clean


def ensure_unique_filename(target_dir: Path, base_filename: str) -> str:
    """
    Ensure the filename does not overwrite an existing file in target_dir.
    Safely handles duplicate titles by appending '_2', '_3', ... before the extension
    so no uploaded document is ever overwritten or lost.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(base_filename).stem
    suffix = Path(base_filename).suffix or ".pdf"
    candidate = f"{stem}{suffix}"
    counter = 2

    while (target_dir / candidate).exists():
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1

    return candidate


def validate_pdf_bytes(file_bytes: bytes, max_size_mb: int = 50) -> Tuple[bool, str]:
    """
    Validate that file bytes represent a genuine PDF within size constraints.
    """
    if not file_bytes:
        return False, "File is empty (0 bytes)."

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return False, f"File exceeds maximum allowed size ({size_mb:.1f} MB > {max_size_mb} MB)."

    # Validate PDF magic header
    if not file_bytes.startswith(b"%PDF-"):
        return False, "Invalid file format: missing %PDF- header magic signature."

    return True, "Valid PDF file."


def validate_image_bytes(file_bytes: bytes, filename: str = "", max_size_mb: int = 50) -> Tuple[bool, str]:
    """
    Validate that file bytes represent a genuine, readable image within size constraints.
    Supports PNG, JPG, JPEG, WEBP, BMP, TIFF.
    """
    if not file_bytes:
        return False, "Image file is empty (0 bytes)."

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return False, f"Image exceeds maximum allowed size ({size_mb:.1f} MB > {max_size_mb} MB)."

    if filename and not is_image_file(filename):
        return False, f"Unsupported image format: '{Path(filename).suffix}'. Supported: PNG, JPG, JPEG, WEBP, BMP, TIFF."

    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        return True, "Valid image file."
    except Exception as e:
        return False, f"Could not read image file (corrupted or unsupported format): {e}"
