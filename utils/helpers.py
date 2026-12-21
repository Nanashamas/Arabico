"""
ArabicDoc Intelligence - General Utility Helpers
================================================
Common date formatting, hashing, and diagnostic utilities.
"""

import hashlib
from datetime import datetime
from typing import Optional


def compute_sha256(data: bytes) -> str:
    """Compute SHA256 checksum of raw binary data."""
    return hashlib.sha256(data).hexdigest()


def format_timestamp(dt_str: Optional[str]) -> str:
    """Format an ISO timestamp or SQLite date into a friendly readable string."""
    if not dt_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(dt_str)
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(dt_str)


def format_similarity_percentage(score: float) -> str:
    """
    Format a cosine similarity float [-1.0, 1.0] as a percentage level [0%, 100%].
    Clearly represents similarity level, NOT probability.
    """
    # Clip negative similarities to 0 for clear user understanding
    clamped = max(0.0, min(1.0, score))
    return f"{clamped * 100:.1f}%"
