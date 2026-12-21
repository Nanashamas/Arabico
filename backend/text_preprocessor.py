"""
ArabicDoc Intelligence - Text Preprocessing Pipeline
====================================================
Prepares extracted and OCR-generated Arabic text for indexing, chunking,
and semantic embedding while preserving raw text for display.
"""

from typing import Dict, Any, List
from utils.arabic_utils import (
    clean_arabic_text,
    remove_diacritics,
    remove_tatweel,
    normalize_arabic_letters,
    count_arabic_characters
)


class ArabicTextPreprocessor:
    """Configurable Arabic text cleaner for search and embeddings."""

    def __init__(
        self,
        strip_diacritics: bool = True,
        strip_tatweel: bool = True,
        normalize_letters_for_search: bool = True,
        normalize_unicode: bool = True
    ):
        self.strip_diacritics = strip_diacritics
        self.strip_tatweel = strip_tatweel
        self.normalize_letters_for_search = normalize_letters_for_search
        self.normalize_unicode = normalize_unicode

    def normalize_arabic(self, raw_text: str) -> str:
        """Standard Arabic normalization (removes diacritics, tatweel, and normalizes letters)."""
        return self.preprocess_for_exact_search(raw_text)

    def preprocess_for_embedding(self, raw_text: str) -> str:
        """
        Normalize Arabic text for dense Transformer embeddings (MiniLM-L12).

        Design rationale:
        - Diacritics (tashkeel) and elongation (tatweel) are removed to reduce subword
          fragmentation and OCR noise.
        - Orthographic letter distinctions (e.g., Alef hamza variants أ/إ/آ and Ta Marbuta ة)
          are intentionally preserved (normalize_letters=False) because pretrained multilingual
          Transformers leverage natural Arabic orthography for semantic disambiguation.
        """
        return clean_arabic_text(
            raw_text,
            strip_diacritics=self.strip_diacritics,
            strip_tatweel=self.strip_tatweel,
            normalize_letters=False,  # Keep subtle letter distinctions for pretrained embeddings
            normalize_unicode=self.normalize_unicode
        )

    def preprocess_for_exact_search(self, raw_text: str) -> str:
        """
        Normalize Arabic text for lexical/exact search matching.

        Design rationale:
        - Strips diacritics and tatweel, applies Unicode NFKC normalization, and unifies
          common Arabic spelling variants (أ/إ/آ -> ا, ة -> ه, ى -> ي) so orthographic
          differences (e.g., 'احمد' vs 'أحمد') do not cause false negatives in keyword search.
        """
        return clean_arabic_text(
            raw_text,
            strip_diacritics=True,
            strip_tatweel=True,
            normalize_letters=self.normalize_letters_for_search,
            normalize_unicode=True
        )

    def process_page_text(self, page_raw_text: str) -> Dict[str, Any]:
        """Process page-level text, computing character counts and variants."""
        clean_emb = self.preprocess_for_embedding(page_raw_text)
        clean_srch = self.preprocess_for_exact_search(page_raw_text)
        arabic_chars = count_arabic_characters(page_raw_text)

        return {
            "raw_text": page_raw_text,
            "embedding_text": clean_emb,
            "search_text": clean_srch,
            "arabic_char_count": arabic_chars,
            "total_char_count": len(page_raw_text)
        }
