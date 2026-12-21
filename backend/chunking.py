"""
ArabicDoc Intelligence - Arabic Text Chunking Engine
===================================================
Splits multi-page Arabic text into semantic passages with overlapping windows
while strictly preserving page associations and raw text fidelity.
"""

import re
import logging
from typing import List, Dict, Any
from database.models import DocumentChunk
from backend.text_preprocessor import ArabicTextPreprocessor
from config.settings import CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS, MIN_CHUNK_WORDS

logger = logging.getLogger(__name__)

# Arabic sentence delimiter regex: full stop, question mark, exclamation, semicolon, or double newline
SENTENCE_SPLIT_REGEX = re.compile(r"([.؟!؛\n]+)")


class ArabicChunker:
    """
    Splits Arabic document pages into overlapping semantic passages.
    Preserves page numbers and produces dual representations:
    - raw_text: Original text for display & exact match highlighting
    - clean_text: Normalized text for embeddings & semantic comparison
    """

    def __init__(
        self,
        chunk_size_words: int = CHUNK_SIZE_WORDS,
        chunk_overlap_words: int = CHUNK_OVERLAP_WORDS,
        min_chunk_words: int = MIN_CHUNK_WORDS,
        preprocessor: ArabicTextPreprocessor = None
    ):
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.min_chunk_words = min_chunk_words
        self.preprocessor = preprocessor or ArabicTextPreprocessor()

    def chunk_document_pages(
        self,
        pages_data: List[Dict[str, Any]],
        document_id: int = 0
    ) -> List[DocumentChunk]:
        """
        Chunk text page-by-page to guarantee exact page provenance for every chunk.
        """
        all_chunks: List[DocumentChunk] = []
        global_chunk_idx = 0

        for page_info in pages_data:
            page_num = page_info["page_number"]
            page_raw_text = page_info.get("text", "").strip()

            if not page_raw_text:
                continue

            # Split into sentence-like segments
            segments = self._split_into_sentences(page_raw_text)
            page_chunks = self._create_overlapping_chunks(
                segments=segments,
                page_number=page_num,
                document_id=document_id,
                start_index=global_chunk_idx
            )

            all_chunks.extend(page_chunks)
            global_chunk_idx += len(page_chunks)

        logger.info(f"Chunked document {document_id} into {len(all_chunks)} chunks across {len(pages_data)} pages.")
        return all_chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split Arabic text into coherent sentence segments."""
        raw_parts = SENTENCE_SPLIT_REGEX.split(text)
        sentences = []
        current = ""

        for part in raw_parts:
            current += part
            if SENTENCE_SPLIT_REGEX.search(part):
                if current.strip():
                    sentences.append(current.strip())
                current = ""

        if current.strip():
            sentences.append(current.strip())

        # If sentence splitting produced nothing (e.g. no punctuation), fallback to line splits
        if not sentences:
            sentences = [line.strip() for line in text.split("\n") if line.strip()]

        return sentences or [text.strip()]

    def _create_overlapping_chunks(
        self,
        segments: List[str],
        page_number: int,
        document_id: int,
        start_index: int
    ) -> List[DocumentChunk]:
        """
        Pack sentence segments into sliding-window chunks of ~chunk_size_words (default 150 words,
        ~400-600 Arabic chars) with chunk_overlap_words (default 35 words, ~23% overlap).

        Why sliding-window overlap:
        - Keeps each passage well within MiniLM-L12's subword sequence window so embeddings
          remain focused on a single coherent topic.
        - Overlapping boundary tokens prevent concepts split across chunk edges from losing
          contextual meaning during dense retrieval.
        - Short trailing fragments (< min_chunk_words=15) are merged into the preceding chunk
          on the same page to avoid noisy, low-context micro-chunks.
        """
        chunks: List[DocumentChunk] = []
        current_words: List[str] = []
        chunk_idx = start_index

        for segment in segments:
            seg_words = segment.split()
            if not seg_words:
                continue

            current_words.extend(seg_words)

            if len(current_words) >= self.chunk_size_words:
                raw_chunk = " ".join(current_words)
                clean_chunk = self.preprocessor.preprocess_for_embedding(raw_chunk)

                chunks.append(DocumentChunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=chunk_idx,
                    raw_text=raw_chunk,
                    clean_text=clean_chunk,
                    word_count=len(current_words),
                    char_count=len(raw_chunk),
                    embedding_index=chunk_idx
                ))
                chunk_idx += 1

                # Retain overlap words for the next sliding window
                overlap_count = min(self.chunk_overlap_words, len(current_words) // 2)
                current_words = current_words[-overlap_count:] if overlap_count > 0 else []

        # Residual words from the end of the page
        if current_words:
            if len(current_words) < self.min_chunk_words and chunks:
                # Merge small residue into previous chunk
                prev = chunks[-1]
                additional_text = " " + " ".join(current_words)
                prev.raw_text += additional_text
                prev.clean_text = self.preprocessor.preprocess_for_embedding(prev.raw_text)
                prev.word_count += len(current_words)
                prev.char_count = len(prev.raw_text)
            else:
                raw_chunk = " ".join(current_words)
                clean_chunk = self.preprocessor.preprocess_for_embedding(raw_chunk)
                chunks.append(DocumentChunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=chunk_idx,
                    raw_text=raw_chunk,
                    clean_text=clean_chunk,
                    word_count=len(current_words),
                    char_count=len(raw_chunk),
                    embedding_index=chunk_idx
                ))

        return chunks
