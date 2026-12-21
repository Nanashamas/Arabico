"""
ArabicDoc Intelligence - Automatic Arabic Title Extractor
=========================================================
Extracts the actual document title written inside the PDF using font hierarchy
analysis, header filtering, and multi-stage linguistic heuristics.
Provides candidate rankings for user-in-the-loop title confirmation.
"""

import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from utils.arabic_utils import (
    clean_arabic_text,
    count_arabic_characters,
    arabic_character_ratio,
    remove_diacritics
)

logger = logging.getLogger(__name__)

# Boilerplate patterns to exclude from title candidates
EXCLUDE_PATTERNS = [
    r"^بسم\s+الله\s+الرحمن\s+الرحيم",
    r"^الحمد\s+لله",
    r"^جمهورية\s+",
    r"^المملكة\s+العربية\s+",
    r"^دولة\s+",
    r"^وزارة\s+",
    r"^جامعة\s+",
    r"^كلية\s+",
    r"^قسم\s+",
    r"^عمادة\s+",
    r"^معهد\s+",
    r"^التاريخ\s*:",
    r"^الرقم\s*:",
    r"^الموضوع\s*:",
    r"^صفحة\s+\d+",
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
    r"^www\.",
    r"^http",
]
EXCLUDE_REGEXES = [re.compile(p, re.IGNORECASE) for p in EXCLUDE_PATTERNS]


class ArabicTitleExtractor:
    """Identifies the internal document title from PDF text blocks or OCR."""

    def __init__(self, min_words: int = 2, max_words: int = 15):
        self.min_words = min_words
        self.max_words = max_words

    def extract_title(
        self,
        first_page_blocks: List[Dict[str, Any]],
        first_page_text: str,
        original_filename: str = "document.pdf"
    ) -> Tuple[str, float, str]:
        """
        Multi-tier title extraction pipeline:
        1. Font Size Analysis (PyMuPDF block metadata)
        2. First prominent Arabic line on page 1 (OCR / plain text)
        3. Fallback to sanitized original filename stem

        Returns:
            (extracted_title, confidence_score, method_name)
        """
        # Strategy 1: Font Size Analysis
        if first_page_blocks:
            title, conf = self._extract_from_font_blocks(first_page_blocks)
            if title and conf >= 0.70:
                logger.info(f"Title extracted via Font Hierarchy: '{title}' (conf: {conf:.2f})")
                return title, conf, "Font Hierarchy (Page 1)"

        # Strategy 2: First Prominent Non-Boilerplate Line on Page 1
        if first_page_text:
            title, conf = self._extract_from_prominent_lines(first_page_text)
            if title and conf >= 0.50:
                logger.info(f"Title extracted via Text Position Heuristics: '{title}' (conf: {conf:.2f})")
                return title, conf, "Positional Heuristic (Page 1)"

        # Strategy 3: Fallback to original filename
        fallback_title = self._clean_filename_fallback(original_filename)
        logger.info(f"Title extraction fallback to filename: '{fallback_title}'")
        return fallback_title, 0.30, "Filename Fallback"

    def get_title_candidates(
        self,
        first_page_blocks: List[Dict[str, Any]],
        first_page_text: str,
        original_filename: str = "document.pdf",
        limit: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Return a ranked list of candidate titles for user confirmation in Stage 1.
        Includes candidate string, confidence score, and detection source.
        """
        candidates: List[Dict[str, Any]] = []
        seen = set()

        # 1. Primary extraction
        top_title, top_conf, top_method = self.extract_title(
            first_page_blocks=first_page_blocks,
            first_page_text=first_page_text,
            original_filename=original_filename
        )
        if top_title:
            candidates.append({
                "title": top_title,
                "confidence": top_conf,
                "source": top_method,
                "is_primary": True
            })
            seen.add(top_title)

        # 2. Font blocks
        if first_page_blocks:
            sorted_blocks = sorted(first_page_blocks, key=lambda b: b.get("font_size", 0.0), reverse=True)
            for block in sorted_blocks:
                raw_text = block.get("text", "")
                font_size = block.get("font_size", 12.0)
                conf = 0.80 if font_size > 14.0 else 0.65

                # Prefer the full joined block text first so wrapped multi-line titles stay intact
                joined_clean = clean_arabic_text(re.sub(r"\s+", " ", raw_text))
                if joined_clean and joined_clean not in seen and self._is_valid_title_candidate(joined_clean):
                    candidates.append({
                        "title": joined_clean,
                        "confidence": conf,
                        "source": f"Font Block ({font_size:.1f}pt)",
                        "is_primary": False
                    })
                    seen.add(joined_clean)
                    if len(candidates) >= limit:
                        break
                    continue

                lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
                for line in lines:
                    clean_line = clean_arabic_text(line)
                    if clean_line and clean_line not in seen and self._is_valid_title_candidate(clean_line):
                        candidates.append({
                            "title": clean_line,
                            "confidence": conf,
                            "source": f"Font Block ({font_size:.1f}pt)",
                            "is_primary": False
                        })
                        seen.add(clean_line)
                        if len(candidates) >= limit:
                            break
                if len(candidates) >= limit:
                    break

        # 3. Prominent lines on page 1
        if len(candidates) < limit and first_page_text:
            lines = [l.strip() for l in first_page_text.split("\n") if l.strip()]
            for line in lines[:8]:
                clean_line = clean_arabic_text(line)
                if clean_line and clean_line not in seen and self._is_valid_title_candidate(clean_line):
                    candidates.append({
                        "title": clean_line,
                        "confidence": 0.55,
                        "source": "Page Line",
                        "is_primary": False
                    })
                    seen.add(clean_line)
                    if len(candidates) >= limit:
                        break

        # 4. Fallback filename
        fallback = self._clean_filename_fallback(original_filename)
        if fallback not in seen:
            candidates.append({
                "title": fallback,
                "confidence": 0.30,
                "source": "Filename Stem",
                "is_primary": False
            })

        return candidates[:limit]

    def _is_boilerplate(self, line: str) -> bool:
        """Check if line is institutional header, Bismillah, or metadata label."""
        clean = remove_diacritics(line).strip()
        for regex in EXCLUDE_REGEXES:
            if regex.search(clean):
                return True
        return False

    def _is_valid_title_candidate(self, text: str) -> bool:
        """Validate candidate length, word count, and Arabic density."""
        clean = clean_arabic_text(text)
        words = clean.split()
        if len(words) < self.min_words or len(words) > self.max_words:
            return False

        if count_arabic_characters(clean) < 6:
            return False

        if self._is_boilerplate(clean):
            return False

        return True

    def _extract_from_font_blocks(
        self,
        blocks: List[Dict[str, Any]]
    ) -> Tuple[Optional[str], float]:
        """
        Identify title by sorting text blocks by maximum font size.
        Automatically merges vertically adjacent same-size largest-font heading blocks
        so multi-line wrapped titles (split across 2 PyMuPDF blocks) are preserved intact.
        """
        sorted_blocks = sorted(blocks, key=lambda b: b.get("font_size", 0.0), reverse=True)
        if not sorted_blocks:
            return None, 0.0

        # Attempt to merge adjacent largest-font blocks at top of page (wrapped title lines)
        max_fs = float(sorted_blocks[0].get("font_size", 0.0))
        if max_fs > 14.0:
            top_fs_blocks = [
                b for b in blocks
                if abs(float(b.get("font_size", 0.0)) - max_fs) <= 1.0
                and (b.get("bbox", [0, 0, 0, 0])[1] <= 260)
            ]
            if len(top_fs_blocks) >= 2:
                top_fs_blocks.sort(key=lambda b: b.get("bbox", [0, 0, 0, 0])[1])
                merged_parts = [clean_arabic_text(re.sub(r"\s+", " ", b.get("text", ""))) for b in top_fs_blocks]
                merged_title = clean_arabic_text(" ".join(p for p in merged_parts if p))
                if self._is_valid_title_candidate(merged_title):
                    return merged_title, 0.88

        for block in sorted_blocks:
            raw_text = block.get("text", "")
            font_size = block.get("font_size", 12.0)
            confidence = 0.85 if font_size > 14.0 else 0.70

            # First evaluate the complete joined block text so multi-line headings are not truncated
            joined = clean_arabic_text(re.sub(r"\s+", " ", raw_text))
            if self._is_valid_title_candidate(joined):
                return joined, confidence

            # Fallback to line-by-line within the block if the block merged heading + paragraph
            lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
            for line in lines:
                clean_line = clean_arabic_text(line)
                if self._is_valid_title_candidate(clean_line):
                    return clean_line, confidence

        return None, 0.0

    def _extract_from_prominent_lines(
        self,
        page_text: str
    ) -> Tuple[Optional[str], float]:
        """Examine top lines of page text, bypassing headers and greetings."""
        lines = [l.strip() for l in page_text.split("\n") if l.strip()]

        candidate_lines = lines[:10]
        for line in candidate_lines:
            clean = clean_arabic_text(line)
            if self._is_valid_title_candidate(clean):
                return clean, 0.65

        for line in candidate_lines:
            clean = clean_arabic_text(line)
            words = clean.split()
            if len(words) >= 2 and not self._is_boilerplate(clean) and count_arabic_characters(clean) >= 4:
                return " ".join(words[:10]), 0.50

        return None, 0.0

    def _clean_filename_fallback(self, original_filename: str) -> str:
        """Clean original filename to create a readable fallback title."""
        stem = re.sub(r"\.pdf$", "", original_filename, flags=re.IGNORECASE)
        readable = stem.replace("_", " ").replace("-", " ")
        clean = clean_arabic_text(readable)
        return clean or "مستند_غير_معنون"
