"""
ArabicDoc Intelligence - Arabic NLP & Text Utilities
===================================================
Provides specialized linguistic algorithms for Arabic text normalization,
diacritic removal, tatweel elimination, character classification, ratio calculation,
and HTML match highlighting.
"""

import re
import html
import unicodedata
from typing import List, Tuple

# Unicode Ranges for Arabic
ARABIC_LETTERS_REGEX = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06D5]")
ARABIC_ALL_REGEX = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")

# Arabic Diacritics (Tashkeel / Harakat)
# Fathatan, Dammatan, Kasratan, Fatha, Damma, Kasra, Shadda, Sukun, Superscript Alef
ARABIC_DIACRITICS_REGEX = re.compile(
    r"[\u064B-\u0652\u0670\u06D6-\u06ED]"
)

# Tatweel / Kashida
TATWEEL_CHAR = "\u0640"

# Common Arabic Punctuation
ARABIC_PUNCTUATION = "،؛؟«»‹›—–ـ"


def is_visual_reversed_arabic(text: str) -> bool:
    """
    Detect if Arabic text was extracted in visual (reversed) order rather than logical order.
    In reversed visual Arabic:
    - Words start with Ta Marbuta ('ة') which is grammatically impossible in standard Arabic.
    - Words end with 'لا' (reversed 'ال' definite article).
    - Common prepositions are inverted: 'يف' instead of 'في', 'نم' instead of 'من', etc.
    """
    if not text:
        return False

    words = text.split()
    if not words:
        return False

    reversed_indicators = 0
    logical_indicators = 0

    for w in words:
        # Ta Marbuta at start of word
        if w.startswith("ة") or w.startswith("ـة"):
            reversed_indicators += 2
        # Ta Marbuta at end of word
        if w.endswith("ة") or w.endswith("ـة"):
            logical_indicators += 1

        # Definite article: 'ال' at start is logical, 'لا' at end is reversed
        if w.startswith("ال") or w.startswith("وال") or w.startswith("فال") or w.startswith("بال"):
            logical_indicators += 2
        if w.endswith("لا") or w.endswith("لاو"):
            reversed_indicators += 2

        # Inverted common prepositions
        if w in {"يف", "نم", "يلع", "ىلإ", "نع"}:
            reversed_indicators += 2
        if w in {"في", "من", "على", "إلى", "عن"}:
            logical_indicators += 2

    return reversed_indicators > logical_indicators and reversed_indicators >= 2


def fix_visual_arabic_text(text: str) -> str:
    """
    Convert visual-order reversed Arabic text into proper logical RTL order:
    Reverses each word and lines so characters and words flow in correct logical sequence.
    """
    if not text or not is_visual_reversed_arabic(text):
        return text

    corrected_lines = []
    for line in text.splitlines():
        if not line.strip():
            corrected_lines.append(line)
            continue

        words = line.split()
        if not words:
            corrected_lines.append(line)
            continue

        # In visual order, both letter sequence inside words and word sequence on the line are reversed
        unreversed_words = [w[::-1] for w in reversed(words)]
        corrected_lines.append(" ".join(unreversed_words))

    return "\n".join(corrected_lines)


def remove_diacritics(text: str) -> str:
    """Strip all Arabic short vowels (tashkeel/harakat) and sukun."""
    if not text:
        return ""
    return ARABIC_DIACRITICS_REGEX.sub("", text)


def remove_tatweel(text: str) -> str:
    """Remove Arabic typographic elongation character (kashida/tatweel)."""
    if not text:
        return ""
    return text.replace(TATWEEL_CHAR, "")


def normalize_arabic_letters(
    text: str,
    normalize_alef: bool = True,
    normalize_ya: bool = True,
    normalize_ta_marbuta: bool = True
) -> str:
    """
    Standardize common Arabic orthographic variations for robust search matching:
    - Alef variants (أ, إ, آ, ٱ) -> ا
    - Alef Maksura & Hamza-Ya (ى, ئ) -> ي (when normalize_ya is True)
    - Ta Marbuta (ة) -> ه (when normalize_ta_marbuta is True)
    - Waw-Hamza (ؤ) -> و
    """
    if not text:
        return ""

    if normalize_alef:
        text = re.sub(r"[إأآٱ]", "ا", text)

    if normalize_ya:
        text = text.replace("ى", "ي").replace("ئ", "ي")

    if normalize_ta_marbuta:
        text = text.replace("ة", "ه")

    text = text.replace("ؤ", "و")

    return text


def clean_arabic_text(
    text: str,
    strip_diacritics: bool = True,
    strip_tatweel: bool = True,
    normalize_letters: bool = False,
    normalize_unicode: bool = True,
    auto_fix_bidi: bool = True
) -> str:
    """
    Comprehensive Arabic text cleaning pipeline.
    Maintains semantic integrity while removing noise and resolving visual Bidi ordering.
    """
    if not text:
        return ""

    # Unicode normalization (NFKC decomposes compatibility glyphs to standard Arabic)
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)

    # Automatically detect and fix visually reversed PDF text
    if auto_fix_bidi:
        text = fix_visual_arabic_text(text)

    if strip_diacritics:
        text = remove_diacritics(text)

    if strip_tatweel:
        text = remove_tatweel(text)

    if normalize_letters:
        text = normalize_arabic_letters(text)

    # Strip unprintable control characters (excluding standard whitespace)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)

    # Normalize whitespace: replace multiple spaces, tabs, and non-breaking spaces with a single space
    text = re.sub(r"[\r\t\f\v]+", " ", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def count_arabic_characters(text: str) -> int:
    """Count the total number of standard Arabic alphabetic characters in text."""
    if not text:
        return 0
    return len(ARABIC_LETTERS_REGEX.findall(text))


def arabic_character_ratio(text: str) -> float:
    """
    Calculate the ratio of Arabic characters relative to all non-whitespace characters.
    Useful for determining if text extraction succeeded with genuine Arabic content.
    """
    if not text:
        return 0.0
    non_ws_len = len("".join(text.split()))
    if non_ws_len == 0:
        return 0.0
    arabic_count = count_arabic_characters(text)
    return arabic_count / non_ws_len


def is_scanned_page(
    page_text: str,
    min_chars: int = 40,
    min_arabic_ratio: float = 0.35
) -> Tuple[bool, str]:
    """
    Determine if a PDF page is scanned or image-based using dual criteria:
    1. Usable character count threshold.
    2. Arabic character ratio threshold (guards against garbage glyphs/corrupted encoding).
    3. Unprintable control code detection (guards against corrupt Type 3/CID font encodings).
    
    Returns:
        (is_scanned, reason_explanation)
    """
    if not page_text:
        return True, "Empty text stream (0 characters extracted)"

    # Check for corrupt font encodings or unprintable character spam
    control_char_count = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", page_text))
    if control_char_count > 8:
        return True, f"Corrupted font encoding detected ({control_char_count} control codes). Triggering Arabic OCR."

    clean = clean_arabic_text(page_text, strip_diacritics=True)
    char_count = len(clean.strip())
    arabic_count = count_arabic_characters(clean)

    if char_count < min_chars:
        return True, f"Extracted only {char_count} characters (minimum threshold: {min_chars})"

    ratio = arabic_count / char_count if char_count > 0 else 0.0
    if ratio < min_arabic_ratio:
        return True, f"Low Arabic content ratio: {ratio:.1%} (insufficient Arabic letters: {arabic_count})"

    # Check for fragmented / isolated glyph stream (typical of unmapped font streams)
    words = clean.split()
    if len(words) >= 8:
        short_words = [w for w in words if len(w) <= 2]
        short_ratio = len(short_words) / len(words)
        if short_ratio > 0.50:
            return True, f"Fragmented glyph sequence detected ({short_ratio:.0%} isolated characters). Triggering Arabic OCR."

    return False, f"Usable Arabic text detected: {arabic_count} Arabic characters"


def _arabic_flexible_regex(token: str) -> str:
    """
    Build a diacritic-insensitive and orthography-insensitive regex for an Arabic token:
    - Allows optional tashkeel/tatweel between letters
    - Matches Alef variants [اأإآٱ], Ta Marbuta/Ha [ةه], Ya/Alef Maksura [يىئ], Waw [وؤ]
    """
    diac_opt = r"[\u064B-\u0652\u0670\u0640]*"
    norm_tok = normalize_arabic_letters(remove_tatweel(remove_diacritics(token)))
    parts = []
    for ch in norm_tok:
        if ch == "ا":
            parts.append("[اأإآٱ]")
        elif ch == "ه":
            parts.append("[ةه]")
        elif ch == "ي":
            parts.append("[يىئ]")
        elif ch == "و":
            parts.append("[وؤ]")
        else:
            parts.append(re.escape(ch))
    return diac_opt.join(parts)


def highlight_arabic_matches(
    passage: str,
    query: str,
    highlight_color: str = "#FFE082"
) -> str:
    """
    Highlight occurrences of the query inside an Arabic passage using HTML <mark>.
    Supports diacritic-agnostic, Alef/Ta-Marbuta/Ya-normalized, and definite-article ('ال') matching.
    """
    if not passage or not query:
        return html.escape(passage or "")

    safe_passage = html.escape(passage)

    raw_tokens = [q.strip() for q in re.findall(r"[\u0621-\u064A0-9A-Za-z]+", query) if len(q.strip()) > 1]
    if not raw_tokens:
        raw_tokens = [query.strip()]

    # Filter common Arabic stopwords from highlighting when meaningful content words exist
    _stop = {
        "في", "من", "الي", "علي", "عن", "مع", "ان", "او", "لا", "ما", "هو", "هي",
        "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "كان", "كانت", "قد", "تم", "بين", "كل"
    }
    content_tokens = [
        t for t in raw_tokens
        if normalize_arabic_letters(remove_tatweel(remove_diacritics(t))) not in _stop
    ]
    if content_tokens:
        raw_tokens = content_tokens

    # Include optional definite-article stripped stems (e.g., 'الزواج' also highlights 'زواج')
    expanded_tokens = []
    for tok in raw_tokens:
        expanded_tokens.append(tok)
        norm_t = normalize_arabic_letters(remove_tatweel(remove_diacritics(tok)))
        if norm_t.startswith("ال") and len(norm_t) >= 5:
            expanded_tokens.append(norm_t[2:])

    # Longest patterns first so full phrases/words highlight completely
    expanded_tokens = sorted(set(expanded_tokens), key=len, reverse=True)
    regex_parts = []
    for t in expanded_tokens:
        if t.strip():
            core = _arabic_flexible_regex(t)
            # Word-boundary-aware highlight allowing standard Arabic proclitics (و/ب/ف/ل/ك/ال)
            regex_parts.append(rf"(?<![\u0621-\u064A0-9A-Za-z])(?:[وبفلك]?ال|[وبفلك])?{core}(?![\u0621-\u064A0-9A-Za-z])")
    if not regex_parts:
        return safe_passage

    pattern = re.compile(f"({'|'.join(regex_parts)})", re.IGNORECASE)

    def replace_match(m):
        return f'<mark style="background-color: {highlight_color}; color: #1E293B; font-weight: bold; border-radius: 3px; padding: 1px 4px;">{m.group(0)}</mark>'

    return pattern.sub(replace_match, safe_passage)
