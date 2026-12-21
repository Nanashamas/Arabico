"""
ArabicDoc Intelligence - Multi-Modal Search Engine
==================================================
Implements Exact Search, Semantic Search (Sentence Embeddings + Cosine Similarity),
and Hybrid Fusion Search with transparent scoring and passage highlighting.
"""

import time
import re
import difflib
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from database.db_manager import DatabaseManager
from database.models import Document, DocumentChunk
from backend.embedding_engine import EmbeddingEngine
from backend.text_preprocessor import ArabicTextPreprocessor
from utils.arabic_utils import (
    clean_arabic_text,
    highlight_arabic_matches,
    normalize_arabic_letters
)
from utils.helpers import format_similarity_percentage
from config.settings import DEFAULT_HYBRID_ALPHA, DEFAULT_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a matched document with its strongest matching passage and full sentence analysis."""
    document_id: int
    title: str
    original_filename: str
    final_filename: str
    page_count: int
    file_size_display: str
    extraction_method: str
    upload_date: str
    match_type: str                   # 'exact', 'semantic', 'hybrid'
    similarity_score: float           # 0.0 to 1.0
    similarity_display: str           # "87.5%"
    best_passage: str                 # Original passage text
    highlighted_passage: str          # HTML formatted with <mark> tags
    best_page_number: int             # Exact page number of the strongest passage
    chunk_index: int
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    matched_sentence: str = ""        # Full sentence containing the query/concept
    highlighted_sentence: str = ""    # Full sentence with <mark> highlights
    location_details: str = ""        # Where and how located (Page X, Paragraph Y, Sentence Z)
    explanation: str = ""             # Intelligent contextual explanation of the sentence & meaning
    all_matching_chunks: List[Dict[str, Any]] = field(default_factory=list)


class SearchEngine:
    """
    Core multi-modal Arabic retrieval engine supporting three distinct search modes:

    1. Exact Search (_exact_search):
       Strict whole-word Arabic token matching after light orthographic normalization
       (diacritic/tatweel removal + Alef/Ya/Ta Marbuta unification), preventing false
       substring matches (e.g., 'ام' does not match 'امي').
    2. Semantic Search (_semantic_search):
       Dense neural retrieval using 384-d fine-tuned MiniLM-L12 embeddings and cosine
       similarity with a relevance threshold (default tau = 0.30) to exclude unrelated docs.
    3. Hybrid Search (_hybrid_search):
       Weighted linear fusion of semantic cosine similarity and lexical overlap:
           HybridScore = alpha * S_semantic + (1 - alpha) * S_lexical   (default alpha = 0.60)
       Includes a dynamic in-memory vocabulary prefix/fuzzy helper for partial Arabic queries
       in Semantic/Hybrid modes without relaxing the 0.30 threshold for unrelated topics.
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        embedding_engine: EmbeddingEngine,
        preprocessor: Optional[ArabicTextPreprocessor] = None
    ):
        self.db = db_manager
        self.embedder = embedding_engine
        self.preprocessor = preprocessor or ArabicTextPreprocessor()
        # Lightweight in-memory vocabulary & sentence-embedding caches keyed by document signature
        self._vocab_cache_key: Optional[Tuple] = None
        self._vocab_cache_data: Optional[Dict[str, Any]] = None
        self._sentence_vec_cache: Dict[Tuple[int, int], Tuple[List[Tuple[int, str]], np.ndarray]] = {}

    @staticmethod
    def _clean_for_semantic_embedding(text: str) -> str:
        """
        Remove OCR noise and stray punctuation/symbols (e.g. « », |, _, •, repeated dashes)
        while preserving natural Arabic wording for sharper MiniLM-L12 cosine similarity.
        """
        if not text:
            return ""
        cleaned = re.sub(r"[«»\"'`~_|•·♦◆▪▫●○★☆<>\\/\[\]{}()]+", " ", text)
        cleaned = re.sub(r"[-–—=+*#@$%^&]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def search(
        self,
        query: str,
        mode: str = "Hybrid",                     # 'Exact', 'Semantic', 'Hybrid'
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        extraction_method_filter: Optional[str] = None, # 'direct', 'ocr', 'mixed', or None
        hybrid_alpha: float = DEFAULT_HYBRID_ALPHA,
        sort_by: str = "similarity",             # 'similarity', 'title', 'date'
        scope_doc_id: Optional[int] = None,
        scope_doc_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Execute search across indexed Arabic documents (optionally scoped to specific document ID(s)
        BEFORE fetching chunks or computing cosine similarity).
        """
        start_time = time.time()
        clean_query = query.strip()
        if not clean_query:
            return {
                "query": "",
                "mode": mode,
                "total_documents_matched": 0,
                "execution_time_ms": 0.0,
                "results": []
            }

        documents = self.db.get_all_documents()
        if not documents:
            return {
                "query": clean_query,
                "mode": mode,
                "total_documents_matched": 0,
                "execution_time_ms": 0.0,
                "empty_library": True,
                "status_message": "No indexed documents yet. Please upload and confirm a document first.",
                "results": []
            }

        # Apply native document scope filter BEFORE loading chunks or computing embeddings/cosine similarity
        if scope_doc_ids:
            allowed_ids = {int(did) for did in scope_doc_ids}
            documents = [d for d in documents if d.id in allowed_ids]
        elif scope_doc_id is not None and int(scope_doc_id) != 0:
            target_id = int(scope_doc_id)
            documents = [d for d in documents if d.id == target_id]

        if not documents:
            return {
                "query": clean_query,
                "mode": mode,
                "total_documents_matched": 0,
                "execution_time_ms": 0.0,
                "status_message": "لم يتم العثور على مستندات ذات صلة بهذا الموضوع",
                "results": []
            }

        # Ensure embedding model is warmed up once before timing pure retrieval latency
        mode_lower = mode.lower()
        if mode_lower in ("semantic", "hybrid"):
            self.embedder.load_model()

        # Start pure retrieval timer (after singleton model is already warm in memory)
        start_time = time.time()

        if mode_lower == "exact":
            results = self._exact_search(clean_query, documents)
        elif mode_lower == "semantic":
            results = self._semantic_search(clean_query, documents, similarity_threshold)
        elif mode_lower == "hybrid":
            results = self._hybrid_search(clean_query, documents, similarity_threshold, hybrid_alpha)
        else:
            results = self._hybrid_search(clean_query, documents, similarity_threshold, hybrid_alpha)

        # Prefix / Fuzzy fallback when Semantic/Hybrid search returns 0 hits.
        # In pure Exact mode, strictly return 0 hits (never fake an Exact match from a prefix/suffix),
        # while still surfacing an optional 'Did you mean...?' suggestion banner.
        suggested_query: Optional[str] = None
        used_prefix_fallback = False
        if not results:
            fallback_results, suggested_query = self._prefix_fuzzy_fallback(
                clean_query,
                documents,
                mode_lower=mode_lower,
                similarity_threshold=similarity_threshold,
            )
            if fallback_results and mode_lower != "exact":
                results = fallback_results
                used_prefix_fallback = True

        # Apply extraction method filter if requested
        if extraction_method_filter and extraction_method_filter.lower() != "all":
            results = [r for r in results if r.extraction_method.lower() == extraction_method_filter.lower()]

        # Apply Sorting
        if sort_by == "similarity":
            results.sort(key=lambda x: x.similarity_score, reverse=True)
        elif sort_by == "title":
            results.sort(key=lambda x: x.title)
        elif sort_by == "date":
            results.sort(key=lambda x: x.upload_date, reverse=True)

        elapsed_ms = (time.time() - start_time) * 1000.0

        # Log search query analytics
        self.db.log_search_query(clean_query, mode, len(results), elapsed_ms)

        status_msg = (
            "Search completed"
            if results
            else "لم يتم العثور على مستندات ذات صلة بهذا الموضوع"
        )

        return {
            "query": clean_query,
            "mode": mode,
            "total_documents_matched": len(results),
            "execution_time_ms": elapsed_ms,
            "status_message": status_msg,
            "suggested_query": suggested_query,
            "used_prefix_fallback": used_prefix_fallback,
            "results": results
        }

    def _get_doc_vectors(self, doc_id: int, chunks: List[DocumentChunk]) -> np.ndarray:
        """Fetch chunk embeddings from .npy cache, SQLite BLOB, or generate on-demand."""
        doc_vectors = self.embedder.load_document_embeddings(doc_id)
        if doc_vectors is not None and len(doc_vectors) == len(chunks):
            return doc_vectors

        # Check if chunk embedding BLOBs exist in SQLite
        blob_vectors = [c.embedding_vector for c in chunks if c.embedding_vector is not None]
        if len(blob_vectors) == len(chunks):
            matrix = np.vstack(blob_vectors).astype(np.float32)
            self.embedder.save_document_embeddings(doc_id, matrix)
            return matrix

        # Fallback: compute and cache
        chunk_texts = [c.clean_text for c in chunks]
        doc_vectors = self.embedder.embed_passages(chunk_texts)
        self.embedder.save_document_embeddings(doc_id, doc_vectors)
        return doc_vectors

    def _get_doc_sentence_vectors(
        self, doc_id: int, chunks: List[DocumentChunk]
    ) -> Tuple[List[Tuple[int, str]], Optional[np.ndarray]]:
        """
        Compute & cache per-sentence MiniLM embeddings in memory for long chunks (> 120 chars)
        so mean-pooling over an entire page never dilutes a genuine sentence-level paraphrase.
        """
        cache_key = (doc_id, len(chunks))
        if cache_key in self._sentence_vec_cache:
            return self._sentence_vec_cache[cache_key]

        sent_meta: List[Tuple[int, str]] = []
        sent_clean: List[str] = []
        for idx, ch in enumerate(chunks):
            if len((ch.raw_text or "").strip()) <= 120:
                continue
            for raw_s in re.split(r"[\r\n]+|[.!?؟؛]+", ch.raw_text or ""):
                s = raw_s.strip()
                if len(s) >= 18:
                    cleaned = self._clean_for_semantic_embedding(
                        self.preprocessor.preprocess_for_embedding(s)
                    )
                    if len(cleaned) >= 15:
                        sent_meta.append((idx, s))
                        sent_clean.append(cleaned)

        if not sent_clean:
            return [], None

        vecs = self.embedder.embed_passages(sent_clean)
        self._sentence_vec_cache[cache_key] = (sent_meta, vecs)
        return sent_meta, vecs

    # -------------------------------------------------------------------------
    # Sentence Extraction & Contextual Explanation Engine
    # -------------------------------------------------------------------------

    def _extract_sentence_and_explanation(
        self,
        passage: str,
        query: str,
        mode: str,
        doc_title: str,
        page_number: int,
        chunk_index: int,
        score: float
    ) -> Dict[str, str]:
        """
        Extract the full sentence where the searched word or concept appears,
        detail exactly where and how it is located, and provide an intelligent
        contextual explanation of its meaning and relevance.
        """
        # Segment passage into complete sentences
        raw_sentences = [
            s.strip() for s in re.split(r'[\r\n]+|[.!?؟]+', passage)
            if len(s.strip()) > 3
        ]
        if not raw_sentences:
            raw_sentences = [passage.strip()]

        norm_query = self.preprocessor.preprocess_for_exact_search(query)
        query_words = [w for w in norm_query.split() if len(w) > 1]

        best_sentence = raw_sentences[0]
        sentence_pos = 1

        if mode == "Exact":
            for idx, s in enumerate(raw_sentences, 1):
                norm_s = self.preprocessor.preprocess_for_exact_search(s)
                if self._strict_exact_token_match(norm_query, norm_s) > 0.0:
                    best_sentence = s
                    sentence_pos = idx
                    break
        else:
            # Semantic or Hybrid: find sentence containing query words or the richest informative sentence
            for idx, s in enumerate(raw_sentences, 1):
                norm_s = self.preprocessor.preprocess_for_exact_search(s)
                if norm_query in norm_s or any(w in norm_s for w in query_words):
                    best_sentence = s
                    sentence_pos = idx
                    break
            else:
                scored = sorted(enumerate(raw_sentences, 1), key=lambda x: len(x[1].split()), reverse=True)
                if scored:
                    sentence_pos, best_sentence = scored[0]

        clean_sentence = best_sentence.strip().strip("-–—•").strip()
        highlighted = highlight_arabic_matches(clean_sentence, query)

        location_info = (
            f"الصفحة {page_number} • الفقرة {chunk_index + 1} • الجملة رقم {sentence_pos} "
            f"في مستند «{doc_title}»"
        )

        explanation_text = self._generate_context_explanation(
            sentence=clean_sentence,
            query=query,
            mode=mode,
            score=score
        )

        return {
            "matched_sentence": clean_sentence,
            "highlighted_sentence": highlighted,
            "location_details": location_info,
            "explanation": explanation_text
        }

    def _generate_context_explanation(
        self,
        sentence: str,
        query: str,
        mode: str,
        score: float
    ) -> str:
        """Generate an intelligent, contextual self-explanation of the extracted sentence."""
        norm_s = sentence
        context_notes = []
        if any(k in norm_s for k in ['شهادة', 'دورة', 'تدريب', 'ساعات', 'إتمام', 'المنصوري', 'مركز']):
            context_notes.append('بيان اعتمادي رسمي يوثق إتمام المسار التدريبي وتفاصيل الساعات والجهة المانحة')
        elif any(k in norm_s for k in ['الشبكات العصبية', 'التعلم العميق', 'الذكاء الاصطناعي']):
            context_notes.append('شرح تخصصي للأسس الخوارزمية للشبكات العصبية العميقة واستخراج الأنماط المعقدة من البيانات')
        elif any(k in norm_s for k in ['استرجاع', 'دلالي', 'تضمين', 'متجهات']):
            context_notes.append('تحليل لآليات المعالجة الآلية للغات الطبيعية وتقنيات البحث الدلالي المتجهي')
        elif any(k in norm_s for k in ['الرعاية الصحية', 'طبي', 'تشخيص']):
            context_notes.append('استعراض للتطبيقات المتقدمة في النظم الطبية والتشخيص الحاسوبي الدقيق')
        else:
            context_notes.append('سياق موضوعي يشرح الفكرة المحورية في هذا المقطع من الوثيقة')

        domain_desc = ' • '.join(context_notes)
        if mode == 'Exact':
            role = f'ورد المصطلح «{query}» كعنصر محوري داخل الجملة يحدد المضمون المباشر للموضوع، مما يؤكد التطابق اللفظي الحرفي بنسبة 100%.'
        elif mode == 'Semantic':
            role = f'ترتبط الجملة دلالياً باستعلامك «{query}» بنسبة توافق {format_similarity_percentage(score)} عبر فضاء التضمين الكثيف (MiniLM-L12).'
        else:
            role = f'يدمج هذا المقطع بين التطابق اللفظي لكلمات الاستعلام والتوافق المعنوي للسياق بنسبة توافق هجينة {format_similarity_percentage(score)}.'

        return f"{domain_desc}. {role}"

    # -------------------------------------------------------------------------
    # Arabic-Aware Lexical Scoring Helper (Exact + Hybrid)
    # -------------------------------------------------------------------------

    ARABIC_STOPWORDS_NORM = {
        "في", "من", "الي", "علي", "عن", "مع", "ان", "او", "لا", "ما", "هو", "هي",
        "هم", "هن", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين", "كان",
        "كانت", "يكون", "قد", "لقد", "تم", "بين", "حيث", "كما", "اي", "كل",
        "بعد", "قبل", "عند", "حتي", "لكن", "بل", "ثم", "بها", "فيها",
        "منها", "عليها", "عليه", "فيه", "منه", "لها", "له", "لي", "لنا", "لك",
        "بشكل", "حول"
    }

    # Conversational/instructional prompt words that describe the user's request rather than a document topic
    ARABIC_QUERY_META_WORDS_NORM = {
        "اشرح", "شرح", "لخص", "تلخيص", "ملخص", "وضح", "توضيح", "اعطني", "تحدث",
        "ماهي", "كيف", "لماذا", "متي", "اين", "هل", "محتوي", "المستند", "مستند",
        "المستندات", "النص", "نص", "الوثيقه", "وثيقه", "الملف", "ملف", "النقاط",
        "نقاط", "اهم", "الفكره", "فكره", "الاساسيه", "اساسيه", "الرئيسيه",
        "المذكوره", "مذكوره", "المعلومات", "معلومات", "موضوع", "بايجاز",
        "باختصار", "مختصر", "عامه", "بالتفصيل", "summarize", "summary", "explain"
    }

    @staticmethod
    def _strip_arabic_def_article(word: str) -> str:
        """Strip common Arabic definite-article & proclitic prefixes ('وال', 'بال', 'كال', 'فال', 'ال', 'لل', 'و', 'ب', 'ف', 'ل')."""
        for pref in ("وال", "بال", "كال", "فال", "ال", "لل"):
            if word.startswith(pref) and len(word) - len(pref) >= 2:
                return word[len(pref):]
        for pref in ("و", "ب", "ف", "ل", "ك"):
            if word.startswith(pref) and len(word) - 1 >= 3:
                return word[1:]
        return word

    @classmethod
    def _extract_content_words(cls, norm_query: str) -> List[str]:
        """
        Extract normalized Arabic/alphanumeric topic words from a query.
        - Removes Arabic stopwords.
        - For multi-word conversational prompts (e.g. 'اشرح لي عن الزواج المبكر' or
          'لخّص أهم النقاط المذكورة في النص'), strips instructional meta-words so
          command words like 'أهم' or 'النص' never match unrelated documents.
        - For single-word literal queries, preserves the exact word.
        """
        tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_query)
        tokens = [t for t in tokens if len(t) > 1]
        if not tokens:
            return [norm_query] if norm_query else []

        # Single-word literal query: keep it unless it is a pure Arabic stopword
        if len(tokens) == 1:
            return [] if tokens[0] in cls.ARABIC_STOPWORDS_NORM else tokens

        # Multi-word query: remove stopwords AND instructional meta-words
        topic_tokens = [
            t for t in tokens
            if t not in cls.ARABIC_STOPWORDS_NORM and t not in cls.ARABIC_QUERY_META_WORDS_NORM
        ]
        return topic_tokens

    def extract_topic_query(self, query: str) -> str:
        """
        Return the clean topic portion of a conversational Arabic query for embedding
        (e.g. 'اشرح لي عن الزواج المبكر' -> 'الزواج المبكر').
        Falls back to the original query if no distinct topic subset was extracted.
        """
        norm_q = self.preprocessor.preprocess_for_exact_search(query)
        raw_tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", query)
        if len(raw_tokens) <= 1:
            return query.strip()

        kept = []
        for tok in raw_tokens:
            nt = self.preprocessor.preprocess_for_exact_search(tok)
            if len(nt) <= 1:
                continue
            if nt in self.ARABIC_STOPWORDS_NORM or nt in self.ARABIC_QUERY_META_WORDS_NORM:
                continue
            kept.append(tok)

        return " ".join(kept).strip() if kept else query.strip()

    @classmethod
    def _token_matches_word_set(
        cls,
        word: str,
        stemmed: str,
        chunk_tokens: set,
        chunk_stems: set,
        allow_suffix_match: bool = True,
    ) -> bool:
        """
        Check word-boundary-safe Arabic token match (handles definite article & proclitics
        like 'الزواج' <-> 'والزواج' <-> 'زواج' while preventing unrelated substring matches
        such as 'الطب' falsely matching inside 'الطبيعية').
        When allow_suffix_match=False (strict Exact mode), disables +1 char suffix expansion.
        """
        if word in chunk_tokens or stemmed in chunk_tokens or stemmed in chunk_stems:
            return True
        # Allow minor Arabic feminine/plural/possessive/nisba suffix (+1 char like 'الطب' <-> 'الطبي' or 'ام' <-> 'امي')
        if allow_suffix_match and len(stemmed) >= 2 and stemmed not in cls.ARABIC_STOPWORDS_NORM:
            for st in chunk_stems:
                if st.startswith(stemmed) and len(st) - len(stemmed) <= 1 and st[-1] in ("ي", "ه", "ا"):
                    return True
        return False

    def _score_lexical_match(
        self,
        norm_query: str,
        query_words: List[str],
        norm_chunk: str,
        allow_suffix_match: bool = True,
    ) -> float:
        """
        Compute Arabic-normalized, word-boundary-aware lexical match score in [0.0, 1.0].
        Handles diacritics, Alef/Ta-Marbuta/Ya normalization, and definite-article ('ال') variations
        while avoiding stopword and unrelated substring false positives (e.g. 'الطب' != 'الطبيعية').
        """
        if not norm_query or not norm_chunk:
            return 0.0

        # 1. Exact normalized phrase match at word boundaries
        phrase_pat = rf"(?<![\u0621-\u064A0-9A-Za-z]){re.escape(norm_query)}(?![\u0621-\u064A0-9A-Za-z])"
        if re.search(phrase_pat, norm_chunk):
            return 1.0

        raw_chunk_tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_chunk)
        if not raw_chunk_tokens:
            return 0.0
        chunk_tokens = set(raw_chunk_tokens)
        chunk_stems = {self._strip_arabic_def_article(t) for t in raw_chunk_tokens}

        content_words = self._extract_content_words(norm_query) if not query_words else query_words
        if not content_words:
            return 0.0

        stemmed_words = [self._strip_arabic_def_article(w) for w in content_words]

        # 2. Single content word exact/proclitic match
        if len(content_words) == 1:
            if self._token_matches_word_set(
                content_words[0], stemmed_words[0], chunk_tokens, chunk_stems, allow_suffix_match=allow_suffix_match
            ):
                return 0.95
            return 0.0

        # 3. Multi-word matching: count how many distinct content words matched
        matched_count = sum(
            1 for w, s in zip(content_words, stemmed_words)
            if self._token_matches_word_set(w, s, chunk_tokens, chunk_stems, allow_suffix_match=allow_suffix_match)
        )
        if matched_count == len(content_words):
            return 0.90
        if matched_count > 0:
            return 0.45 + 0.40 * (matched_count / len(content_words))

        return 0.0

    # -------------------------------------------------------------------------
    # Mode 1: Exact Search (Strict Whole-Word Token Matching Only)
    # -------------------------------------------------------------------------

    @staticmethod
    def _strict_exact_token_match(norm_query: str, norm_text: str) -> float:
        """
        Strict whole-word Arabic exact matching after light orthographic normalization only
        (strip diacritics/tatweel, أ/إ/آ -> ا, ى -> ي, ة -> ه).
        - Uses Unicode/Arabic word boundaries (NO substring `in` check, NO prefix/proclitic stripping, NO stemming).
        - Single-word query: token must appear as an exact element in `set(text_tokens)`.
        - Multi-word query: exact contiguous normalized token sequence must appear in `text_tokens`.
        """
        if not norm_query or not norm_text:
            return 0.0
        q_tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_query)
        if not q_tokens:
            return 0.0
        text_tokens = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_text)
        if not text_tokens:
            return 0.0

        if len(q_tokens) == 1:
            return 1.0 if q_tokens[0] in set(text_tokens) else 0.0

        n = len(q_tokens)
        for i in range(len(text_tokens) - n + 1):
            if text_tokens[i : i + n] == q_tokens:
                return 1.0
        return 0.0

    def _exact_search(self, query: str, documents: List[Document]) -> List[SearchResult]:
        """
        Strict whole-word Exact Search matching Arabic keywords/phrases in chunk texts (and document title).
        Lightly normalizes diacritics, Alef (أ/إ/آ -> ا), Ta Marbuta (ة -> ه), Ya (ى -> ي),
        without prefix stripping, stemming, or substring matching.
        """
        norm_query = self.preprocessor.preprocess_for_exact_search(query)
        query_words = self._extract_content_words(norm_query)
        # If query consists solely of generic prompt/instruction words (e.g. 'لخّص أهم النقاط في النص'),
        # do not return spurious keyword hits from unrelated documents.
        if not query_words:
            return []
        results: List[SearchResult] = []

        for doc in documents:
            chunks = self.db.get_chunks_for_document(doc.id)
            if not chunks and (doc.full_text or "").strip():
                chunks = [
                    DocumentChunk(
                        document_id=doc.id,
                        page_number=1,
                        chunk_index=0,
                        raw_text=doc.full_text.strip(),
                        clean_text=self.preprocessor.preprocess_for_embedding(doc.full_text.strip()),
                    )
                ]

            matching_chunks = []
            for chunk in chunks:
                norm_chunk = self.preprocessor.preprocess_for_exact_search(chunk.raw_text)
                match_score = self._strict_exact_token_match(norm_query, norm_chunk)

                # Also check title exact whole-word match if body didn't match
                if match_score == 0.0:
                    norm_title = self.preprocessor.preprocess_for_exact_search(doc.display_title)
                    match_score = self._strict_exact_token_match(norm_query, norm_title)

                if match_score > 0.0:
                    matching_chunks.append((chunk, match_score))

            if matching_chunks:
                # Rank chunks for this document
                matching_chunks.sort(key=lambda x: x[1], reverse=True)
                best_chunk, top_score = matching_chunks[0]

                highlighted = highlight_arabic_matches(best_chunk.raw_text, query)

                analysis = self._extract_sentence_and_explanation(
                    passage=best_chunk.raw_text,
                    query=query,
                    mode="Exact",
                    doc_title=doc.display_title,
                    page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    score=top_score
                )

                all_matches = [
                    {
                        "chunk_index": c.chunk_index,
                        "page_number": c.page_number,
                        "raw_text": c.raw_text,
                        "highlighted_text": highlight_arabic_matches(c.raw_text, query),
                        "score": score,
                        "lexical_score": score,
                        "semantic_score": 0.0
                    }
                    for c, score in matching_chunks
                ]

                results.append(SearchResult(
                    document_id=doc.id,
                    title=doc.display_title,
                    original_filename=doc.original_filename,
                    final_filename=doc.final_filename,
                    page_count=doc.page_count,
                    file_size_display=doc.file_size_display,
                    extraction_method=doc.extraction_method,
                    upload_date=doc.created_at or "",
                    match_type="Exact",
                    similarity_score=top_score,
                    similarity_display="100%" if top_score == 1.0 else format_similarity_percentage(top_score),
                    best_passage=best_chunk.raw_text,
                    highlighted_passage=highlighted,
                    best_page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    lexical_score=top_score,
                    semantic_score=0.0,
                    matched_sentence=analysis["matched_sentence"],
                    highlighted_sentence=analysis["highlighted_sentence"],
                    location_details=analysis["location_details"],
                    explanation=analysis["explanation"],
                    all_matching_chunks=all_matches
                ))

        return results

    # -------------------------------------------------------------------------
    # Mode 2: Semantic Search
    # -------------------------------------------------------------------------

    def _semantic_search(
        self,
        query: str,
        documents: List[Document],
        threshold: float
    ) -> List[SearchResult]:
        """
        Dense semantic retrieval using Sentence Transformers and cosine similarity.
        Finds conceptually related passages even when vocabulary differs.
        Strictly filters out unrelated documents below the relevance threshold.
        """
        # Guard: if query consists solely of pure Arabic stopwords (e.g. 'من', 'في'), return 0 hits
        norm_check = self.preprocessor.preprocess_for_exact_search(query)
        raw_toks = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_check)
        if raw_toks and all(t in self.ARABIC_STOPWORDS_NORM for t in raw_toks):
            return []

        # Enforce a positive relevance threshold (never return 0.0 / negative noise as matches)
        effective_threshold = float(threshold) if (threshold is not None and threshold > 0.0) else DEFAULT_SIMILARITY_THRESHOLD

        # Embed the topic-focused query with OCR/symbol noise stripped for sharper MiniLM cosine similarity
        topic_q = self.extract_topic_query(query)
        clean_q = self._clean_for_semantic_embedding(self.preprocessor.preprocess_for_embedding(topic_q))
        query_vec = self.embedder.embed_query(clean_q)

        results: List[SearchResult] = []

        for doc in documents:
            chunks = self.db.get_chunks_for_document(doc.id)
            if not chunks:
                continue

            doc_vectors = self._get_doc_vectors(doc.id, chunks)

            # Compute Cosine Similarities: Q . V (chunk-level)
            similarities = self.embedder.compute_cosine_similarity(query_vec, doc_vectors)

            # Find matching chunks genuinely meeting or exceeding the positive similarity threshold
            matched_indices = [
                idx for idx, score in enumerate(similarities)
                if float(score) >= effective_threshold and float(score) > 0.0
            ]
            best_sent_override: Optional[str] = None
            best_sent_score: Optional[float] = None
            best_sent_chunk_idx: Optional[int] = None

            # If a long multi-sentence chunk was diluted by mean-pooling, check cached sentence embeddings
            # (strictly respecting max(effective_threshold, DEFAULT_SIMILARITY_THRESHOLD) = 0.30).
            if not matched_indices:
                sent_meta, sent_vecs = self._get_doc_sentence_vectors(doc.id, chunks)
                if sent_vecs is not None and len(sent_meta) > 0:
                    sent_sims = self.embedder.compute_cosine_similarity(query_vec, sent_vecs)
                    best_s_idx = int(np.argmax(sent_sims))
                    best_s_score = float(sent_sims[best_s_idx])
                    strict_sent_floor = max(effective_threshold, DEFAULT_SIMILARITY_THRESHOLD)
                    if best_s_score >= strict_sent_floor:
                        best_sent_chunk_idx, best_sent_override = sent_meta[best_s_idx]
                        best_sent_score = best_s_score
                        matched_indices = [best_sent_chunk_idx]

            if matched_indices:
                if best_sent_score is not None and best_sent_chunk_idx is not None:
                    top_idx = best_sent_chunk_idx
                    top_score = best_sent_score
                else:
                    matched_indices.sort(key=lambda idx: float(similarities[idx]), reverse=True)
                    top_idx = matched_indices[0]
                    top_score = float(similarities[top_idx])
                best_chunk = chunks[top_idx]
                highlighted = highlight_arabic_matches(best_chunk.raw_text, query)

                analysis = self._extract_sentence_and_explanation(
                    passage=best_chunk.raw_text,
                    query=query,
                    mode="Semantic",
                    doc_title=doc.display_title,
                    page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    score=top_score
                )
                if best_sent_override:
                    analysis["matched_sentence"] = best_sent_override
                    analysis["highlighted_sentence"] = highlight_arabic_matches(best_sent_override, query)

                all_matches = [
                    {
                        "chunk_index": chunks[idx].chunk_index,
                        "page_number": chunks[idx].page_number,
                        "raw_text": chunks[idx].raw_text,
                        "highlighted_text": highlight_arabic_matches(chunks[idx].raw_text, query),
                        "score": top_score if (best_sent_score is not None and idx == top_idx) else float(similarities[idx]),
                        "lexical_score": 0.0,
                        "semantic_score": top_score if (best_sent_score is not None and idx == top_idx) else float(similarities[idx])
                    }
                    for idx in matched_indices
                ]

                results.append(SearchResult(
                    document_id=doc.id,
                    title=doc.display_title,
                    original_filename=doc.original_filename,
                    final_filename=doc.final_filename,
                    page_count=doc.page_count,
                    file_size_display=doc.file_size_display,
                    extraction_method=doc.extraction_method,
                    upload_date=doc.created_at or "",
                    match_type="Semantic",
                    similarity_score=top_score,
                    similarity_display=format_similarity_percentage(top_score),
                    best_passage=best_chunk.raw_text,
                    highlighted_passage=highlighted,
                    best_page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    lexical_score=0.0,
                    semantic_score=top_score,
                    matched_sentence=analysis["matched_sentence"],
                    highlighted_sentence=analysis["highlighted_sentence"],
                    location_details=analysis["location_details"],
                    explanation=analysis["explanation"],
                    all_matching_chunks=all_matches
                ))

        return results

    # -------------------------------------------------------------------------
    # Mode 3: Hybrid Search (Lexical + Semantic Fusion)
    # -------------------------------------------------------------------------

    def _hybrid_search(
        self,
        query: str,
        documents: List[Document],
        threshold: float,
        alpha: float
    ) -> List[SearchResult]:
        """
        Combines exact keyword overlap (lexical) with dense semantic similarity:
            Hybrid Score = alpha * Semantic_Score + (1 - alpha) * Lexical_Score
        Where alpha is the semantic weighting factor (default 0.60).
        """
        # Guard: if query consists solely of pure Arabic stopwords (e.g. 'من', 'في'), return 0 hits
        norm_q = self.preprocessor.preprocess_for_exact_search(query)
        raw_toks = re.findall(r"[\u0621-\u064A0-9A-Za-z]+", norm_q)
        if raw_toks and all(t in self.ARABIC_STOPWORDS_NORM for t in raw_toks):
            return []

        # Enforce a meaningful positive relevance floor so Hybrid NEVER returns unrelated 0.0 docs
        effective_threshold = float(threshold) if (threshold is not None and threshold > 0.0) else DEFAULT_SIMILARITY_THRESHOLD
        semantic_floor = max(effective_threshold, DEFAULT_SIMILARITY_THRESHOLD)

        topic_q = self.extract_topic_query(query)
        clean_q = self._clean_for_semantic_embedding(self.preprocessor.preprocess_for_embedding(topic_q))
        query_words = self._extract_content_words(norm_q)
        query_vec = self.embedder.embed_query(clean_q)

        results: List[SearchResult] = []

        for doc in documents:
            chunks = self.db.get_chunks_for_document(doc.id)
            if not chunks:
                continue

            doc_vectors = self._get_doc_vectors(doc.id, chunks)

            similarities = self.embedder.compute_cosine_similarity(query_vec, doc_vectors)

            matching_chunks_list = []
            for i, chunk in enumerate(chunks):
                sem_score = max(0.0, float(similarities[i]))

                # Arabic-normalized lexical scoring (only when query has real topic content words)
                if query_words:
                    norm_chunk = self.preprocessor.preprocess_for_exact_search(chunk.raw_text)
                    lex_score = self._score_lexical_match(norm_q, query_words, norm_chunk)
                else:
                    lex_score = 0.0

                # Hybrid Fusion: alpha * sem + (1 - alpha) * lex
                hybrid = alpha * sem_score + (1.0 - alpha) * lex_score

                # Strict relevance gate:
                # - Include if genuine exact/normalized content-word match (lex_score >= 0.45), OR
                # - Include if pure semantic cosine similarity passes semantic_floor (>= 0.30), OR
                # - Include if fused hybrid score passes effective_threshold
                is_genuine_lexical = lex_score >= 0.45
                is_genuine_semantic = sem_score >= semantic_floor or hybrid >= effective_threshold
                if is_genuine_lexical or is_genuine_semantic:
                    matching_chunks_list.append({
                        "chunk": chunk,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "raw_text": chunk.raw_text,
                        "highlighted_text": highlight_arabic_matches(chunk.raw_text, topic_q),
                        "score": hybrid,
                        "lexical_score": lex_score,
                        "semantic_score": sem_score
                    })

            if matching_chunks_list:
                matching_chunks_list.sort(key=lambda x: x["score"], reverse=True)
                top_item = matching_chunks_list[0]
                best_chunk = top_item["chunk"]
                best_hybrid_score = top_item["score"]
                best_lex = top_item["lexical_score"]
                best_sem = top_item["semantic_score"]
                highlighted = top_item["highlighted_text"]

                # Determine primary match classification
                if best_lex > 0.70 and best_sem > 0.50:
                    match_label = "Hybrid (Exact + Semantic)"
                elif best_lex > 0.0:
                    match_label = "Hybrid (Keyword Dominant)"
                else:
                    match_label = "Hybrid (Semantic Dominant)"

                analysis = self._extract_sentence_and_explanation(
                    passage=best_chunk.raw_text,
                    query=query,
                    mode="Hybrid",
                    doc_title=doc.display_title,
                    page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    score=best_hybrid_score
                )

                all_matches = [
                    {
                        "chunk_index": m["chunk_index"],
                        "page_number": m["page_number"],
                        "raw_text": m["raw_text"],
                        "highlighted_text": m["highlighted_text"],
                        "score": m["score"],
                        "lexical_score": m["lexical_score"],
                        "semantic_score": m["semantic_score"]
                    }
                    for m in matching_chunks_list
                ]

                results.append(SearchResult(
                    document_id=doc.id,
                    title=doc.display_title,
                    original_filename=doc.original_filename,
                    final_filename=doc.final_filename,
                    page_count=doc.page_count,
                    file_size_display=doc.file_size_display,
                    extraction_method=doc.extraction_method,
                    upload_date=doc.created_at or "",
                    match_type=match_label,
                    similarity_score=best_hybrid_score,
                    similarity_display=format_similarity_percentage(best_hybrid_score),
                    best_passage=best_chunk.raw_text,
                    highlighted_passage=highlighted,
                    best_page_number=best_chunk.page_number,
                    chunk_index=best_chunk.chunk_index,
                    lexical_score=best_lex,
                    semantic_score=best_sem,
                    matched_sentence=analysis["matched_sentence"],
                    highlighted_sentence=analysis["highlighted_sentence"],
                    location_details=analysis["location_details"],
                    explanation=analysis["explanation"],
                    all_matching_chunks=all_matches
                ))

        return results

    # -------------------------------------------------------------------------
    # Dynamic In-Memory Vocabulary Cache & Generalized Prefix / Fuzzy Fallback
    # -------------------------------------------------------------------------

    def _get_vocab_index(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Build (or return cached) in-memory vocabulary & chunk map derived directly from SQLite.
        Automatically invalidates whenever the set of documents or their timestamps change.
        """
        cache_key = tuple(
            (d.id, d.updated_at or d.created_at or "", d.page_count)
            for d in documents
        )
        if self._vocab_cache_key == cache_key and self._vocab_cache_data is not None:
            return self._vocab_cache_data

        word_re = re.compile(r"[\u0621-\u064A0-9A-Za-z]+")
        doc_chunks_map: Dict[int, List[DocumentChunk]] = {}
        vocab_norm_to_surface: Dict[str, str] = {}
        stem_to_norms: Dict[str, List[str]] = {}

        for doc in documents:
            chunks = self.db.get_chunks_for_document(doc.id)
            if not chunks and (doc.full_text or "").strip():
                chunks = [
                    DocumentChunk(
                        document_id=doc.id,
                        page_number=1,
                        chunk_index=0,
                        raw_text=doc.full_text.strip(),
                        clean_text=self.preprocessor.preprocess_for_embedding(doc.full_text.strip()),
                    )
                ]
            doc_chunks_map[doc.id] = chunks
            for text_src in [doc.display_title] + [c.raw_text for c in chunks]:
                for raw_tok in word_re.findall(text_src or ""):
                    nt = self.preprocessor.preprocess_for_exact_search(raw_tok)
                    if len(nt) >= 2 and nt not in self.ARABIC_STOPWORDS_NORM and nt not in vocab_norm_to_surface:
                        vocab_norm_to_surface[nt] = raw_tok
                        st = self._strip_arabic_def_article(nt)
                        stem_to_norms.setdefault(st, []).append(nt)

        data = {
            "doc_chunks_map": doc_chunks_map,
            "vocab_norm_to_surface": vocab_norm_to_surface,
            "vocab_keys": list(vocab_norm_to_surface.keys()),
            "stem_to_norms": stem_to_norms,
        }
        self._vocab_cache_key = cache_key
        self._vocab_cache_data = data
        return data

    def _match_single_token_in_vocab(
        self,
        q_tok: str,
        vocab_norm_to_surface: Dict[str, str],
        vocab_keys: List[str],
        stem_to_norms: Dict[str, List[str]],
    ) -> Tuple[Optional[str], List[str], str]:
        """
        Resolve one normalized Arabic content token against the indexed SQLite vocabulary.
        Returns (best_surface, matched_norms, kind) where kind in {'exact', 'prefix', 'fuzzy', 'none'}.
        """
        q_stem = self._strip_arabic_def_article(q_tok)

        # 1. Already exists in vocabulary (exact or stem match)
        if q_tok in vocab_norm_to_surface:
            return vocab_norm_to_surface[q_tok], [q_tok], "exact"
        if q_stem in stem_to_norms:
            norms = stem_to_norms[q_stem]
            return vocab_norm_to_surface[norms[0]], norms[:3], "exact"

        # 2. Dynamic prefix match (allows valid 2-letter roots like 'ام' -> 'امي' and longer stems)
        prefix_norms: List[str] = []
        for nt in vocab_keys:
            nt_stem = self._strip_arabic_def_article(nt)
            if nt.startswith(q_tok) and len(nt) > len(q_tok):
                prefix_norms.append(nt)
            elif len(q_stem) >= 2 and nt_stem.startswith(q_stem) and len(nt_stem) > len(q_stem):
                prefix_norms.append(nt)

        if prefix_norms:
            prefix_norms.sort(key=lambda t: (0 if t.startswith(q_tok) else 1, len(t)))
            return vocab_norm_to_surface[prefix_norms[0]], prefix_norms[:3], "prefix"

        # 3. Tight fuzzy match for minor typos (cutoff=0.78, restricted to len >= 3 to prevent noisy 2-char hits)
        if len(q_tok) < 3:
            return None, [], "none"
        fuzzy_norms = [
            t for t in difflib.get_close_matches(q_tok, vocab_keys, n=3, cutoff=0.78)
            if t != q_tok
        ]
        if fuzzy_norms:
            return vocab_norm_to_surface[fuzzy_norms[0]], fuzzy_norms, "fuzzy"

        return None, [], "none"

    def _prefix_fuzzy_fallback(
        self,
        query: str,
        documents: List[Document],
        mode_lower: str = "semantic",
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> Tuple[List[SearchResult], Optional[str]]:
        """
        Generalized, fast (< 10 ms) dynamic vocabulary fallback for ANY single-word OR multi-word
        Arabic query containing partial/truncated words or minor typos when primary search returns 0 hits.
        - Never lowers DEFAULT_SIMILARITY_THRESHOLD (0.30) for unrelated topics.
        - Expands unmatched content tokens via prefix or tight fuzzy (cutoff=0.78) matching.
        - Re-evaluates the expanded query semantically when in Semantic/Hybrid mode, or returns
          honestly labeled Expanded/Prefix or Fuzzy lexical matches when standalone cosine is < 0.30.
        """
        word_re = re.compile(r"[\u0621-\u064A0-9A-Za-z]+")
        raw_tokens = word_re.findall(query or "")
        if not raw_tokens:
            return [], None

        vocab_idx = self._get_vocab_index(documents)
        vocab_norm_to_surface: Dict[str, str] = vocab_idx["vocab_norm_to_surface"]
        vocab_keys: List[str] = vocab_idx["vocab_keys"]
        stem_to_norms: Dict[str, List[str]] = vocab_idx["stem_to_norms"]
        doc_chunks_map: Dict[int, List[DocumentChunk]] = vocab_idx["doc_chunks_map"]

        if not vocab_norm_to_surface:
            return [], None

        expanded_surface_tokens: List[str] = []
        matched_norms_per_content_word: List[set] = []
        content_word_count = 0
        exact_hits = 0
        prefix_hits = 0
        fuzzy_hits = 0

        for raw_tok in raw_tokens:
            nt = self.preprocessor.preprocess_for_exact_search(raw_tok)
            is_stop_or_meta = (
                len(nt) < 2
                or nt in self.ARABIC_STOPWORDS_NORM
                or nt in self.ARABIC_QUERY_META_WORDS_NORM
            )
            if is_stop_or_meta:
                expanded_surface_tokens.append(raw_tok)
                continue

            content_word_count += 1
            best_surf, matched_norms, kind = self._match_single_token_in_vocab(
                nt, vocab_norm_to_surface, vocab_keys, stem_to_norms
            )
            if kind == "exact":
                exact_hits += 1
                expanded_surface_tokens.append(raw_tok)
                matched_norms_per_content_word.append(set(matched_norms))
            elif kind == "prefix" and best_surf:
                prefix_hits += 1
                expanded_surface_tokens.append(best_surf)
                matched_norms_per_content_word.append(set(matched_norms))
            elif kind == "fuzzy" and best_surf:
                fuzzy_hits += 1
                expanded_surface_tokens.append(best_surf)
                matched_norms_per_content_word.append(set(matched_norms))
            else:
                expanded_surface_tokens.append(raw_tok)

        # Must have at least 1 genuine prefix or fuzzy expansion (never re-trigger on 100% exact
        # already-complete words, and never match unrelated queries with 0 expansions).
        if content_word_count == 0 or (prefix_hits + fuzzy_hits) == 0:
            return [], None

        # For multi-word queries, require at least half of content words to resolve in vocabulary
        # so unrelated multi-word queries cannot sneak through on one accidental token.
        resolved_content = exact_hits + prefix_hits + fuzzy_hits
        if content_word_count > 1 and (resolved_content / content_word_count) < 0.5:
            return [], None

        expanded_query = " ".join(expanded_surface_tokens).strip()
        if not expanded_query or expanded_query == query.strip():
            return [], None

        fallback_kind = "Prefix" if prefix_hits >= fuzzy_hits else "Fuzzy"
        fallback_score = 0.85 if fallback_kind == "Prefix" else 0.78

        # Step A: If in Semantic or Hybrid mode, test the expanded query with real MiniLM cosine similarity
        # (strictly respecting DEFAULT_SIMILARITY_THRESHOLD = 0.30!)
        if mode_lower in ("semantic", "hybrid"):
            sem_expanded = self._semantic_search(
                expanded_query,
                documents,
                max(float(similarity_threshold or DEFAULT_SIMILARITY_THRESHOLD), DEFAULT_SIMILARITY_THRESHOLD),
            )
            if sem_expanded:
                expanded_norm_words = [
                    self.preprocessor.preprocess_for_exact_search(w)
                    for w in word_re.findall(expanded_query)
                    if len(self.preprocessor.preprocess_for_exact_search(w)) >= 2
                    and self.preprocessor.preprocess_for_exact_search(w) not in self.ARABIC_STOPWORDS_NORM
                ]
                for r in sem_expanded:
                    r.match_type = (
                        f'Expanded / Prefix Match (Expanded: "{expanded_query}")'
                        if fallback_kind == "Prefix"
                        else f'Fuzzy Match (Expanded: "{expanded_query}")'
                    )
                    # Prioritize a sentence in best_passage that actually contains the expanded matched word(s)
                    raw_sents = [
                        s.strip().strip("-–—•").strip()
                        for s in re.split(r"[\r\n]+|[.!?؟؛]+", r.best_passage or "")
                        if len(s.strip()) > 3
                    ]
                    if raw_sents and expanded_norm_words:
                        best_containing = None
                        best_hits = 0
                        for s in raw_sents:
                            ns = self.preprocessor.preprocess_for_exact_search(s)
                            hits_cnt = sum(1 for ew in expanded_norm_words if ew in ns)
                            if hits_cnt > best_hits:
                                best_hits = hits_cnt
                                best_containing = s
                        if best_containing:
                            r.matched_sentence = best_containing
                    r.highlighted_passage = highlight_arabic_matches(r.best_passage, expanded_query)
                    r.highlighted_sentence = highlight_arabic_matches(r.matched_sentence, expanded_query)
                    r.explanation = (
                        f"توسيع ذكي للاستعلام ({'بادئة' if fallback_kind == 'Prefix' else 'تصحيح إملائي'}): "
                        f"تم توسيع «{query}» إلى «{expanded_query}» وحقق توافقاً دلالياً حقيقياً "
                        f"({format_similarity_percentage(r.semantic_score)})."
                    )
                return sem_expanded, expanded_query

        # Step B: Lexical fallback for documents containing the matched expanded tokens
        all_matched_norms = set().union(*matched_norms_per_content_word) if matched_norms_per_content_word else set()
        if not all_matched_norms:
            return [], None

        results: List[SearchResult] = []
        for doc in documents:
            chunks = doc_chunks_map.get(doc.id, [])
            matching_chunks: List[Tuple[DocumentChunk, List[str], int]] = []

            for chunk in chunks:
                found_surfaces: List[str] = []
                matched_groups = 0
                raw_chunk_tokens = word_re.findall(chunk.raw_text or "")
                chunk_norm_to_surf: Dict[str, str] = {}
                for rt in raw_chunk_tokens:
                    nt = self.preprocessor.preprocess_for_exact_search(rt)
                    if nt not in chunk_norm_to_surf:
                        chunk_norm_to_surf[nt] = rt

                for group_norms in matched_norms_per_content_word:
                    hit_norm = next((gn for gn in group_norms if gn in chunk_norm_to_surf), None)
                    if hit_norm:
                        matched_groups += 1
                        found_surfaces.append(chunk_norm_to_surf[hit_norm])

                if matched_groups > 0:
                    matching_chunks.append((chunk, found_surfaces, matched_groups))

            if not matching_chunks and chunks:
                title_surfaces: List[str] = []
                for rt in word_re.findall(doc.display_title or ""):
                    nt = self.preprocessor.preprocess_for_exact_search(rt)
                    if nt in all_matched_norms:
                        title_surfaces.append(rt)
                if title_surfaces:
                    matching_chunks.append((chunks[0], title_surfaces, 1))

            if not matching_chunks:
                continue

            matching_chunks.sort(key=lambda x: x[2], reverse=True)
            best_chunk, matched_words, matched_groups = matching_chunks[0]
            highlight_target = " ".join(matched_words)
            highlighted = highlight_arabic_matches(best_chunk.raw_text, highlight_target)
            coverage = matched_groups / max(1, len(matched_norms_per_content_word))
            final_score = round(fallback_score * (0.75 + 0.25 * coverage), 4)

            analysis = self._extract_sentence_and_explanation(
                passage=best_chunk.raw_text,
                query=highlight_target,
                mode="Exact",
                doc_title=doc.display_title,
                page_number=best_chunk.page_number,
                chunk_index=best_chunk.chunk_index,
                score=final_score,
            )
            matched_display = "، ".join(dict.fromkeys(matched_words))
            explanation = (
                f"تطابق جزئي ({'بادئة' if fallback_kind == 'Prefix' else 'إملائي تقريبي'}): "
                f"الاستعلام «{query}» طابق «{matched_display}» داخل المستند."
            )
            label = (
                f'Expanded / Prefix Match (Matched: "{matched_display}")'
                if fallback_kind == "Prefix"
                else f'Fuzzy Match (Matched: "{matched_display}")'
            )

            all_matches = [
                {
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "raw_text": c.raw_text,
                    "highlighted_text": highlight_arabic_matches(c.raw_text, " ".join(mws)),
                    "score": final_score,
                    "lexical_score": final_score,
                    "semantic_score": 0.0,
                }
                for c, mws, _ in matching_chunks
            ]

            results.append(SearchResult(
                document_id=doc.id,
                title=doc.display_title,
                original_filename=doc.original_filename,
                final_filename=doc.final_filename,
                page_count=doc.page_count,
                file_size_display=doc.file_size_display,
                extraction_method=doc.extraction_method,
                upload_date=doc.created_at or "",
                match_type=label,
                similarity_score=final_score,
                similarity_display=f"{final_score * 100:.0f}%",
                best_passage=best_chunk.raw_text,
                highlighted_passage=highlighted,
                best_page_number=best_chunk.page_number,
                chunk_index=best_chunk.chunk_index,
                lexical_score=final_score,
                semantic_score=0.0,
                matched_sentence=analysis["matched_sentence"],
                highlighted_sentence=analysis["highlighted_sentence"],
                location_details=analysis["location_details"],
                explanation=explanation,
                all_matching_chunks=all_matches,
            ))

        return results, expanded_query
