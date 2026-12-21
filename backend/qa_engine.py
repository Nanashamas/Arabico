"""
ArabicDoc Intelligence - Pretrained Arabic BERT Extractive Question Answering Module
====================================================================================
Implements Retrieval-Augmented Extractive QA for Arabic PDFs:
  1. First retrieves top-k semantically relevant chunks via MiniLM-L12 embeddings.
  2. Passes (Arabic question, retrieved passage) into a lightweight pretrained Arabic
     Transformer QA model loaded together with its EXACT matching tokenizer.
  3. Extracts and highlights the exact answer span, page location, and document title.

Academic Course Principles Reflected (Week 7-8-9, Slide 58):
  - Rule 1 (Matching Tokenizer): Always loads AutoTokenizer.from_pretrained(model_name)
    paired strictly with AutoModelForQuestionAnswering.from_pretrained(model_name).
    Never invents a custom vocabulary.
  - Rule 5 (Start Small / CPU-Friendly): Uses a compact pretrained Arabic Transformer QA
    model (`ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA`, fallback `aubmindlab/bert-base-arabertv02-squad`)
    and lazy-loads it ONCE only when QA mode is triggered so CPU startup stays instant.
"""

import re
import html
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from backend.embedding_engine import EmbeddingEngine
from utils.arabic_utils import normalize_arabic_letters

logger = logging.getLogger(__name__)

# Lightweight pretrained Arabic BERT/ELECTRA QA models (paired with their exact matching tokenizers)
DEFAULT_ARABIC_QA_MODELS = [
    "ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA",
    "aubmindlab/bert-base-arabertv02-squad",
]


@dataclass
class QAAnswer:
    """Structured extractive QA answer linked back to its source PDF document and page."""
    answer_text: str
    highlighted_context: str
    document_id: int
    document_title: str
    page_number: int
    confidence_score: float       # Extractive span score (softmax logit confidence or sentence similarity)
    retrieval_similarity: float   # Cosine similarity of the retrieved chunk
    backend_used: str             # 'arabic_bert_qa' or 'extractive_semantic_fallback'
    model_name: str
    context_text: str


class ArabicBERTQAEngine:
    """
    Lazy-loaded singleton extractive QA engine for Arabic documents.
    Loads the pretrained Arabic QA Transformer + exact matching tokenizer only on first QA call.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_ARABIC_QA_MODELS[0],
        embedding_engine: Optional[EmbeddingEngine] = None
    ):
        self.model_name = model_name
        self.embedder = embedding_engine
        self._tokenizer = None
        self._model = None
        self._loaded = False
        self._using_neural_qa = False
        self._load_error: Optional[str] = None

    def load_model(self, allow_download: bool = True) -> None:
        """
        Lazy-load pretrained Arabic Transformer QA model and its EXACT matching tokenizer.
        Never called during app startup — only when user activates QA mode.
        """
        if self._loaded:
            return

        from transformers import AutoTokenizer, AutoModelForQuestionAnswering

        candidates = [self.model_name] + [m for m in DEFAULT_ARABIC_QA_MODELS if m != self.model_name]

        for candidate in candidates:
            try:
                logger.info(f"Loading pretrained Arabic QA model & matching tokenizer: {candidate}")
                # Try local cache first for instant load without network lag
                try:
                    self._tokenizer = AutoTokenizer.from_pretrained(candidate, local_files_only=True)
                    self._model = AutoModelForQuestionAnswering.from_pretrained(candidate, local_files_only=True)
                except Exception:
                    if not allow_download:
                        raise
                    self._tokenizer = AutoTokenizer.from_pretrained(candidate)
                    self._model = AutoModelForQuestionAnswering.from_pretrained(candidate)

                self._model.eval()
                self.model_name = candidate
                self._using_neural_qa = True
                self._loaded = True
                self._load_error = None
                logger.info(f"Arabic QA model '{candidate}' loaded successfully on CPU.")
                return
            except Exception as e:
                logger.warning(f"Could not load Arabic QA model '{candidate}': {e}")
                self._load_error = str(e)

        # Graceful offline/CPU fallback using extractive sentence-level semantic span selection
        self._loaded = True
        self._using_neural_qa = False
        logger.info("Using lightweight extractive semantic sentence QA fallback.")

    def get_status(self) -> Dict[str, Any]:
        """Return QA engine status for Settings / Diagnostics."""
        return {
            "model_name": self.model_name,
            "is_loaded": self._loaded,
            "using_neural_qa": self._using_neural_qa,
            "tokenizer_policy": "Exact matching pretrained tokenizer via AutoTokenizer.from_pretrained()",
            "load_note": self._load_error or ("Ready (lazy-loaded)" if not self._loaded else "Active on CPU")
        }

    def answer_from_passages(
        self,
        question: str,
        passages: List[Dict[str, Any]],
        top_k: int = 3,
        allow_download: bool = True
    ) -> Optional[QAAnswer]:
        """
        Extract the best answer span across the top-k retrieved chunks.
        Each item in `passages` should contain:
            document_id, title, page_number, text, similarity_score
        """
        clean_q = (question or "").strip()
        if not clean_q or not passages:
            return None

        self.load_model(allow_download=allow_download)
        top_passages = passages[:top_k]

        if self._using_neural_qa and self._model is not None and self._tokenizer is not None:
            best = self._run_neural_qa(clean_q, top_passages)
            if best is not None:
                return best

        return self._run_extractive_fallback(clean_q, top_passages)

    def _run_neural_qa(self, question: str, passages: List[Dict[str, Any]]) -> Optional[QAAnswer]:
        """Run pretrained Arabic BERT/ELECTRA extractive QA with exact matching tokenizer."""
        import torch

        best_answer: Optional[QAAnswer] = None
        best_combined_score = -1.0

        for item in passages:
            context = (item.get("text") or "").strip()
            if not context:
                continue

            try:
                inputs = self._tokenizer(
                    question,
                    context,
                    return_tensors="pt",
                    truncation="only_second",
                    max_length=384,
                    return_offsets_mapping=True
                )
                offset_mapping = inputs.pop("offset_mapping")[0].tolist()

                with torch.no_grad():
                    outputs = self._model(**inputs)
                    start_probs = torch.softmax(outputs.start_logits[0], dim=-1)
                    end_probs = torch.softmax(outputs.end_logits[0], dim=-1)

                # Mask question/CLS tokens using sequence_ids so answer comes strictly from context
                seq_ids = inputs.sequence_ids(0)
                context_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
                if not context_indices:
                    continue

                ctx_start, ctx_end = context_indices[0], context_indices[-1]
                best_span = None
                best_span_prob = 0.0

                # Top start candidates for fast CPU span search
                top_starts = torch.topk(start_probs[ctx_start : ctx_end + 1], k=min(8, ctx_end - ctx_start + 1)).indices
                for rel_s in top_starts.tolist():
                    s_idx = ctx_start + rel_s
                    max_e = min(ctx_end, s_idx + 45)
                    e_slice = end_probs[s_idx : max_e + 1]
                    rel_e = int(torch.argmax(e_slice).item())
                    e_idx = s_idx + rel_e
                    span_prob = float(start_probs[s_idx].item() * end_probs[e_idx].item())
                    if span_prob > best_span_prob:
                        best_span_prob = span_prob
                        best_span = (s_idx, e_idx)

                if not best_span or best_span_prob < 0.01:
                    continue

                char_start = offset_mapping[best_span[0]][0]
                char_end = offset_mapping[best_span[1]][1]
                span_text = context[char_start:char_end].strip()
                if len(span_text) < 2:
                    continue

                sim = float(item.get("similarity_score", 0.0))
                combined = 0.65 * best_span_prob + 0.35 * max(0.0, sim)

                if combined > best_combined_score:
                    best_combined_score = combined
                    highlighted = self._highlight_span(context, char_start, char_end)
                    best_answer = QAAnswer(
                        answer_text=span_text,
                        highlighted_context=highlighted,
                        document_id=int(item["document_id"]),
                        document_title=str(item["title"]),
                        page_number=int(item.get("page_number", 1)),
                        confidence_score=min(1.0, best_span_prob),
                        retrieval_similarity=sim,
                        backend_used="arabic_bert_qa",
                        model_name=self.model_name,
                        context_text=context
                    )
            except Exception as e:
                logger.warning(f"Neural QA inference error on passage: {e}")

        return best_answer

    def _run_extractive_fallback(self, question: str, passages: List[Dict[str, Any]]) -> Optional[QAAnswer]:
        """
        Lightweight CPU-safe extractive QA fallback:
        Splits top retrieved passages into sentences and ranks each sentence by semantic cosine
        similarity (via MiniLM-L12) + Arabic lexical overlap to extract the best answer sentence.
        """
        q_norm = normalize_arabic_letters(question)
        q_tokens = {w for w in q_norm.split() if len(w) > 1}

        q_vec = None
        if self.embedder is not None:
            try:
                q_vec = self.embedder.embed_query(question)
            except Exception:
                q_vec = None

        best_answer: Optional[QAAnswer] = None
        best_score = -1.0

        for item in passages:
            context = (item.get("text") or "").strip()
            if not context:
                continue
            sentences = [s.strip() for s in re.split(r"[\r\n]+|[.!?؟؛]+", context) if len(s.strip()) > 6]
            if not sentences:
                sentences = [context]

            sent_sims = None
            if q_vec is not None and self.embedder is not None:
                try:
                    s_vecs = self.embedder.embed_passages(sentences)
                    sent_sims = self.embedder.compute_cosine_similarity(q_vec, s_vecs)
                except Exception:
                    sent_sims = None

            for idx, sent in enumerate(sentences):
                s_norm = normalize_arabic_letters(sent)
                overlap = (
                    sum(1 for t in q_tokens if t in s_norm) / max(1, len(q_tokens))
                    if q_tokens else 0.0
                )
                sem_s = float(sent_sims[idx]) if sent_sims is not None and idx < len(sent_sims) else float(item.get("similarity_score", 0.0))
                score = 0.65 * max(0.0, sem_s) + 0.35 * overlap

                if score > best_score:
                    best_score = score
                    pos = context.find(sent)
                    highlighted = (
                        self._highlight_span(context, pos, pos + len(sent))
                        if pos >= 0 else html.escape(context)
                    )
                    best_answer = QAAnswer(
                        answer_text=sent,
                        highlighted_context=highlighted,
                        document_id=int(item["document_id"]),
                        document_title=str(item["title"]),
                        page_number=int(item.get("page_number", 1)),
                        confidence_score=min(1.0, max(0.0, score)),
                        retrieval_similarity=float(item.get("similarity_score", 0.0)),
                        backend_used="extractive_semantic_fallback",
                        model_name=f"{self.model_name} (MiniLM extractive fallback)",
                        context_text=context
                    )

        return best_answer

    @staticmethod
    def _highlight_span(context: str, start: int, end: int) -> str:
        """Safely HTML-escape context and wrap the extracted answer span in <mark> tags."""
        before = html.escape(context[:start])
        answer = html.escape(context[start:end])
        after = html.escape(context[end:])
        return f'{before}<mark class="qa-answer-highlight">{answer}</mark>{after}'
