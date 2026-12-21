# Arabico (ArabicDoc Intelligence) — Technical Documentation & 5-Minute Presentation Guide

> **Scope & Accuracy Notice:** Every architectural detail, mathematical formula, hyperparameter, source file, function name, and evaluation metric in this document is verified directly from the current repository implementation and saved evaluation artifacts. Implemented capabilities are explicitly separated from proposed future enhancements. No API keys, credentials, or private user data are included.

---

## 1. Project Problem, Objectives, and Proposed Solution

### 1.1 Problem Statement
Arabic organizations, researchers, and students frequently work with heterogeneous Arabic PDFs and photographed/scanned images:
- **Mixed digital and scanned PDFs:** Many Arabic documents are image-only scans or contain a mix of digital text and scanned pages where standard text search fails completely.
- **Arabic orthographic & morphological complexity:** Standard literal search misses valid matches due to diacritics (*tashkeel*), elongations (*tatweel*), letter variants (`أ / إ / آ / ا`, `ة / ه`, `ى / ي`), and morphological affixes (e.g., `سفر` vs. `سفرنا`, `صديق` vs. `صديقاتها`).
- **Generic filenames:** Uploaded files often carry uninformative names (`scan_001.pdf`, `image.jpg`) instead of the document's true internal Arabic title.
- **Keyword-only limitations:** Literal keyword search cannot retrieve paraphrased ideas or answer inferential/analytical questions grounded strictly in uploaded documents without hallucination.

### 1.2 Project Objectives
1. Automatically extract Arabic text from both text-based PDFs (direct extraction) and scanned PDFs/images (Arabic OCR), including mixed documents.
2. Automatically detect the real internal Arabic title from document content, allow user confirmation, and safely rename stored files with duplicate/character sanitization.
3. Provide three complementary Arabic retrieval modes: **Exact Search**, **Semantic Search** (dense multilingual embeddings + cosine similarity), and **Hybrid Search** (lexical-semantic fusion).
4. Fine-tune a lightweight multilingual Transformer retriever (`paraphrase-multilingual-MiniLM-L12-v2`) on real Arabic reading-comprehension data and quantify retrieval gains objectively.
5. Build a grounded **Retrieval-Augmented Generation (RAG)** assistant supporting Arabic Q&A, contextual reasoning, and summarization with page-level citations and strict refusal when evidence is insufficient.
6. Deliver a clean, bilingual (**EN / AR** with RTL/LTR support), commercial-grade web application backed by persistent local storage.

### 1.3 Proposed Solution — **Arabico**
**Arabico** is an end-to-end, Arabic-first AI document intelligence web application built on **Python + Streamlit + SQLite + PyMuPDF + Tesseract/WinOCR + Fine-Tuned MiniLM-L12 + Grounded RAG (Opt-in Gemini API with Local Ollama Qwen2.5-3B fallback)**.

---

## 2. Suggested 5-Minute Presentation Pacing Guide

| Time | Section | Key Points to Highlight |
| :--- | :--- | :--- |
| **0:00 – 0:45** | **Problem & Vision** | Arabic PDFs (digital + scanned), orthographic ambiguity, semantic gap, and Arabico's unified upload → OCR → search → grounded AI Q&A solution. |
| **0:45 – 1:45** | **Ingestion, OCR & Chunking** | PyMuPDF direct extraction + OpenCV/Tesseract Arabic OCR fallback (`300 DPI`), automatic Arabic title extraction & safe file renaming, `150`-word sliding-window chunking (`35`-word overlap) with page provenance. |
| **1:45 – 2:45** | **MiniLM Fine-Tuning & Search** | `paraphrase-multilingual-MiniLM-L12-v2` (`384-d`), fine-tuned with `MultipleNegativesRankingLoss` on ARCD + Arabic Wikipedia (`Recall@1: 47.16% → 60.80%`, `+13.64 pp`; `MRR@10: 0.5681 → 0.7071`). Exact (strict whole-word), Semantic (cosine similarity, `τ = 0.30`), and Hybrid (`α = 0.60`). |
| **2:45 – 3:45** | **Grounded RAG & Dual LLM** | End-to-end RAG pipeline, single-document bounded context fallback (`full_document` / `sampled_document`), opt-in Gemini API (`gemini-3.1-flash-lite`, `~1.17s` avg) + local offline Ollama `qwen2.5:3b` fallback, strict refusal on out-of-scope queries. |
| **3:45 – 4:45** | **Live Demo Flow** | Login (`EN`/`AR`) → Home Hero & Pill Composer → Upload/OCR → Exact vs. Semantic/Hybrid Search → Ask AI with source jump → Split Document Viewer → Collapsed Diagnostics. |
| **4:45 – 5:00** | **Limitations & Future Work** | Honest discussion of 3B local model ceiling, Free-Tier cloud privacy trade-off, and roadmap (hybrid re-ranking, larger local models, OCR layout parsing). |

---

## 3. Implemented Website Features & User Flow

### 3.1 Implemented Features (Current Production Code)
1. **Authentication (`frontend/auth_page.py`, `backend/auth_service.py`):**
   - Split-screen bilingual (`EN`/`AR`) Sign In & Create Account interface.
   - Local SQLite persistence with salted **PBKDF2-HMAC-SHA256** (`260,000` iterations, `16`-byte random salt, constant-time `hmac.compare_digest`) and `14`-day session tokens persisted across refreshes via `st.query_params["session"]`.
2. **Home Landing Experience (`_render_dashboard_view()` in `frontend/chat_workspace.py`):**
   - Two-column bilingual hero (`RTL` in Arabic, `LTR` in English) with illustrative document-to-AI workflow preview and primary upload CTA.
   - Three feature cards (*Smart Upload & OCR*, *Exact & Semantic Search*, *AI-Powered Q&A & Summaries*).
   - Inline rounded ChatGPT-style pill composer with `+` file uploader, mode selector (`Hybrid`, `Semantic`, `Exact`, `Ask AI`), and clickable quick prompts.
3. **Navigation Sidebar (`_render_sidebar()` in `frontend/chat_workspace.py`):**
   - `+ New Chat / Upload`, `Home`, searchable **Quick Documents** list with active highlight, extraction-method badges (`Direct Text`, `Arabic OCR`, `Hybrid (Direct + OCR)`), page/size metadata, and per-document action buttons (Scope, Open Viewer, Download, Two-step Delete).
   - User account footer, `EN`/`AR` language toggle, Logout, and collapsed `Admin / Diagnostics` menu.
4. **Two-Stage Upload & Title Confirmation (`backend/document_service.py`):**
   - Accepts PDFs and images (`pdf`, `png`, `jpg`, `jpeg`, `webp`, `bmp`, `tiff`).
   - **Stage 1 (`stage_1_analyze()`):** Extracts text/OCR, scores Arabic title candidates, previews extracted text and detected title.
   - **Stage 2 (`stage_2_confirm_and_save()`):** Sanitizes invalid filename characters (`\ / : * ? " < > |`), handles duplicate filenames (`_2`, `_3`, ...), stores file, writes pages/chunks/embeddings to SQLite + `.npy`, and activates document scope.
5. **Conversational Assistant & Rich Search Workspace (`_render_assistant_main()` in `frontend/chat_workspace.py`):**
   - Chronological thread with compact rounded white user bubbles and open editorial AI reading areas featuring Arabico's burgundy **`ع`** avatar, model/latency badges, clickable page-jump source pills, and collapsed technical prompt/context diagnostics.
   - Sticky bottom composer with mode selector, inline upload toggle, `Search` (instant retrieval) and `Ask AI` (grounded RAG generation) actions.
   - Search results support Grid/Cards, Table View, and Split PDF View, with sorting, similarity threshold slider, extraction/match-type filters, within-results keyword filter, pagination, and `"Did you mean...?"` query suggestions.
6. **Split-Screen Document Viewer (`_render_pdf_and_text_viewer()` in `frontend/chat_workspace.py`):**
   - Side-by-side rendered PDF page / original image preview (`frontend/components/pdf_viewer.py` via PyMuPDF) alongside selectable RTL extracted Arabic text, page navigation, download, and delete.
7. **Multi-Document AI Assistant & Diagnostics (`frontend/ai_assistant_page.py`, `frontend/settings_workspace.py`):**
   - Dedicated multi-document Q&A/comparison view, 4 summary modes (`short`, `detailed`, `bullet_points`, `section_by_section`), and collapsed academic diagnostics/health panel.

---

## 4. Complete System Architecture & Data Flow

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Streamlit + Custom CSS)                   │
│  app.py ─► auth_page.py (Sign In / Sign Up)                                │
│         ─► chat_workspace.py (Home, Sidebar, Chat/Search, Split Viewer)    │
│         ─► ai_assistant_page.py / settings_workspace.py (Collapsed Admin)  │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼                                                               ▼
┌────────────────────────────────────┐   ┌────────────────────────────────────┐
│     INGESTION & INDEXING PIPELINE  │   │     SEARCH & GROUNDED RAG ENGINE   │
│  document_service.py               │   │  search_engine.py                  │
│   ├─ pdf_processor.py (PyMuPDF)    │   │   ├─ Exact (Strict Whole-Word)     │
│   ├─ ocr_engine.py (OpenCV +       │   │   ├─ Semantic (MiniLM Cosine Sim)  │
│   │    Tesseract 'ara' / WinOCR)   │   │   ├─ Hybrid (α=0.60 Sem + 0.40 Lex)│
│   ├─ title_extractor.py            │   │   └─ Prefix/Fuzzy Vocab Fallback   │
│   ├─ file_manager.py (Safe Rename) │   │  rag_engine.py                     │
│   ├─ text_preprocessor.py          │   │   ├─ Top-K Chunk Retrieval         │
│   ├─ chunking.py (150w / 35w ovlp) │   │   ├─ Single-Doc Context Fallback   │
│   └─ embedding_engine.py (384-d)   │   │   ├─ Grounded Prompt + Chat Memory │
└──────────────────┬─────────────────┘   │   └─ Tiered LLM Dispatch:          │
                   │                     │      1. Opt-in Gemini API          │
                   ▼                     │      2. Local Ollama (qwen2.5:3b)  │
┌────────────────────────────────────┐   │      3. Cached HF Qwen2.5-0.5B     │
│      PERSISTENT STORAGE LAYER      │   │      4. Grounded Extractive Synth. │
│  storage/arabic_doc.db (SQLite)    │◄──┘                                    │
│  storage/pdfs/<renamed_title>.pdf  │                                        │
│  storage/embeddings/doc_<id>.npy   │                                        │
│  models/arabic_minilm_finetuned/   │                                        │
└────────────────────────────────────┘                                        │
```

---

## 5. OCR Engine & Arabic Text Preprocessing

### 5.1 Hybrid Direct PDF Extraction & Scanned Page Detection
- **Files:** `backend/pdf_processor.py`, `backend/ocr_engine.py`, `config/settings.py`.
- Every PDF page is first inspected with **PyMuPDF (`pymupdf`)**.
- A page is flagged as **scanned / image-based** if its extracted text has fewer than `MIN_PAGE_TEXT_CHARS = 30` usable characters or falls below `MIN_PAGE_ARABIC_RATIO = 0.25`.
- Scanned pages are rendered at **`OCR_DPI = 300`** and routed to the OCR engine; mixed PDFs record per-page extraction methods (`direct` vs. `ocr`) and document-level method (`direct`, `ocr`, or `mixed`).

### 5.2 Dual-Engine Arabic OCR & OpenCV/Pillow Image Preprocessing
- **File:** `backend/ocr_engine.py` (`ArabicOCREngine`).
- **Primary Engine:** **Tesseract OCR** (`pytesseract`) using bundled project `tessdata/ara.traineddata` (`--oem 1` LSTM engine, `DEFAULT_OCR_LANG = "ara"`, fallback `"ara+eng"`).
- **Secondary Engine:** **Windows Native OCR** (`winocr`, `ar-SA`) fallback if Tesseract Arabic is unavailable.
- **Image Preprocessing Pipeline** (for scanned PDFs and uploaded `PNG/JPG/JPEG/WEBP/BMP/TIFF` images):
  1. EXIF auto-orientation (`ImageOps.exif_transpose`) and alpha-to-white compositing.
  2. Smart upscaling (`LANCZOS` / bicubic) for low-resolution images.
  3. Grayscale conversion and gentle Non-Local Means denoising (OpenCV `cv2` when available).
  4. **CLAHE** local contrast enhancement + mild sharpening.
  5. Adaptive Gaussian thresholding pass for faint or photographed Arabic pages.
  6. White border padding for accurate Arabic edge-glyph recognition.
  7. Multi-pass Arabic linguistic quality scoring to preserve RTL reading order and line breaks.

### 5.3 Dual-Track Arabic Text Preprocessing
- **Files:** `backend/text_preprocessor.py` (`ArabicTextPreprocessor`), `utils/arabic_utils.py`.
- **Track 1 — Embedding Normalization (`preprocess_for_embedding()`):**
  - Strips Arabic diacritics (*tashkeel*) and *tatweel* (`ـ`), applies Unicode NFKC normalization, cleans OCR control noise, and **preserves natural letter distinctions** (`normalize_letters=False`) so the pretrained MiniLM tokenizer retains full lexical nuance.
- **Track 2 — Exact/Lexical Normalization (`preprocess_for_exact_search()`):**
  - Strips diacritics and *tatweel*, applies Unicode normalization, and normalizes orthographic variants (`أ / إ / آ → ا`, `ة → ه`, `ى → ي`) so spelling variations match cleanly.
- **Original Raw Text Preservation:** `raw_text` is always stored untouched for UI display, RTL rendering, and keyword highlighting.

---

## 6. Tokenization & Chunking Strategy

### 6.1 Sliding-Window Page-Provenance Chunking
- **File:** `backend/chunking.py` (`ArabicChunker.chunk_document_pages()`, `_split_into_sentences()`, `_create_overlapping_chunks()`).
- **Parameters (`config/settings.py`):**
  - `CHUNK_SIZE_WORDS = 150` (~400–600 Arabic characters per passage)
  - `CHUNK_OVERLAP_WORDS = 35` (capped at `len(current_words) // 2` to prevent boundary information loss)
  - `MIN_CHUNK_WORDS = 15` (short trailing residues are merged into the previous chunk on the same page)
- **Sentence-Aware Segmentation:** Splits each page on Arabic/Latin punctuation and newlines (`SENTENCE_SPLIT_REGEX = r"([.؟!؛\n]+)"`) before packing words into overlapping windows.
- **Exact Page Provenance:** Chunking runs page-by-page so every `DocumentChunk` stores its exact `document_id`, `page_number`, `chunk_index`, `raw_text`, `clean_text`, `word_count`, and `char_count`.

### 6.2 Transformer Subword Tokenization
- Uses the **exact matching SentencePiece/XLM-RoBERTa subword tokenizer** bundled with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`max_seq_length = 128` during fine-tuning), ensuring zero vocabulary mismatch between pretraining, fine-tuning, and inference.

---

## 7. Embedding Model, MiniLM Architecture & Fine-Tuning Methodology

### 7.1 Base Model & Vector Representation
- **File:** `backend/embedding_engine.py` (`EmbeddingEngine`).
- **Base Pretrained Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  - **Architecture:** 12-layer multilingual MiniLM Transformer (~118M parameters), distilled from multilingual teachers, supporting 50+ languages including Arabic.
  - **Pooling & Normalization:** Mean pooling over token hidden states followed by L2 unit-vector normalization.
  - **Output Dimension:** **`EMBEDDING_DIM = 384`** (`float32` vectors, `1,536` bytes per chunk).
- **Process-Wide Singleton Cache (`_SHARED_MODEL_CACHE`):** Loads the fine-tuned checkpoint (`models/arabic_minilm_finetuned/`) **once** in RAM on CPU and reuses it across Streamlit reruns and queries, keeping retrieval latency well under `100 ms`.

### 7.2 Training Dataset Preparation
- **File:** `training/prepare_arabic_corpus.py`.
- **Sources (Hugging Face `datasets`):**
  1. **ARCD (`hsseinmz/arcd`):** Arabic Reading Comprehension Dataset (Arabic Wikipedia passages paired with human-authored Arabic questions).
  2. **Arabic Wikipedia (`wikimedia/wikipedia`, `20231101.ar`):** Streamed clean Arabic articles (`length > 300` chars) for corpus diversity.
- **Corpus & Zero-Leakage Splits (`training/data/`, `data/training_docs/`):**
  - Cleaned corpus documents saved: **`810`** Arabic documents in `data/training_docs/`.
  - Context-grouped splits (zero passage overlap across splits, `seed=42`):
    - **Train (`train_pairs.jsonl`):** `1,391` `(query, positive_passage)` pairs (`160` pairs used in the fast CPU fine-tuning run recorded in `training_history.json`).
    - **Validation (`val_pairs.jsonl`):** `176` queries.
    - **Test (`test_pairs.jsonl`):** `176` queries over `81` unique passages.

### 7.3 Fine-Tuning Loss Function & Hyperparameters
- **Files:** `training/train_retriever.py`, `training/reports/training_history.json`.
- **Loss Function:** **`MultipleNegativesRankingLoss` (MNRL)** — contrastive in-batch negatives loss:
  $$\mathcal{L}_{\text{MNRL}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(\text{sim}(q_i, p_i) / \tau)}{\sum_{j=1}^{B} \exp(\text{sim}(q_i, p_j) / \tau)}$$
  where $(q_i, p_i)$ is a matched Arabic query-passage pair and $\{p_j\}_{j \neq i}$ are in-batch negatives.
- **Verified Training Hyperparameters (`training/reports/training_history.json`):**
  - **Learning Rate:** `2e-5` (AdamW)
  - **Warmup Ratio:** `0.10` (linear warmup)
  - **Weight Decay:** `0.01`
  - **Batch Size:** `8`
  - **Epochs:** `2` (best checkpoint saved at Epoch `2` via validation monitoring)
  - **Max Sequence Length:** `128` tokens
  - **Device & Total Time:** CPU, `157.07 s` (`~2.6 min`)
  - **Saved Checkpoint:** `models/arabic_minilm_finetuned/` (automatically loaded by `EmbeddingEngine` via `LOCAL_EMBEDDING_MODEL_DIR`).

---

## 8. Exact, Semantic, and Hybrid Search Algorithms & Formulas

All three search modes are implemented in `backend/search_engine.py` (`SearchEngine.search()`), with native pre-filtering by `scope_doc_id` / `scope_doc_ids` before scoring chunks.

### 8.1 Mode 1 — Exact Search (`_exact_search()`)
- **Strict Whole-Word Token Matching:** Lightly normalizes both query and chunk text (`preprocess_for_exact_search()`), splits into Unicode/Arabic word tokens (`[\u0621-\u064A0-9A-Za-z]+`), and requires exact token membership (no substring or prefix/suffix inflation — e.g., `"ام"` does **not** match `"امي"`, and `"زوج"` does **not** match `"اتزوج"`).
- Multi-word queries require the exact normalized token sequence.
- Returns highlighted matching passages and exact page numbers.

### 8.2 Mode 2 — Semantic Search (`_semantic_search()`)
- Embeds the cleaned topic query $\mathbf{q} \in \mathbb{R}^{384}$ and compares against stored L2-normalized chunk vectors $\mathbf{d}_i \in \mathbb{R}^{384}$ using **Cosine Similarity**:
  $$\text{sim}(\mathbf{q}, \mathbf{d}_i) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\|_2 \, \|\mathbf{d}_i\|_2}$$
- **Relevance Floor:** `DEFAULT_SIMILARITY_THRESHOLD = 0.30` (queries scoring `< 0.30` are rejected so unrelated documents are never returned).
- **Important Academic Note:** Displayed similarity percentages represent geometric cosine similarity levels in $[-1, 1]$, **not** statistical probabilities.
- **Generalized Prefix / Fuzzy Fallback (`_prefix_fuzzy_fallback()`, `_get_vocab_index()`):** When a user types a partial Arabic word or minor typo (e.g., `"الزوا"`, `"القاه"`, `"صديق"`) that scores `< 0.30` in Semantic or Hybrid mode, an in-memory normalized vocabulary index dynamically finds prefix matches (`len >= 2`, excluding Arabic stopwords) or fuzzy matches (`difflib`, `cutoff = 0.78`, `len >= 3`), expands the query transparently, highlights the matched sentence, and surfaces a clickable `"Did you mean...?"` suggestion without lowering the `0.30` threshold for unrelated topics.

### 8.3 Mode 3 — Hybrid Search (`_hybrid_search()`)
- Fuses dense semantic similarity with Arabic-normalized lexical overlap:
  $$\text{HybridScore}(q, d) = \alpha \cdot S_{\text{semantic}}(q, d) + (1 - \alpha) \cdot S_{\text{lexical}}(q, d)$$
  with default weighting **`α = 0.60`** (`60%` Semantic + `40%` Lexical, configurable via `DEFAULT_HYBRID_ALPHA`).
- **Relevance Gate:** A chunk is retained if `lex_score >= 0.45`, OR `sem_score >= max(threshold, 0.30)`, OR `hybrid >= threshold`. Pure Arabic stopword-only queries (e.g., `"من"`, `"في"`) are guarded to return `0` hits.

---

## 9. RAG Architecture, Context Management & Dual LLM Integration

- **File:** `backend/rag_engine.py` (`ArabicRAGEngine`).

### 9.1 End-to-End Grounded RAG Pipeline
```text
User Question
  ─► 1. Intent Detection (QA / Summarization / Multi-Doc Comparison)
  ─► 2. Top-K Chunk Retrieval (MiniLM-L12 Cosine Similarity, top_k=3–4, τ=0.30)
  ─► 3. Single-Document Context Fallback (if 0 chunks retrieved & single doc scoped):
        ├─ full_document    (≤ 2,600 chars: complete document text sent untruncated)
        ├─ sampled_document (> 2,600 chars: balanced beginning/middle/end pages + explicit partial-coverage notice)
        └─ empty_text       (dedicated insufficient-OCR notice)
  ─► 4. Grounded Prompt Construction (build_grounded_prompt())
        ├─ Untrusted-source-data prompt-injection guard
        ├─ Evidence-based inference rules (explicit facts vs. supported inferences vs. unknown)
        ├─ Narrator / quoted speaker / external author distinction
        └─ Bounded conversation memory (last 4 messages / 2 turns, 220 chars max each, scoped per doc)
  ─► 5. Tiered Generative LLM Dispatch (_invoke_llm())
  ─► 6. Grounded Answer + Page Citations + Collapsed Prompt Inspector
```
- **Multi-Document Guardrail:** When searching across multiple documents (`All Documents` with `> 1` doc) and retrieval returns `0` chunks above `0.30`, the engine strictly returns `"لم يتم العثور على مستندات ذات صلة بهذا الموضوع."` without leaking unrelated documents.

### 9.2 Tiered LLM Integration (Opt-in Gemini API + Local Qwen Fallback)
1. **Tier 1 — Opt-in Cloud Provider (Google Gemini REST API):**
   - Strictly opt-in: enabled **only** when both `GEMINI_API_KEY` and `ARABICO_ENABLE_GEMINI=1` environment variables are set.
   - API key is transmitted exclusively via the `x-goog-api-key` HTTP header (never in URLs, logs, or UI).
   - Dynamic model discovery (`list_available_gemini_models()`, `_detect_gemini_model()`) queries `/v1beta/models` and selects a verified official Flash model (currently **`gemini-3.1-flash-lite`** on the active account; supports optional `GEMINI_MODEL` override).
   - Zero new Python SDK dependencies (uses stdlib `urllib.request`).
   - Gracefully catches `HTTP 401/403`, `429` (rate limit/free quota), `404`, `5xx`, and timeouts, falling back automatically to Tier 2.
2. **Tier 2 — Primary Local Offline Provider (Ollama `qwen2.5:3b`):**
   - Connects to local Ollama (`http://127.0.0.1:11434/api/chat`), `Q4_K_M` quantized (`1.9 GB` disk, `2.1 GB` VRAM on RTX 3050 6GB), `num_ctx = 2048`, `num_predict <= 320`, `temperature = 0.1`, `keep_alive = "15m"`.
3. **Tier 3 — Secondary Local CPU Fallback (`Qwen/Qwen2.5-0.5B-Instruct`):**
   - Cached in `bfloat16` via `_SHARED_HF_LLM_CACHE` if Ollama is unavailable.
4. **Tier 4 — Instant Deterministic Fallback (`_generate_grounded_fallback()`):**
   - Strictly grounded extractive Arabic synthesis (`< 0.1 s`) with cross-document guards when no generative LLM is available or when Fast Extractive Mode is selected.

### 9.3 Conversation Memory
- Stored per document scope in `st.session_state["chat_threads"][scope_id]` (`frontend/chat_workspace.py`).
- Switching documents isolates conversation threads so history from Document A never contaminates Document B.
- `_execute_search_and_qa()` passes at most the last `4` messages (`2` user/assistant Q&A turns) into `rag_engine.answer_and_explain(..., chat_history=...)`, explicitly labeled inside the prompt as follow-up context only (never treated as verified document evidence).

---

## 10. Database & Storage Architecture

- **Files:** `database/schema.sql`, `database/db_manager.py`, `database/models.py`, `backend/file_manager.py`.
- **SQLite Database (`storage/arabic_doc.db`) — 6 Relational Tables with `FOREIGN KEY ... ON DELETE CASCADE`:**
  1. `documents`: `id`, `original_filename`, `extracted_title`, `confirmed_title`, `final_filename`, `file_path`, `page_count`, `file_size_bytes`, `extraction_method` (`direct | ocr | mixed`), `processing_status`, `has_ocr`, `ocr_page_count`, `full_text`, timestamps.
  2. `pages`: per-page `original_text`, `normalized_text`, `extraction_method` (`direct | ocr`), linked to `documents(id)`.
  3. `document_chunks`: `page_number`, `chunk_index`, `raw_text`, `clean_text`, `word_count`, `char_count`, `embedding_index`, and serialized `float32` `embedding` (`BLOB`), linked to `documents(id)`.
  4. `search_queries`: analytics log (`query_text`, `search_mode`, `results_count`, `execution_time_ms`).
  5. `users`: `id`, `full_name`, `email` (`UNIQUE`), salted PBKDF2 `password_hash`.
  6. `user_sessions`: `token` (`PRIMARY KEY`), `user_id`, `expires_at` (`14`-day TTL).
- **File & Vector Persistence:**
  - `storage/pdfs/`: Safely renamed PDF/image files matching confirmed Arabic titles.
  - `storage/embeddings/doc_<id>.npy`: Cached NumPy float32 embedding matrices alongside SQLite `BLOB` backups for fast matrix-vector cosine similarity.

---

## 11. Evaluation Metrics & Actual Measured Results

### 11.1 Retriever Fine-Tuning Evaluation (Held-Out Test Set: `176` Queries, `81` Passages)
Source: `training/reports/baseline_metrics.json`, `training/reports/finetuned_metrics.json`, `training/reports/training_history.json`.

| Metric | Baseline (`paraphrase-multilingual-MiniLM-L12-v2`) | Fine-Tuned (`models/arabic_minilm_finetuned`, Epoch 2) | Improvement |
| :--- | :---: | :---: | :---: |
| **Recall@1** | `47.16%` (`0.4716`) | **`60.80%`** (`0.6080`) | **`+13.64 pp`** |
| **Recall@3** | `65.34%` (`0.6534`) | **`77.84%`** (`0.7784`) | **`+12.50 pp`** |
| **Recall@5** | `68.75%` (`0.6875`) | **`84.09%`** (`0.8409`) | **`+15.34 pp`** |
| **MRR@10** | `0.5681` | **`0.7071`** | **`+0.1390`** |
| **Corpus Encode Time** | `8.04 s` | **`3.93 s`** | `-51.1%` |
| **Avg Query Latency** | `12.99 ms` | `27.05 ms` | Still `< 30 ms` |

- **Validation Progression across Epochs (`val_pairs.jsonl`, `176` queries):**
  - Epoch 0 (Baseline): `Val Recall@1 = 63.07%`, `Val MRR@10 = 0.6961`
  - Epoch 1 (`train_loss = 0.4419`, `73.14 s`): `Val Recall@1 = 63.64%`, `Val MRR@10 = 0.7300`
  - Epoch 2 (`train_loss = 0.2605`, `71.84 s`): **`Val Recall@1 = 65.91%`**, **`Val Recall@5 = 86.36%`**, **`Val MRR@10 = 0.7475`** (Best checkpoint saved)

### 11.2 Generative LLM Evaluation (Measured Live Results)

| Provider & Model | Avg Latency | Arabic Quality & Grounding (Observed) | Language Leakage |
| :--- | :---: | :--- | :--- |
| **Opt-in Gemini API (`gemini-3.1-flash-lite`)** *(Synthetic Arabic test suite, 5 categories)* | **`1.17 s`** (`0.69–1.91 s`) | **5/5 accurate:** exact facts & quotes, explicit 3-way separation (explicit vs. inferred vs. undetermined), fluent 2-sentence MSA summary, clean out-of-scope refusal. | **None** (`0` CJK / English leaks) |
| **Local Ollama (`qwen2.5:3b` Q4_K_M on RTX 3050 6GB)** *(Measured on Doc 57 + unseen docs)* | `1.3–4.7 s` (`100% GPU`) | Good on clean factual prose and summaries, but struggles with subtle Arabic morphological/contextual inference and occasionally drops compound answers or hallucinates under OCR noise. | **Occasional** Chinese clause leakage on refusal prompts |
| **Local CPU Fallback (`Qwen2.5-0.5B-Instruct`)** | `~12+ s` (CPU) | Basic Arabic only; prone to repetition and factual drift; retained strictly as tertiary fallback. | Occasional |

### 11.3 Automated Software & UI Regression Verification
- **`unittest` Regression Suites (`tests/test_rag_engine.py`, `tests/test_relevance_and_summarization.py`, `tests/test_ai_document_assistant.py`):** **20 / 20 tests passing** covering Exact/Semantic/Hybrid relevance, multi-topic isolation, 4 summary modes, map-reduce summarization, and clean UI rendering (zero raw HTML in Markdown).
- **UI & Upload Flow Verification (Streamlit `AppTest`):** Verified multi-turn duplicate-key stability, source navigation callbacks, scope switching, and end-to-end Home upload → Stage 1/2 indexing → automatic document scope activation.

---

## 12. Technical Challenges, Implemented Solutions, Limitations & Future Work

### 12.1 Challenges & Implemented Solutions
1. **19-Second Search Delay on Reruns:** Resolved by introducing the process-wide `_SHARED_MODEL_CACHE` singleton in `backend/embedding_engine.py`, dropping warm search latency from `~19,155 ms` to `< 100 ms`.
2. **Inferential Questions Blocked by Similarity Gate (`0.00 s` Generation):** Questions like *"ما هو جنس الكاتب؟"* scored `0.06–0.18 < 0.30` in cosine retrieval and early-terminated before calling the LLM. Resolved by adding `_build_single_doc_context_chunks()` (`full_document` / `sampled_document`) for single-document Ask AI queries while preserving the strict `0.30` multi-document gate.
3. **Exact Search False Positives on Substrings:** Resolved by strict whole-word normalized token matching in `_exact_search()`, while keeping morphological/prefix/fuzzy expansion isolated to Semantic and Hybrid modes.
4. **Local 3B Model Arabic Reasoning Ceiling & CJK Leakage:** Isolated via controlled A/B/C and direct-Ollama benchmarks; resolved via strictly opt-in Google Gemini REST integration (`gemini-3.1-flash-lite`) with automatic fallback to local `qwen2.5:3b`.
5. **Streamlit Multi-Turn Duplicate Widget Keys & Raw HTML Rendering:** Resolved by scoping source-button keys with `(scope_id, turn_idx, doc_id, page_number, idx)` and rendering all HTML blocks via `st.html(...)` instead of indented `st.markdown(...)`.

### 12.2 Current Limitations (Honest Assessment)
- **Cloud Free-Tier Privacy:** Using Gemini's Free Tier transmits retrieved text excerpts to Google (where Free-Tier data may be reviewed to improve models). Confidential documents should only be processed in local-only mode (`ARABICO_ENABLE_GEMINI=0`) or on a paid/Vertex AI tier.
- **Local Offline 3B Ceiling:** When offline (`qwen2.5:3b` fallback), subtle Arabic inference and noisy OCR passages can still produce occasional inaccuracies or rare Chinese refusal tokens.
- **Long Unmatched Documents (`> 2,600` chars):** When vector retrieval returns `0` chunks on a very long single document, `sampled_document` passes representative beginning/middle/end pages (with an explicit notice) rather than every middle page.
- **OCR Sensitivity on Degraded Scans:** Low-contrast or skewed handwritten/photographed Arabic pages can still introduce minor character typos.

### 12.3 Proposed Future Improvements (Not Yet Implemented)
- **Cross-Encoder Arabic Reranker:** Add a lightweight second-stage multilingual cross-encoder to rerank top-10 candidate chunks before RAG context construction.
- **Layout-Aware Arabic OCR & Deskewing:** Integrate automatic perspective correction, table-structure detection, and multi-column Arabic layout analysis.
- **Larger Local Arabic-Specialized Models:** Support 7B–9B Arabic-tuned local models (e.g., `qwen2.5:7b`, `gemma3:4b/12b`, or Jais/Allam GGUF variants) on higher-VRAM hardware for high-accuracy offline reasoning.
- **Streaming Token Responses & Export:** Stream LLM answers token-by-token and add one-click PDF/Word export of grounded Arabic summaries and cited answers.

---

## 13. Key Source Files & Function Reference

| File Path | Responsibility | Key Classes & Functions |
| :--- | :--- | :--- |
| `app.py` | Application entry point, CSS loading, session restore, routing | `main()` |
| `config/settings.py` | Central paths, OCR/chunking/search/RAG thresholds & defaults | `LOCAL_EMBEDDING_MODEL_DIR`, `DEFAULT_SIMILARITY_THRESHOLD`, `DEFAULT_HYBRID_ALPHA`, `CHUNK_SIZE_WORDS` |
| `backend/document_service.py` | Two-stage ingestion orchestration | `DocumentService.stage_1_analyze()`, `stage_2_confirm_and_save()`, `process_and_ingest_document()` |
| `backend/pdf_processor.py` | Direct PDF text extraction & scanned-page detection | `PDFProcessor.extract_pdf()` |
| `backend/ocr_engine.py` | OpenCV/Pillow preprocessing + Tesseract (`ara`) / WinOCR | `ArabicOCREngine.extract_text_from_image()`, `_preprocess_image_variants()` |
| `backend/title_extractor.py` | Internal Arabic title discovery & candidate scoring | `ArabicTitleExtractor.extract_title()` |
| `backend/file_manager.py` | Safe filename sanitization & duplicate-safe storage | `FileManager.save_file()`, `sanitize_filename()` |
| `backend/text_preprocessor.py` | Dual-track Arabic cleaning & normalization | `ArabicTextPreprocessor.preprocess_for_embedding()`, `preprocess_for_exact_search()` |
| `backend/chunking.py` | Sentence-aware sliding-window chunking with page provenance | `ArabicChunker.chunk_document_pages()`, `_create_overlapping_chunks()` |
| `backend/embedding_engine.py` | Singleton MiniLM-L12 loader, 384-d embeddings & cosine similarity | `EmbeddingEngine.load_model()`, `embed_passages()`, `embed_query()`, `compute_cosine_similarity()` |
| `backend/search_engine.py` | Exact, Semantic, Hybrid search + prefix/fuzzy vocab fallback | `SearchEngine.search()`, `_exact_search()`, `_semantic_search()`, `_hybrid_search()`, `_prefix_fuzzy_fallback()` |
| `backend/rag_engine.py` | Grounded RAG, context fallback, opt-in Gemini + Ollama dispatch | `ArabicRAGEngine.answer_and_explain()`, `retrieve_top_k_chunks()`, `_build_single_doc_context_chunks()`, `build_grounded_prompt()`, `_generate_with_gemini()`, `_generate_with_ollama()`, `_invoke_llm()` |
| `backend/auth_service.py` | PBKDF2-HMAC-SHA256 auth & persistent session tokens | `AuthService.sign_up()`, `sign_in()`, `restore_session()`, `sign_out()` |
| `database/db_manager.py` & `schema.sql` | SQLite CRUD, non-destructive migrations, 6-table schema | `DatabaseManager.insert_document()`, `insert_chunks()`, `get_chunks_for_document()`, `get_stats()` |
| `training/prepare_arabic_corpus.py` | ARCD + Arabic Wikipedia ingestion & zero-leakage splits | `load_arcd_pairs()`, `clean_corpus_text()` |
| `training/train_retriever.py` & `evaluate_retrieval.py` | MiniLM MNRL fine-tuning & Recall@K / MRR@10 evaluation | `evaluate_model()` |
| `frontend/auth_page.py` | Split-screen bilingual Login / Create Account UI | `render_auth_page()` |
| `frontend/chat_workspace.py` | Home hero, sidebar, conversational thread, composer, split viewer | `render_chat_workspace()`, `_render_sidebar()`, `_render_dashboard_view()`, `_render_assistant_main()`, `_render_rag_answer_panel()`, `_execute_search_and_qa()`, `_render_pdf_and_text_viewer()` |
| `frontend/styles/custom.css` | Arabico burgundy/beige design system & responsive viewport CSS | CSS tokens, chat bubbles, sticky composer, zoom breakpoints |
