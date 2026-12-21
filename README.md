# Arabico — Arabic Document Intelligence & Grounded RAG System

Arabico is a bilingual (**Arabic / English**) document management, semantic search, and Retrieval-Augmented Generation (RAG) web application built for Arabic PDFs and scanned images. It combines direct PDF text extraction, Arabic OCR, automatic internal title extraction, fine-tuned multilingual dense retrieval (`paraphrase-multilingual-MiniLM-L12-v2`), and grounded question answering with page-level source citations.

---

## 1. Key Capabilities

- **Two-Stage Document Ingestion & Safe File Renaming:** Extracts text directly via PyMuPDF (`pymupdf`) when selectable text is available, automatically detects scanned/image-only pages (`< 30` usable chars or low Arabic ratio), applies Arabic OCR (`300 DPI`), detects the internal Arabic title for user confirmation, and safely renames stored files on disk with duplicate handling.
- **Dual-Engine Arabic OCR:** Uses Tesseract OCR (`ara`, LSTM `--oem 1`, bundled `tessdata/ara.traineddata`) with OpenCV/Pillow image preprocessing (grayscale, upscaling, denoising, CLAHE contrast enhancement, adaptive thresholding) and Windows Native OCR (`ar-SA`) fallback.
- **Dual-Track Arabic Preprocessing & Sliding-Window Chunking:**
  - *Embedding track:* Strips diacritics (*tashkeel*) and *tatweel* with NFKC normalization while preserving letter distinctions for the pretrained MiniLM tokenizer.
  - *Lexical search track:* Normalizes `أ / إ / آ → ا`, `ة → ه`, and `ى → ي` for orthographic tolerance.
  - *Chunking:* Sentence-aware overlapping windows (`150` words, `35`-word overlap, `15`-word minimum residue merge) with exact page provenance.
- **Three Search Modes:**
  - **Exact Search:** Strict whole-word normalized Arabic token matching with `<mark>` highlighting.
  - **Semantic Search:** Dense retrieval using fine-tuned `384`-dimensional MiniLM-L12 embeddings and cosine similarity (`threshold = 0.30`).
  - **Hybrid Search:** Weighted linear fusion (`0.60 * semantic + 0.40 * lexical`) with dynamic in-memory vocabulary prefix/fuzzy expansion for partial Arabic queries.
- **Grounded Arabic RAG & Document Understanding:**
  - Retrieves top-k relevant chunks with page citations; falls back to bounded single-document context (`full_document` up to `2,600` chars or beginning/middle/end `sampled_document` pages) when an analytical/inferential question on a single active document falls below the vector threshold, while preserving the strict `0.30` gate across multi-document queries.
  - Supports **local offline generation** via Ollama (`qwen2.5:3b` `Q4_K_M`) and **opt-in cloud generation** via the Google Gemini REST API (`GEMINI_API_KEY` + `ARABICO_ENABLE_GEMINI=1`), with automatic fallback to local Ollama, cached HuggingFace `Qwen/Qwen2.5-0.5B-Instruct`, or deterministic extractive synthesis.
  - Maintains per-document bounded conversation memory (last 2 turns) and enforces strict refusal when the document lacks sufficient evidence.
- **Bilingual Web Interface & Authentication:** Streamlit UI with `EN`/`AR` switching (LTR/RTL), local SQLite authentication (`PBKDF2-HMAC-SHA256`, `260,000` iterations, `14`-day session tokens), conversational thread, split-screen PDF/image + extracted text viewer, and Arabic query input validation.

---

## 2. System Architecture

```text
Uploaded PDF / Image
  ├─► PyMuPDF Direct Extraction  (text-based pages)
  └─► OpenCV + Tesseract / WinOCR (scanned pages @ 300 DPI)
        │
        ▼
Arabic Preprocessing & Internal Title Extraction (Stage 1)
        │
        ▼
User Title Confirmation, Safe Renaming & Storage (Stage 2)
  ├─► SQLite: documents, pages, document_chunks (with float32 embedding BLOB)
  ├─► storage/pdfs/<confirmed_title>.pdf
  └─► storage/embeddings/doc_<id>.npy (384-d L2-normalized MiniLM vectors)
        │
        ├──► Search Engine (Exact / Semantic / Hybrid, τ = 0.30, α = 0.60)
        └──► Grounded RAG Engine (Top-K Retrieval + Single-Doc Context Fallback
                                  → Opt-in Gemini API / Local Ollama qwen2.5:3b
                                  → Cited Answer + Split Document Viewer)
```

---

## 3. Technologies

| Layer | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.10–3.13 |
| **Web UI** | Streamlit, custom responsive CSS (`Cairo` + `Inter`, RTL/LTR) |
| **PDF & OCR** | PyMuPDF (`pymupdf`), Tesseract OCR (`pytesseract`, `ara`), OpenCV, Pillow, `winocr` |
| **Embeddings & Retrieval** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (fine-tuned, `384-d`), PyTorch, NumPy |
| **Generative LLMs** | Local Ollama (`qwen2.5:3b`), Opt-in Google Gemini REST API (`urllib.request`), HuggingFace `transformers` (`Qwen/Qwen2.5-0.5B-Instruct` fallback) |
| **Storage & Auth** | SQLite (`storage/arabic_doc.db`), NumPy `.npy`, stdlib `hashlib` PBKDF2-HMAC-SHA256 |

---

## 4. Repository Structure

```text
ArabicDoc_Intelligence/
├── app.py                         # Streamlit entrypoint (Auth -> Main Workspace)
├── requirements.txt               # Python dependencies
├── config/settings.py             # Paths, OCR/chunking/search/RAG defaults & thresholds
├── backend/
│   ├── auth_service.py            # PBKDF2-HMAC-SHA256 auth & persistent session tokens
│   ├── document_service.py        # Two-stage ingestion, renaming & indexing pipeline
│   ├── pdf_processor.py           # PyMuPDF text extraction & scanned-page detection
│   ├── ocr_engine.py              # OpenCV/Pillow preprocessing + Tesseract / WinOCR
│   ├── title_extractor.py         # Internal Arabic title discovery & scoring
│   ├── file_manager.py            # Safe filename sanitization & duplicate-safe storage
│   ├── text_preprocessor.py       # Dual-track Arabic cleaning & normalization
│   ├── chunking.py                # 150-word / 35-word overlapping chunker
│   ├── embedding_engine.py        # Singleton MiniLM-L12 loader & cosine similarity
│   ├── search_engine.py           # Exact, Semantic & Hybrid search + vocab fallback
│   ├── qa_engine.py               # Optional Arabic BERT extractive QA
│   └── rag_engine.py              # Grounded RAG, context fallback & tiered LLM dispatch
├── database/
│   ├── schema.sql                 # 6-table relational SQLite schema
│   ├── db_manager.py              # SQLite CRUD & non-destructive migrations
│   └── models.py                  # Domain dataclasses
├── frontend/
│   ├── auth_page.py               # Bilingual Sign In / Create Account view
│   ├── chat_workspace.py          # Home, Sidebar, Chat/Search & Split Document Viewer
│   ├── ai_assistant_page.py       # Multi-document comparison & 4-mode summarization
│   ├── settings_workspace.py      # Collapsed diagnostics & system health
│   ├── translations.py            # EN / AR localization dictionary
│   ├── components/                # PDF page renderer & reusable UI helpers
│   └── styles/custom.css          # Responsive design system & RTL/LTR styling
├── models/arabic_minilm_finetuned/ # Fine-tuned MiniLM-L12 configs (weights excluded via .gitignore)
├── training/
│   ├── prepare_arabic_corpus.py   # ARCD + Arabic Wikipedia zero-leakage dataset builder
│   ├── evaluate_retrieval.py      # Recall@1/3/5, MRR@10 & latency evaluator
│   ├── train_retriever.py         # MultipleNegativesRankingLoss fine-tuning script
│   ├── data/                      # Train / Val / Test JSONL retrieval pairs
│   └── reports/                   # Baseline vs. fine-tuned metrics JSON & comparison plot
├── eval/ & tuning/                # IR evaluation benchmarks & KerasTuner scripts
├── tests/                         # Automated unit & integration test suites
├── sample_data/                   # Sample Arabic PDFs (digital, scanned, mixed)
└── tessdata/                      # Bundled Tesseract language data (ara, eng, osd)
```

---

## 5. Installation

```bash
git clone https://github.com/Nanashamas/Arabico.git
cd Arabico
python -m venv .venv
```

Activate the virtual environment and install dependencies:
```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional for scanned PDF/image OCR: install Tesseract OCR; `tessdata/ara.traineddata` is bundled in this repository, and Windows Native OCR is supported as a fallback.)*

---

## 6. Reproducing the Fine-Tuned Arabic Retriever

Large binary model weights (`*.safetensors`) are excluded from Git tracking via `.gitignore`. All training scripts, zero-leakage splits (`training/data/`), fine-tuned model configs (`models/arabic_minilm_finetuned/*.json`), and evaluation reports (`training/reports/`) are included.

To reproduce the fine-tuned checkpoint (`models/arabic_minilm_finetuned/`):
```bash
# 1. Prepare zero-leakage ARCD + Arabic Wikipedia corpus and train/val/test pairs
python training/prepare_arabic_corpus.py --max-articles 350 --seed 42

# 2. Evaluate the pretrained MiniLM-L12 baseline on test_pairs.jsonl
python training/evaluate_retrieval.py \
    --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --eval-file training/data/test_pairs.jsonl \
    --output training/reports/baseline_metrics.json

# 3. Fine-tune with MultipleNegativesRankingLoss (AdamW, LR=2e-5, warmup=10%, weight_decay=0.01)
python training/train_retriever.py --epochs 2 --batch-size 8 --lr 2e-5
```

If you skip fine-tuning, `EmbeddingEngine` automatically falls back to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` on first launch.

---

## 7. Evaluation Results

### Dense Retriever Evaluation (`training/data/test_pairs.jsonl` — 176 Queries, 81 Unique Passages)
Recorded in `training/reports/baseline_metrics.json`, `training/reports/finetuned_metrics.json`, and `training/reports/training_history.json`:

| Metric | Baseline (`paraphrase-multilingual-MiniLM-L12-v2`) | Fine-Tuned (`models/arabic_minilm_finetuned`, Epoch 2) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@1** | `47.16%` | **`60.80%`** | `+13.64 pp` |
| **Recall@3** | `65.34%` | **`77.84%`** | `+12.50 pp` |
| **Recall@5** | `68.75%` | **`84.09%`** | `+15.34 pp` |
| **MRR@10** | `0.5681` | **`0.7071`** | `+0.1390` |
| **Corpus Encode Time** | `8.04 s` | **`3.93 s`** | `-51.1%` |
| **Avg Query Latency** | `12.99 ms` | `27.05 ms` | `< 30 ms` |

- **Training Configuration:** `MultipleNegativesRankingLoss`, `learning_rate = 2e-5`, `warmup_ratio = 0.10`, `weight_decay = 0.01`, `batch_size = 8`, `epochs = 2`, `max_seq_length = 128`, `train_pairs_used = 160` on CPU (`157.07 s` total; validation `MRR@10` improved from `0.6961` at Epoch 0 to `0.7475` at Epoch 2).

### Automated Regression Suite
```bash
python -m unittest tests/test_rag_engine.py tests/test_relevance_and_summarization.py tests/test_ai_document_assistant.py -v
```
All **20 / 20** tests pass, covering Exact/Semantic/Hybrid multi-topic relevance isolation, 4 summarization modes, grounded RAG prompting, graceful LLM fallback, and clean Streamlit UI rendering.

---

## 8. Running Arabico

### Configure Generative LLM
- **Local Offline Mode (Default):** Install [Ollama](https://ollama.com/) and pull the quantized 3B model:
  ```bash
  ollama pull qwen2.5:3b
  ```
- **Opt-In Cloud Mode (Google Gemini API):** Set both environment variables locally (never commit keys):
  ```powershell
  setx GEMINI_API_KEY "YOUR_GEMINI_API_KEY"
  setx ARABICO_ENABLE_GEMINI "1"
  ```
  Arabico discovers an available Flash model on your account (e.g., `gemini-3.1-flash-lite`) using the `x-goog-api-key` header and automatically falls back to local Ollama `qwen2.5:3b` when offline or rate-limited. Set `ARABICO_ENABLE_GEMINI=0` to force local-only mode.

### Launch the Application
```bash
python -m streamlit run app.py
```
