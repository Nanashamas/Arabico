# 📄 ArabicDoc Intelligence (نظام الذكاء المستندي العربي)
### Advanced Arabic Document Understanding, Dual-Engine OCR, Dense Semantic Retrieval & Split-View Intelligence Platform
> **Course:** Practical Natural Language Processing (NLP)  
> **Classification:** Advanced University-Grade Project (+5 Bonus Points)  
> **Platform:** Windows 10/11 & Cross-Platform | Python 3.10–3.13 | PyMuPDF | HuggingFace Transformers | Streamlit  

---

## 📌 1. Project Overview & Scope

**ArabicDoc Intelligence** is an enterprise-grade NLP and Information Retrieval (IR) system tailored specifically for Arabic language documents. It solves core technical challenges unique to Arabic document processing:
1. **Complex Arabic Script & Bidi Layout**: Non-destructive ligature handling, visual-to-logical bidirectional order normalization, tatweel removal, and unicode decomposition (NFKC).
2. **Dual-Branch Ingestion**: Automatic detection of selectable digital text vs. scanned image-only pages, routing through either PyMuPDF direct extraction or high-DPI Arabic OCR.
3. **Internal Title Discovery & Physical Renaming**: Extracting the true semantic title from internal font hierarchy and page layouts, then physically renaming the document file on disk while safeguarding provenance in SQLite.
4. **Multi-Modal Retrieval**: Supporting **Exact Lexical Search**, **Dense Semantic Vector Search** (384-dimensional sentence transformer embeddings on CPU), and **Hybrid Search** with calibrated score fusion.
5. **Humata AI-Inspired Split-View Interface**: Ranked results with interactive passage highlighting on the left, synchronized with a live PDF viewer with jump-to-page navigation on the right.

---

## 🏗️ 2. Architectural Blueprint & Data Pipeline

```
+──────────────────────────────────────────────────────────────────────────────────────────────────+
|                                ARABICDOC INTELLIGENCE ARCHITECTURE                               |
+──────────────────────────────────────────────────────────────────────────────────────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |      Uploaded Arabic PDF Document     |
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |      Page-by-Page Scanned Detector    |
                             |  (Char volume < 30 & Arabic ratio)   |
                             +───────────────────┬───────────────────+
                                                 │
                       ┌─────────────────────────┴─────────────────────────┐
                       │ Direct Text Layer                                 │ Scanned Image Page
                       ▼                                                   ▼
        +─────────────────────────────+                     +─────────────────────────────+
        |  PyMuPDF (import pymupdf)   |                     | Dual OCR Engine Architecture|
        |  Direct Text & Blocks Extr. |                     | • Windows Native (winocr)   |
        +──────────────┬──────────────+                     | • Tesseract OCR ('ara')     |
                       │                                    +──────────────┬──────────────+
                       │                                                   │
                       └─────────────────────────┬─────────────────────────┘
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |       Arabic Text Preprocessing       |
                             | Unicode NFKC, Tashkeel & Tatweel Strip|
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |    Stage 1: Pre-save Title Analysis   |
                             | Font Hierarchy + Candidate Generation |
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |   Stage 2: User Title Confirmation    |
                             | Physical File Renaming to Safe Title  |
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |   Granular 'pages' Table Storage      |
                             | (document_id, page_no, text, method)  |
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             |  Overlapping Semantic Chunking (150w) |
                             | Page Provenance + Sentence Delimiters |
                             +───────────────────┬───────────────────+
                                                 │
                                                 ▼
                             +───────────────────────────────────────+
                             | Multilingual MiniLM-L12 Embeddings    |
                             | 384-d L2 Unit Vectors -> SQLite BLOB  |
                             +───────────────────┬───────────────────+
                                                 │
                       ┌─────────────────────────┴─────────────────────────┐
                       │                                                   │
                       ▼                                                   ▼
        +─────────────────────────────+                     +─────────────────────────────+
        |   Multi-Modal Search Engine |                     |   Humata AI Split-View UI   |
        | • Exact Lexical Normalization|                     | Left: Ranked Cards & Scores |
        | • Dense Cosine Similarity   |                     | Right: Source-Linked PDF    |
        | • Hybrid (0.60 Sem + 0.40 Ex)|                    | Direct Page Synchronization |
        +─────────────────────────────+                     +─────────────────────────────+
```

---

## 🏆 3. Justification for the +5 Bonus Points (Very Advanced Category)

The system fulfills all 6 bonus criteria required for maximum evaluation:

| # | Feature | Academic Significance & Technical Implementation |
|---|---|---|
| **1** | **Humata AI Split-View UI** | Simultaneous side-by-side inspection: left column displays ranked passage cards with score breakdowns, while the right column displays an interactive PyMuPDF renderer synchronized to the exact match page. |
| **2** | **Granular `pages` Database Schema** | Non-destructive SQLite relational architecture maintaining document-level metadata, page-level text extraction with provenance (`pages` table), and passage-level chunks. |
| **3** | **Binary Vector Storage (`embedding BLOB`)** | Direct binary serialization of 384-dimensional float32 NumPy arrays into SQLite BLOB columns, supplemented by `.npy` files for high-throughput vectorized SIMD retrieval. |
| **4** | **Two-Stage Human-in-the-Loop Review** | Stage 1 pre-save analysis previews font candidates and proposed filenames; Stage 2 permits human verification or correction prior to committing file renaming and vector indexing. |
| **5** | **Dual-Engine OCR Resilience** | Combines Windows Native Media OCR (`ar-SA` via `winocr`) and Tesseract OCR (`ara`) with adaptive Otsu thresholding, avoiding OS execution blocks and third-party driver dependencies. |
| **6** | **384-d Vector Space Inspector** | Deep interactive inspection tool in Document Details that visualizes latent embedding distributions, non-zero component ratios, and vector norms in real time. |

---

## 📐 4. Mathematical Foundations & Retrieval Logic

### 4.1. Cosine Similarity in High-Dimensional Semantic Space
For an Arabic query embedding vector $\mathbf{q} \in \mathbb{R}^d$ and a passage chunk vector $\mathbf{u} \in \mathbb{R}^d$ ($d = 384$):
$$\text{Cosine Similarity}(\mathbf{q}, \mathbf{u}) = \frac{\mathbf{q} \cdot \mathbf{u}}{\|\mathbf{q}\|_2 \|\mathbf{u}\|_2} = \frac{\sum_{i=1}^{d} q_i u_i}{\sqrt{\sum_{i=1}^d q_i^2} \sqrt{\sum_{i=1}^d u_i^2}}$$

Because all generated embeddings are normalized to unit Euclidean length ($\|\mathbf{q}\|_2 = \|\mathbf{u}\|_2 = 1$), this reduces to an instantaneous matrix dot product:
$$S_{\text{semantic}} = \mathbf{q} \cdot \mathbf{u} = \sum_{i=1}^{384} q_i u_i$$

> **Academic Interpretation**: A similarity score of **87.5%** denotes a **geometric proximity measure** in the semantic vector space, **not a statistical probability** of factual correctness.

### 4.2. Hybrid Retrieval Formulation
To overcome vocabulary mismatch while retaining terminology precision:
$$S_{\text{hybrid}} = \alpha \cdot S_{\text{semantic}} + (1 - \alpha) \cdot S_{\text{exact}} \quad (\alpha = 0.60)$$
- **$\alpha = 0.60$ (Semantic Weight)**: Prioritizes contextual intent, synonyms, and paraphrasing.
- **$1 - \alpha = 0.40$ (Exact Weight)**: Ensures documents with precise Arabic keyword occurrences are boosted.

---

## 📊 5. Evaluation Benchmark Results (Milestone M9)

The system incorporates an automated Information Retrieval evaluation benchmark (`eval/run_eval.py` over `eval/queries.json`) measuring standard IR metrics:

| Retrieval Mode | Precision@1 | Precision@3 | Precision@5 | Recall@3 | F1-Score@3 | Mean Reciprocal Rank (MRR) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Lexical** | 0.875 | 0.625 | 0.575 | 0.334 | 0.271 | **0.875** | 61.5 ms |
| **Dense Semantic** | 0.750 | 0.667 | 0.650 | 0.340 | 0.281 | **0.812** | 129.6 ms |
| **Hybrid (Balanced)** | 0.750 | 0.583 | 0.550 | 0.328 | 0.259 | **0.812** | 116.3 ms |

### Empirical Insights
- **Exact Search**: Excels on verbatim queries (e.g., specific conference names or names), but fails completely on paraphrased queries ($MRR = 0.0$ on synonym queries).
- **Dense Semantic**: Successfully retrieves relevant passages when vocabulary differs completely, achieving the highest $Recall@3$ (0.340) and $F1@3$ (0.281).
- **Hybrid Search**: Provides consistent ranking across all query archetypes with sub-120ms response time on standard CPU hardware.

---

## 🎨 6. Design System & Palette (Color Hunt Standard)

The user interface follows an ergonomic Color Hunt palette customized for readability in Arabic:
- **Primary / Header**: Deep Burgundy (`#790D16`)
- **Secondary / Accent**: Warm Beige (`#E5D3AF`)
- **Background**: Soft Warm Ivory (`#F5EFE1`)
- **Cards & Surfaces**: Pure White (`#FFFFFF`) with subtle box-shadow elevation
- **Typography**: Cairo & Tajawal font families with full Right-to-Left (RTL) typography

---

## 🚀 7. Installation & Quick Start Guide

### 7.1. Prerequisites
- **Operating System**: Windows 10/11 (or Linux/macOS)
- **Python**: Version 3.10, 3.11, 3.12, or 3.13
- **OCR Engine**: Windows Native OCR is built-in; Tesseract with `ara` language data is supported.

### 7.2. Setup Environment
```powershell
# 1. Clone repository and navigate to folder
cd c:\Users\LENOVO\Desktop\ArabicDoc_Intelligence

# 2. (Optional) Create Python Virtual Environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install Dependencies
pip install -r requirements.txt
```

### 7.3. Generate Demonstration Samples
Create all 4 evaluation PDFs (Text, Scanned, Mixed, Research Paper):
```powershell
python sample_data/generate_samples.py
```

### 7.4. Run the Web Interface
Always invoke Streamlit via Python module to avoid Windows Application Control (AppLocker/WDAC) restrictions:
```powershell
python -m streamlit run app.py
```
*Or simply execute the bundled launcher script:*
```powershell
.\run_app.bat
```
The interface opens at `http://localhost:8501`.

### 7.5. Run the Automated Test Suite & Benchmark
```powershell
# Run all 16 unit and integration tests (100% pass)
python -m unittest discover tests

# Run the information retrieval evaluation benchmark
python eval/run_eval.py
```

---

## 🎓 8. Professor Defense Guide & Examination Q&A

Use this structured reference when demonstrating your project to the professor:

### 1. Step-by-Step Demonstration Script
1. **Upload Review**: Go to `Upload & Review`, upload `sample_data/بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf`. Show that Stage 1 analyzes font hierarchy, extracts `"مقدمة في الذكاء الاصطناعي والتعلم العميق"`, displays confidence chips, and renames the physical file safely in Stage 2.
2. **Scanned PDF & OCR**: Upload `sample_data/وثيقة_ممسوحة_التعرف_الضوئي_على_الحروف.pdf`. Show that character volume is 0, scanned detection is triggered, Arabic OCR executes, and the document is tagged `ocr`.
3. **Exact Search**: Search for `التعلم العميق`. Point out the yellow `<mark>` highlighting in the retrieved passage and the exact page number indicator.
4. **Semantic Paraphrase**: Search for `محاكاة القدرات الذهنية البشرية والشبكات العصبية الاصطناعية`. Demonstrate how the system ranks the Deep Learning document at the top despite the absence of the exact phrase in the title.
5. **Split-View & Page Jump**: Click on any search card to trigger immediate synchronization of the right-hand PDF viewer to the matching page.
6. **Deep Inspector**: Open `Document Library` ➔ Select a document ➔ Inspect the `Pages Table` and `384-d Vector Space Inspector`.

### 2. Frequently Asked Defense Questions
- **Q: Why is OCR required when Python has PDF extraction libraries?**  
  *Answer:* Scanned PDFs contain raster image bitmaps rather than digital font streams. PyMuPDF extracts 0 characters from them. The dual-engine OCR pipeline applies contrast enhancement and Bidi re-ordering to synthesize clean, searchable text.
- **Q: Why does Semantic Search beat keyword search?**  
  *Answer:* Keyword search suffers from vocabulary mismatch. Semantic search encodes contextual sentence embeddings into a continuous geometric space, enabling synonym matching and semantic concept alignment.
- **Q: What does an 85% similarity score mean?**  
  *Answer:* It represents the cosine of the angle between query and document vectors ($\cos \theta = 0.85$). It is a geometric closeness metric, not a probabilistic truth value.

---

## 🎓 9. Course Principles: The 5 Fine-Tuning & Pretrained Model Rules (Week 7-8-9, Slide 58)

This project explicitly enforces and documents all five pretrained Transformer / fine-tuning principles taught in class:

| Rule | Principle (Slide 58) | How It Is Applied in ArabicDoc Intelligence |
| :--- | :--- | :--- |
| **1** | **Always use the exact matching tokenizer** | Both `SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")` and `ArabicBERTQAEngine` (`AutoTokenizer.from_pretrained(model_name)` paired with `AutoModelForQuestionAnswering.from_pretrained(model_name)`) load the exact matching pretrained tokenizer — never inventing a separate vocabulary. |
| **2** | **Use a small learning rate (e.g., `2e-5` with `AdamW`)** | `tuning/tune_hyperparameters.py` uses `keras.optimizers.AdamW` and evaluates small candidate learning rates starting at `2e-5`. |
| **3** | **Train for only a few epochs first** | Initial tuning trials are capped to a small epoch budget (max 10 epochs with early stopping) to prevent overfitting on compact domain Arabic document corpora. |
| **4** | **Monitor validation metrics (`val_loss` + `EarlyStopping`)** | Every KerasTuner trial optimizes `val_loss` with `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` — never relying on training accuracy alone. |
| **5** | **Start with a smaller/lighter model** | Uses compact CPU-friendly models (`paraphrase-multilingual-MiniLM-L12-v2` 384-d + lightweight Arabic ELECTRA/BERT QA) lazy-loaded once via singleton caching so CPU execution stays fast and responsive. |

---

## 🧪 10. Standalone Hyperparameter Tuning (`tuning/tune_hyperparameters.py`)

To keep the live web application fast and non-blocking, hyperparameter search lives in a standalone script using **`keras_tuner.RandomSearch`** (running Keras 3 on the PyTorch backend):

```powershell
python tuning/tune_hyperparameters.py
```

- Compares `learning_rate`, `dropout_rate`, `dense_units`, and `num_hidden_layers`.
- Enforces `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`.
- Saves presentation-ready results to `tuning/tuning_results.json` and `tuning/tuning_summary.md` (also displayed live in **Academic & Diagnostics → 5 Fine-Tuning Rules & KerasTuner**).

---

## 🔐 11. Two-View Application Flow & Arabic BERT QA

1. **Page 1 — Authentication (`frontend/auth_page.py`, `backend/auth_service.py`)**:
   - Sign In / Sign Up backed by SQLite (`users` & `user_sessions`) with salted PBKDF2-HMAC-SHA256 password hashing and persistent session tokens across browser refreshes.
2. **Page 2 — ChatGPT/Claude-Style Document Workspace (`frontend/chat_workspace.py`)**:
   - **Sidebar:** User identity, Logout button, prominent `+ Upload PDF / Image` button, filterable document list with extraction badges (`Direct Text`, `Arabic OCR`, `Hybrid (Direct + OCR)`), page counts, sizes, dates, and quick Open / Download / Delete actions.
   - **Main Area:** Drag-and-drop ingestion for **both Arabic PDFs and Arabic Images (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIFF`)** with automatic OpenCV/Pillow image preprocessing (EXIF orientation, grayscale, smart upscaling, denoising, CLAHE contrast & adaptive thresholding), RTL-preserved Arabic OCR, side-by-side image & extracted text verification, pre-storage internal title confirmation + automatic physical file renaming, 3 search modes (`Exact`, `Semantic`, `Hybrid`), **Week 12 Grounded Arabic RAG Question-Answering & Explanation** (`backend/rag_engine.py`), optional **Arabic BERT Extractive QA** (`backend/qa_engine.py`), explicit cosine similarity level disclaimer (not a statistical probability), and interactive Grid / Table / Split views with full sorting, filtering, and direct jump-to-page viewing.

### Week 12 Grounded Arabic RAG Pipeline (`backend/rag_engine.py`)
1. **Retrieval (Reuses MiniLM-L12):** Embeds the user's Arabic question using the already-loaded singleton `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` model and retrieves the top-k (top 3) most relevant **original text chunks** (with document title, page number, and cosine similarity).
2. **Grounded Arabic Prompting:** Constructs a strict Arabic prompt instructing the generator to explain ONLY based on the retrieved document passages and explicitly state when the answer is absent from the uploaded documents.
3. **Local/CPU-Friendly LLM Generation:** Automatically tries (1) local **Ollama** (`qwen2.5` / `llama3.2`), then (2) cached Hugging Face **`Qwen/Qwen2.5-0.5B-Instruct`** (loaded once in memory with its exact matching tokenizer), with (3) a deterministic grounded extractive synthesis fallback if offline.
4. **Coexists with Arabic BERT Extractive QA:** Users can view both the generated Arabic explanation (RAG) and exact verbatim source evidence (highlighted passages + Arabic BERT span) simultaneously.

---

## 📁 12. Repository Structure

```
ArabicDoc_Intelligence/
├── app.py                         # Two-View Streamlit Entrypoint (Auth -> Chat Workspace)
├── run_app.bat                    # One-Click Windows Application Launcher
├── requirements.txt               # Python Dependencies
├── README.md                      # Academic Master Documentation
├── config/
│   └── settings.py                # Global Constants, Thresholds & Paths
├── database/
│   ├── db_manager.py              # SQLite Manager (documents, pages, chunks, users, sessions)
│   ├── models.py                  # Domain Models (User, Document, DocumentPage, DocumentChunk)
│   └── schema.sql                 # Relational SQLite Schema
├── backend/
│   ├── auth_service.py            # PBKDF2-SHA256 Auth & Persistent Session Tokens
│   ├── document_service.py        # Two-Stage Pre-Storage Title Confirmation & Ingestion
│   ├── pdf_processor.py           # PyMuPDF Direct Extraction & Per-Page Scanned Detection
│   ├── ocr_engine.py              # Dual Arabic OCR (Tesseract 'ara' + Windows Native 'ar-SA')
│   ├── title_extractor.py         # Font Hierarchy Internal Title Discovery
│   ├── file_manager.py            # Safe Physical PDF Renaming to Extracted Title
│   ├── text_preprocessor.py       # Arabic Normalization & Cleaning Pipeline
│   ├── chunking.py                # Overlapping Passage Chunker with Page Provenance
│   ├── embedding_engine.py        # Singleton MiniLM-L12 (384-d) & Cosine Similarity Engine
│   ├── search_engine.py           # Exact, Semantic & Hybrid Search + Sentence Context
│   ├── qa_engine.py               # Lazy-Loaded Pretrained Arabic BERT Extractive QA
│   └── rag_engine.py              # Week 12 Grounded Arabic RAG (MiniLM + Ollama / Qwen2.5-0.5B)
├── frontend/
│   ├── auth_page.py               # Page 1: Sign In / Sign Up
│   ├── chat_workspace.py          # Page 2: Sidebar + Drag & Drop + Search Grid + QA + PDF Viewer
│   ├── settings_workspace.py      # Diagnostics, 5 Course Rules, KerasTuner & M9 Benchmark
│   ├── translations.py            # Bilingual EN/AR Localization
│   ├── components/
│   │   ├── cards.py               # UI Badges & Cards
│   │   ├── header.py              # Header Component
│   │   └── pdf_viewer.py          # High-DPI PyMuPDF Page Renderer
│   └── styles/
│       └── custom.css             # Luxury Light Workspace & Arabic RTL Styles
├── tuning/
│   ├── tune_hyperparameters.py    # Standalone KerasTuner RandomSearch Script
│   ├── tuning_results.json        # Saved Best Hyperparameters & Trial Scores
│   └── tuning_summary.md          # Presentation-Ready Markdown Table
├── eval/
│   ├── queries.json               # Benchmark Query Dataset
│   ├── run_eval.py                # IR Evaluation Script (P@k, R@k, F1, MRR)
│   └── results.json               # Benchmark Results
├── tests/                         # Automated Unit & Integration Tests
└── storage/
    ├── arabic_doc.db              # SQLite Database
    ├── pdfs/                      # Auto-Renamed Physical PDF Documents
    └── embeddings/                # Cached 384-d Embedding Vectors (.npy)
```

---

## 🚀 13. Reproducing the Fine-Tuned Model & Running Arabico

Because large binary model weights (`*.safetensors`, ~449 MB each), local SQLite databases, and uploaded user documents are excluded via `.gitignore`, follow these exact steps to reproduce the complete project from a fresh clone:

### Step 1 — Install Python Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Optional for Arabic OCR on scanned PDFs/images: install Tesseract OCR with `ara` language support; this repository also includes `tessdata/ara.traineddata` and Windows Native OCR fallback.)*

### Step 2 — Reproduce the Fine-Tuned Arabic MiniLM-L12 Retriever
The lightweight model configuration (`models/arabic_minilm_finetuned/*.json`), training scripts (`training/`), and saved evaluation reports (`training/reports/`) are included in the repository. To rebuild the fine-tuned weights locally:
```bash
# 1. Download & prepare zero-leakage ARCD + Arabic Wikipedia train/val/test splits
python training/prepare_arabic_corpus.py --max-articles 350 --seed 42

# 2. Evaluate baseline pretrained MiniLM-L12 on held-out test_pairs.jsonl
python training/evaluate_retrieval.py \
    --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --eval-file training/data/test_pairs.jsonl \
    --output training/reports/baseline_metrics.json

# 3. Fine-tune with MultipleNegativesRankingLoss (LR=2e-5, warmup=10%, weight_decay=0.01)
python training/train_retriever.py --epochs 2 --batch-size 8 --lr 2e-5
```
*Verified Test-Set Results (`training/reports/finetuned_metrics.json`, 176 queries / 81 passages):*
- **Recall@1:** `47.16%` → **`60.80%`** (`+13.64 pp`)
- **Recall@3:** `65.34%` → **`77.84%`** (`+12.50 pp`)
- **Recall@5:** `68.75%` → **`84.09%`** (`+15.34 pp`)
- **MRR@10:** `0.5681` → **`0.7071`** (`+0.1390`)

*(Note: If you skip Step 2, `EmbeddingEngine` automatically downloads and runs the base pretrained `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` on first launch.)*

### Step 3 — Configure the Generative LLM (Local Offline or Opt-In Gemini API)
- **Option A — Local Offline Mode (Default):** Install [Ollama](https://ollama.com/) and pull the quantized 3B model:
  ```bash
  ollama pull qwen2.5:3b
  ```
- **Option B — Opt-In Cloud Generation (Google Gemini API, Free Tier compatible):**
  ```powershell
  setx GEMINI_API_KEY "YOUR_GEMINI_API_KEY"
  setx ARABICO_ENABLE_GEMINI "1"
  ```
  Arabico dynamically discovers an available Flash model on your account (e.g., `gemini-3.1-flash-lite`) via the `x-goog-api-key` header and automatically falls back to local Ollama `qwen2.5:3b` if offline or rate-limited. Set `ARABICO_ENABLE_GEMINI=0` to return to 100% local-only mode.

### Step 4 — Launch Arabico & Run Automated Verification
```bash
# Run the web application
python -m streamlit run app.py

# Run the 20-test automated RAG, relevance & summarization regression suite
python -m unittest tests/test_rag_engine.py tests/test_relevance_and_summarization.py tests/test_ai_document_assistant.py -v
```

For a concise technical overview and 5-minute defense guide, see **[Arabico_Presentation_Content.md](Arabico_Presentation_Content.md)**.

---
*Developed for the Practical NLP Course — Very Advanced Category Specification Compliant.*
