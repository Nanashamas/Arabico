"""
ArabicDoc Intelligence - Global Settings and Configuration
=========================================================
Central configuration module for paths, OCR thresholds, NLP parameters,
embedding models, and search engine weights.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
PDF_STORAGE_DIR = STORAGE_DIR / "pdfs"
EMBEDDINGS_STORAGE_DIR = STORAGE_DIR / "embeddings"
DB_PATH = STORAGE_DIR / "arabic_doc.db"
MODELS_DIR = BASE_DIR / "models"
LOCAL_EMBEDDING_MODEL_DIR = MODELS_DIR / "arabic_minilm_finetuned"

# Ensure directories exist
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# OCR Settings
# Dual-engine architecture:
# 1. Windows Native OCR (Windows.Media.Ocr via winocr with 'ar-SA') - Built-in, zero DLL blocks
# 2. Tesseract OCR (pytesseract with 'ara') - Standard open-source engine
OCR_ENGINE_PREFERRED = "auto"  # 'auto', 'winocr', 'tesseract'
WINOCR_LANG = "ar-SA"

# Tesseract OCR Settings
TESSERACT_CMD_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    "tesseract"
]
DEFAULT_OCR_LANG = "ara"
FALLBACK_OCR_LANG = "ara+eng"
OCR_DPI = 300  # High DPI for clear Arabic diacritics and ligatures

# Scanned Page Detection Thresholds
# If usable Arabic/alphanumeric characters on a page < threshold, treat page as scanned/image-based
# Configurable threshold (default 30 characters per Part 3 specification)
MIN_PAGE_TEXT_CHARS = 30
MIN_PAGE_ARABIC_RATIO = 0.25

# Embedding Model Settings
# 'paraphrase-multilingual-MiniLM-L12-v2' is fast, lightweight (120M params), runs on CPU,
# and officially supports Arabic with excellent semantic retrieval performance.
DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

# Text Chunking Settings
CHUNK_SIZE_WORDS = 150       # Average Arabic passage length (~400-600 characters)
CHUNK_OVERLAP_WORDS = 35     # Overlap to prevent boundary information loss
MIN_CHUNK_WORDS = 15         # Minimum words for a standalone chunk

# Search Engine Defaults
DEFAULT_SIMILARITY_THRESHOLD = 0.30  # Minimum cosine similarity for genuine topical relevance
DEFAULT_HYBRID_ALPHA = 0.60          # 60% semantic similarity + 40% exact keyword match
MAX_SEARCH_RESULTS = 50

# RAG Generative LLM Defaults (separate pretrained instruction-following LLM)
# Primary local provider: Ollama running quantized Qwen2.5-3B (Q4_K_M, ~1.93 GB weights).
# Secondary local fallback: HuggingFace Qwen/Qwen2.5-0.5B-Instruct (bfloat16 CPU) if Ollama/3B is unavailable.
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
REQUIRED_OLLAMA_MODEL = "qwen2.5:3b"
MIN_RAM_GIB_FOR_OLLAMA_3B = 2.4
DEFAULT_RAG_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_RAG_TOP_K = 4
DEFAULT_RAG_MIN_SIMILARITY = 0.30
RAG_SECTION_MAX_CHARS = 1800

# UI Settings
PAGE_TITLE = "ArabicDoc Intelligence"
PAGE_ICON = "📄"
DEFAULT_PAGE_SIZE = 10
