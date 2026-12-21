"""
ArabicDoc Intelligence - Dense Neural Embedding Engine
======================================================
Generates, caches, and compares 384-dimensional dense semantic embeddings for Arabic
document chunks and search queries using:
    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Academic Course Principles (Week 7-8-9, Slide 58 — Pretrained Models & Fine-Tuning Rules):
  1. Always use the EXACT matching tokenizer from the same pretrained preset
     (never invent a separate vocabulary for a pretrained Transformer).
  2. When fine-tuning, use a small learning rate (e.g., 2e-5 with AdamW).
  3. Train for only a few epochs first to avoid overfitting on domain datasets.
  4. Monitor validation metrics (val_loss + EarlyStopping(restore_best_weights=True)),
     never rely on training accuracy alone.
  5. Start with a smaller/lighter model (MiniLM-L12 = 384d, ~118M params) for fast
     CPU experimentation and low-latency retrieval.

Note on Similarity Scores:
  Cosine similarity measures geometric vector angle closeness in [-1, 1] (typically [0, 1]
  for normalized text embeddings). Displayed percentages represent cosine similarity level,
  NOT a statistical probability.
"""

import zlib
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np

from config.settings import (
    DEFAULT_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_MODEL_DIR,
    EMBEDDINGS_STORAGE_DIR,
    EMBEDDING_DIM
)

logger = logging.getLogger(__name__)

CANONICAL_ST_MODEL_ID = f"sentence-transformers/{DEFAULT_EMBEDDING_MODEL}"

# Process-wide singleton cache so the pretrained MiniLM-L12 model is loaded ONCE in RAM
# across all EmbeddingEngine instances, Streamlit reruns, and search queries (< 50ms search!).
_SHARED_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


class EmbeddingEngine:
    """
    Singleton-friendly manager for pretrained multilingual sentence embeddings:
    1. Primary path: SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    2. Resilient identical-weights path: HuggingFace AutoTokenizer + AutoModel (mean pooling + L2 norm)
       using the exact same model & matching tokenizer (protects against Windows App Control blocking
       scipy/sklearn C-extensions used inside sentence-transformers helpers).
    3. Offline fallback: deterministic L2-normalized hashed vectors if torch is unavailable.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        storage_dir: Path = EMBEDDINGS_STORAGE_DIR
    ):
        if model_name_or_path:
            self.model_path = model_name_or_path
        elif LOCAL_EMBEDDING_MODEL_DIR.exists() and (LOCAL_EMBEDDING_MODEL_DIR / "model.safetensors").exists():
            self.model_path = str(LOCAL_EMBEDDING_MODEL_DIR)
        else:
            self.model_path = CANONICAL_ST_MODEL_ID

        self.canonical_model_name = CANONICAL_ST_MODEL_ID
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self._st_model = None
        self._tokenizer = None
        self._model = None
        self._is_loaded = False
        self._fallback_mode = False
        self._active_backend = "unloaded"

    @property
    def is_e5_model(self) -> bool:
        """Check if active model is an E5 model requiring asymmetric prefixes."""
        return "e5" in str(self.model_path).lower()

    def load_model(self) -> None:
        """
        Process-wide singleton loader — loads the pretrained model ONCE into _SHARED_MODEL_CACHE
        and reuses it across all instances & queries so searches stay < 100 ms.
        Strictly enforces Rule #1: matching tokenizer bundled with the pretrained preset.
        """
        if self._is_loaded:
            return

        cache_key = str(self.model_path)
        cached = _SHARED_MODEL_CACHE.get(cache_key)
        if cached is not None:
            self._st_model = cached.get("st_model")
            self._tokenizer = cached.get("tokenizer")
            self._model = cached.get("model")
            self._fallback_mode = cached.get("fallback_mode", False)
            self._active_backend = cached.get("active_backend", "sentence_transformers_cpu")
            self._is_loaded = True
            return

        # Path 1: Official SentenceTransformer API
        try:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading SentenceTransformer('{self.model_path}') once on CPU...")
            try:
                self._st_model = SentenceTransformer(self.model_path, device="cpu", local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(self.canonical_model_name, device="cpu")

            self._is_loaded = True
            self._fallback_mode = False
            self._active_backend = "sentence_transformers_cpu"
            _SHARED_MODEL_CACHE[cache_key] = {
                "st_model": self._st_model,
                "tokenizer": None,
                "model": None,
                "fallback_mode": False,
                "active_backend": self._active_backend,
            }
            logger.info("SentenceTransformer MiniLM-L12 loaded and cached in singleton memory.")
            return
        except Exception as st_err:
            logger.info(
                f"SentenceTransformer wrapper unavailable on this OS policy ({st_err}); "
                f"loading exact same pretrained weights & matching tokenizer via HuggingFace transformers."
            )

        # Path 2: Identical pretrained MiniLM-L12 weights + matching tokenizer via transformers + torch
        try:
            from transformers import AutoTokenizer, AutoModel

            logger.info(f"Loading pretrained '{self.model_path}' with matching tokenizer on CPU...")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModel.from_pretrained(self.model_path)
            self._model.eval()

            self._is_loaded = True
            self._fallback_mode = False
            self._active_backend = "transformers_cpu_exact_minilm"
            _SHARED_MODEL_CACHE[cache_key] = {
                "st_model": None,
                "tokenizer": self._tokenizer,
                "model": self._model,
                "fallback_mode": False,
                "active_backend": self._active_backend,
            }
            logger.info("Pretrained MiniLM-L12 (transformers CPU backend) loaded and cached.")
        except Exception as e:
            logger.warning(
                f"Failed to load neural embedding model ({e}). Falling back to deterministic word-hash embedder."
            )
            self._fallback_mode = True
            self._is_loaded = True
            self._active_backend = "deterministic_fallback"

    def get_status(self) -> Dict[str, Any]:
        """Diagnostic metadata for UI inspection and academic presentation."""
        return {
            "canonical_model": self.canonical_model_name,
            "model_path": self.model_path,
            "is_e5_model": self.is_e5_model,
            "is_loaded": self._is_loaded,
            "fallback_mode": self._fallback_mode,
            "active_backend": self._active_backend,
            "embedding_dimension": EMBEDDING_DIM,
            "device": "cpu",
            "justification": (
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 maps Arabic "
                "passages into a 384-dimensional dense semantic vector space, excels at Arabic "
                "paraphrase retrieval, uses its exact matching SentencePiece tokenizer, and runs "
                "efficiently on CPU (~470MB)."
            )
        }

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        is_passage: bool = False
    ) -> np.ndarray:
        """
        Generate unit L2-normalized 384-d dense vectors for a list of Arabic texts.
        Because ||v||_2 = 1, cosine similarity equals the dot product Q . V.
        """
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        if self.is_e5_model:
            prefix = "passage: " if is_passage else ""
            formatted_texts = [f"{prefix}{t}" if not t.startswith(prefix) else t for t in texts]
        else:
            formatted_texts = texts

        self.load_model()

        # Path 1: SentenceTransformer.encode
        if self._st_model is not None:
            try:
                vecs = self._st_model.encode(
                    formatted_texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
                return np.asarray(vecs, dtype=np.float32)
            except Exception as e:
                logger.error(f"SentenceTransformer encode error: {e}")

        # Path 2: Identical mean-pooling + L2 norm via transformers
        if not self._fallback_mode and self._model is not None and self._tokenizer is not None:
            try:
                import torch
                import torch.nn.functional as F

                all_embeddings = []
                for i in range(0, len(formatted_texts), batch_size):
                    batch = formatted_texts[i : i + batch_size]
                    encoded = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt"
                    )

                    with torch.no_grad():
                        outputs = self._model(**encoded)
                        attention_mask = encoded["attention_mask"].unsqueeze(-1)
                        sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask, dim=1)
                        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                        pooled = sum_embeddings / sum_mask
                        normalized = F.normalize(pooled, p=2, dim=1)
                        all_embeddings.append(normalized.cpu().numpy())

                return np.vstack(all_embeddings).astype(np.float32)
            except Exception as e:
                logger.error(f"Error during neural embedding inference: {e}")

        return self._fallback_embed(formatted_texts)

    def embed_passages(self, passages: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed document chunk passages into 384-d unit vectors."""
        return self.embed_texts(passages, batch_size=batch_size, is_passage=True)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single Arabic search query into a 1D normalized 384-d vector."""
        formatted_query = query
        if self.is_e5_model and not query.startswith("query: "):
            formatted_query = f"query: {query}"

        vectors = self.embed_texts([formatted_query], is_passage=False)
        if len(vectors) > 0:
            return vectors[0]
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    def compute_cosine_similarity(
        self,
        query_vector: np.ndarray,
        chunk_vectors: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between a 1D query vector Q and a 2D matrix of chunk vectors V:
            sim(Q, V_i) = (Q · V_i) / (||Q||_2 * ||V_i||_2)

        Because all embeddings produced by embed_texts() are L2 unit-normalized (||Q||_2 = ||V_i||_2 = 1),
        cosine similarity reduces exactly to the vectorized dot product (V @ Q), enabling fast
        sub-millisecond similarity scoring across all 384-dimensional chunk vectors on CPU.
        Returns geometric similarity levels in [-1.0, 1.0] (NOT statistical probabilities).
        """
        if chunk_vectors.size == 0 or query_vector.size == 0:
            return np.array([], dtype=np.float32)

        scores = np.dot(chunk_vectors, query_vector)
        return np.clip(scores, -1.0, 1.0)

    # -------------------------------------------------------------------------
    # Vector Serialization Helpers (SQLite BLOB Support)
    # -------------------------------------------------------------------------

    @staticmethod
    def vector_to_bytes(vec: np.ndarray) -> bytes:
        """Convert a 1D float32 NumPy array into binary bytes for SQLite BLOB storage."""
        if vec is None:
            return b""
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def bytes_to_vector(blob: bytes) -> Optional[np.ndarray]:
        """Convert binary bytes from SQLite BLOB back into a 1D float32 NumPy array."""
        if not blob:
            return None
        try:
            return np.frombuffer(blob, dtype=np.float32)
        except Exception:
            return None

    # -------------------------------------------------------------------------
    # Embedding Storage / Caching (.npy files)
    # -------------------------------------------------------------------------

    def save_document_embeddings(self, doc_id: int, embeddings: np.ndarray) -> Path:
        """Persist document chunk embeddings as a .npy binary file."""
        target_path = self.storage_dir / f"doc_{doc_id}.npy"
        np.save(target_path, embeddings)
        logger.info(f"Saved {len(embeddings)} vectors for document {doc_id} to {target_path}")
        return target_path

    def load_document_embeddings(self, doc_id: int) -> Optional[np.ndarray]:
        """Load stored chunk embeddings for a document from disk."""
        target_path = self.storage_dir / f"doc_{doc_id}.npy"
        if target_path.exists():
            try:
                return np.load(target_path)
            except Exception as e:
                logger.error(f"Failed to load embeddings for doc {doc_id}: {e}")
        return None

    def delete_document_embeddings(self, doc_id: int) -> bool:
        """Delete stored .npy embedding file when a document is deleted."""
        target_path = self.storage_dir / f"doc_{doc_id}.npy"
        if target_path.exists():
            try:
                target_path.unlink()
                return True
            except Exception as e:
                logger.error(f"Failed to delete {target_path}: {e}")
        return False

    # -------------------------------------------------------------------------
    # Deterministic Resilient Fallback Embedder
    # -------------------------------------------------------------------------

    def _fallback_embed(self, texts: List[str]) -> np.ndarray:
        """Deterministic lightweight fallback embedder using word hashing and L2 normalization."""
        vectors = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for w in text.split():
                h = zlib.crc32(w.encode("utf-8")) % EMBEDDING_DIM
                vectors[i, h] += 1.0
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] /= norm
        return vectors
