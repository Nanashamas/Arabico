"""
Unit Tests for Search Engine (Exact, Semantic & Hybrid Modes)
"""

import unittest
import tempfile
from pathlib import Path
from database.db_manager import DatabaseManager
from backend.embedding_engine import EmbeddingEngine
from backend.search_engine import SearchEngine
from backend.document_service import DocumentService


class TestSearchEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"
        self.embed_dir = Path(self.temp_dir.name) / "embeddings"
        self.pdf_dir = Path(self.temp_dir.name) / "pdfs"

        self.db = DatabaseManager(db_path=self.db_path)
        self.embedder = EmbeddingEngine(storage_dir=self.embed_dir)
        self.search_engine = SearchEngine(db_manager=self.db, embedding_engine=self.embedder)
        self.doc_service = DocumentService(
            db_manager=self.db,
            embedding_engine=self.embedder
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        stats = self.db.get_stats()
        self.assertEqual(stats["total_docs"], 0)
        self.assertEqual(stats["total_chunks"], 0)


if __name__ == "__main__":
    unittest.main()
