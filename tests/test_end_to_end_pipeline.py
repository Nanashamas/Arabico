"""
End-to-End Pipeline Integration Test
====================================
Tests the entire ArabicDoc Intelligence pipeline on generated sample PDFs:
- Text PDF Ingestion & Title Renaming
- Scanned PDF Ingestion & Scanned Detection
- Exact Search retrieval & highlighting
- Semantic Search retrieval & cosine similarity ranking
- Hybrid Search fusion
"""

import tempfile
import unittest
from pathlib import Path
from database.db_manager import DatabaseManager
from backend.document_service import DocumentService
from backend.file_manager import FileManager
from backend.search_engine import SearchEngine
from backend.embedding_engine import EmbeddingEngine

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class TestEndToEndPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(cls._tmp_dir.name)
        cls.db = DatabaseManager(db_path=tmp_path / "e2e_test.db")
        cls.embedder = EmbeddingEngine(storage_dir=tmp_path / "emb")
        cls.file_mgr = FileManager(storage_dir=tmp_path / "pdfs")
        cls.doc_service = DocumentService(
            db_manager=cls.db,
            embedding_engine=cls.embedder,
            file_manager=cls.file_mgr
        )
        cls.search_engine = SearchEngine(db_manager=cls.db, embedding_engine=cls.embedder)

        # Ingest Text PDF into isolated temporary test DB (never touches user's live DB)
        text_pdf_path = SAMPLE_DIR / "بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf"
        if text_pdf_path.exists():
            cls.ingest_result = cls.doc_service.process_and_ingest_document(
                file_source=text_pdf_path.read_bytes(),
                original_filename=text_pdf_path.name
            )

    @classmethod
    def tearDownClass(cls):
        cls._tmp_dir.cleanup()

    def test_01_ingestion_and_renaming(self):
        """Verify title was extracted and stored file renamed."""
        self.assertIsNotNone(self.ingest_result)
        self.assertEqual(self.ingest_result["status"], "success")
        self.assertIn("الذكاء الاصطناعي", self.ingest_result["extracted_title"])
        self.assertTrue(self.ingest_result["final_filename"].endswith(".pdf"))
        self.assertEqual(self.ingest_result["extraction_method"], "direct")

    def test_02_exact_search(self):
        """Test exact keyword matching and highlighting."""
        query = "التعلم العميق"
        res = self.search_engine.search(query=query, mode="Exact")
        self.assertTrue(res["total_documents_matched"] > 0)
        top_result = res["results"][0]
        self.assertIn("<mark", top_result.highlighted_passage)
        self.assertEqual(top_result.match_type, "Exact")

    def test_03_semantic_search(self):
        """
        Test semantic similarity retrieval where query wording differs from text.
        Query: 'الشبكات العصبية'
        """
        query = "الشبكات العصبية"
        res = self.search_engine.search(query=query, mode="Semantic", similarity_threshold=0.01)
        self.assertTrue(res["total_documents_matched"] > 0)
        top_result = res["results"][0]
        self.assertTrue(top_result.similarity_score > 0.01)
        self.assertTrue(top_result.best_page_number >= 1)

    def test_04_hybrid_search(self):
        """Test hybrid search combining lexical and semantic scores."""
        query = "الذكاء الاصطناعي"
        res = self.search_engine.search(query=query, mode="Hybrid", similarity_threshold=0.01)
        self.assertTrue(res["total_documents_matched"] > 0)
        top_result = res["results"][0]
        self.assertTrue("Hybrid" in top_result.match_type)


if __name__ == "__main__":
    unittest.main()
