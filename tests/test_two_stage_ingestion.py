import tempfile
import unittest
from pathlib import Path

from backend.document_service import DocumentService
from backend.embedding_engine import EmbeddingEngine
from backend.file_manager import FileManager
from database.db_manager import DatabaseManager


class TestTwoStageIngestion(unittest.TestCase):
    def test_two_stage_analysis_confirmation_and_cleanup(self):
        pdf_path = Path("sample_data/بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf")
        self.assertTrue(pdf_path.exists())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            db = DatabaseManager(db_path=tmp_p / "stage_test.db")
            embedder = EmbeddingEngine(storage_dir=tmp_p / "emb")
            file_mgr = FileManager(storage_dir=tmp_p / "pdfs")
            doc_svc = DocumentService(db_manager=db, embedding_engine=embedder, file_manager=file_mgr)

            # Stage 1: Pre-save analysis
            analysis = doc_svc.stage_1_analyze(pdf_path.read_bytes(), pdf_path.name)
            self.assertEqual(analysis["status"], "analyzed")
            self.assertEqual(analysis["extraction_method"], "direct")
            self.assertGreaterEqual(len(analysis["title_candidates"]), 1)
            self.assertIn("الذكاء الاصطناعي", analysis["extracted_title"])

            # Stage 2: User-confirmed title & physical renaming
            custom_title = "بحث متقدم في الذكاء الاصطناعي وتطبيقاته"
            result = doc_svc.stage_2_confirm_and_save(analysis, confirmed_title=custom_title)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["confirmed_title"], custom_title)
            self.assertTrue(result["final_filename"].startswith(custom_title))
            self.assertTrue(Path(result["file_path"]).exists())
            self.assertGreaterEqual(result["pages_stored"], 1)
            self.assertGreaterEqual(result["chunks_count"], 1)
            self.assertGreaterEqual(result["embeddings_count"], 1)

            # Delete must remove DB record, physical PDF, and .npy embeddings
            doc_id = result["document_id"]
            self.assertTrue(doc_svc.delete_document(doc_id))
            self.assertFalse(Path(result["file_path"]).exists())
            self.assertFalse((tmp_p / "emb" / f"doc_{doc_id}.npy").exists())
            self.assertIsNone(db.get_document_by_id(doc_id))


if __name__ == "__main__":
    unittest.main()
