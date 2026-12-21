"""
ArabicDoc Intelligence - Unit Tests for Auth Service, Arabic BERT QA & Upgraded Workspace
=========================================================================================
Verifies PBKDF2 authentication, SQLite session persistence, extractive QA span extraction,
and upgraded frontend module imports.
"""

import unittest
import tempfile
from pathlib import Path

from database.db_manager import DatabaseManager
from backend.auth_service import AuthService
from backend.embedding_engine import EmbeddingEngine
from backend.qa_engine import ArabicBERTQAEngine


class TestAuthAndQA(unittest.TestCase):

    def test_auth_signup_signin_session_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = DatabaseManager(Path(tmpdir) / "auth_test.db")
            auth = AuthService(db)

            ok, msg, payload = auth.sign_up("Nadia Karim", "nadia@uni.edu", "securePass1", "securePass1")
            self.assertTrue(ok, msg)
            self.assertIsNotNone(payload)
            token = payload["token"]

            # Duplicate email rejected
            ok_dup, _, _ = auth.sign_up("Nadia Again", "nadia@uni.edu", "securePass1", "securePass1")
            self.assertFalse(ok_dup)

            # Session restore works
            restored = auth.restore_session(token)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.email, "nadia@uni.edu")

            # Sign out revokes session
            auth.sign_out(token)
            self.assertIsNone(auth.restore_session(token))

            # Sign in succeeds with right password and fails with wrong password
            ok_in, _, payload_in = auth.sign_in("nadia@uni.edu", "securePass1")
            self.assertTrue(ok_in)
            self.assertIsNotNone(payload_in["token"])

            ok_bad, _, _ = auth.sign_in("nadia@uni.edu", "wrong_pw")
            self.assertFalse(ok_bad)

    def test_arabic_bert_qa_extractive_span_and_highlight(self):
        emb = EmbeddingEngine()
        qa = ArabicBERTQAEngine(embedding_engine=emb)
        passages = [
            {
                "document_id": 7,
                "title": "مقدمة في الذكاء الاصطناعي",
                "page_number": 2,
                "similarity_score": 0.84,
                "text": (
                    "تتطور تقنيات الحوسبة بسرعة كبيرة. "
                    "يعتمد التعلم العميق على الشبكات العصبية الاصطناعية متعددة الطبقات لاستخراج الأنماط المعقدة."
                )
            }
        ]
        answer = qa.answer_from_passages(
            "على ماذا يعتمد التعلم العميق؟",
            passages,
            top_k=1,
            allow_download=False
        )
        self.assertIsNotNone(answer)
        self.assertEqual(answer.document_id, 7)
        self.assertEqual(answer.page_number, 2)
        self.assertIn("الشبكات العصبية", answer.answer_text)
        self.assertIn("<mark", answer.highlighted_context)

    def test_upgraded_frontend_imports(self):
        from frontend.auth_page import render_auth_page
        from frontend.chat_workspace import render_chat_workspace
        self.assertTrue(callable(render_auth_page))
        self.assertTrue(callable(render_chat_workspace))

    def test_safe_filename_sanitization_and_duplicate_handling(self):
        from backend.file_manager import FileManager
        with tempfile.TemporaryDirectory() as tmpdir:
            fm = FileManager(storage_dir=Path(tmpdir))
            dirty_title = 'تقرير: الذكاء/الاصطناعي? * "2026" <نسخة>|\\أولى'
            fn1, p1 = fm.save_and_rename_pdf(b"%PDF-1.4 one", dirty_title, "orig.pdf")
            fn2, p2 = fm.save_and_rename_pdf(b"%PDF-1.4 two", dirty_title, "orig.pdf")
            fn3, p3 = fm.save_and_rename_pdf(b"%PDF-1.4 three", dirty_title, "orig.pdf")

            # No forbidden Windows chars remain
            for fn in (fn1, fn2, fn3):
                for bad in r'\/:*?"<>|':
                    self.assertNotIn(bad, fn)

            # Duplicate suffixes _2, _3 preserve all files without overwriting
            self.assertTrue(fn1.endswith(".pdf"))
            self.assertTrue(fn2.endswith("_2.pdf"))
            self.assertTrue(fn3.endswith("_3.pdf"))
            self.assertEqual(p1.read_bytes(), b"%PDF-1.4 one")
            self.assertEqual(p2.read_bytes(), b"%PDF-1.4 two")
            self.assertEqual(p3.read_bytes(), b"%PDF-1.4 three")


if __name__ == "__main__":
    unittest.main()
