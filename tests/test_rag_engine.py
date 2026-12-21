"""
Unit & integration tests for the Week 12 Grounded Arabic RAG Engine and UI rendering.
Uses an isolated temporary SQLite database so the user's real storage/arabic_doc.db is untouched.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from database.db_manager import DatabaseManager
from database.models import Document, DocumentChunk
from backend.embedding_engine import EmbeddingEngine
from backend.search_engine import SearchEngine
from backend.rag_engine import ArabicRAGEngine, RAGSourceChunk


class TestArabicRAGEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = EmbeddingEngine()
        cls.embedder.load_model()

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_rag.db"
        self.db = DatabaseManager(db_path=self.db_path)
        self.search_engine = SearchEngine(db_manager=self.db, embedding_engine=self.embedder)
        self.rag_engine = ArabicRAGEngine(embedding_engine=self.embedder)

        # Insert a realistic Arabic document with 2 chunks
        doc = Document(
            original_filename="marriage_guide.pdf",
            extracted_title="الزواج وبناء الأسرة السعيدة",
            confirmed_title="الزواج وبناء الأسرة السعيدة",
            final_filename="الزواج_وبناء_الأسرة_السعيدة.pdf",
            file_path=str(Path(self.tmp_dir.name) / "الزواج_وبناء_الأسرة_السعيدة.pdf"),
            page_count=2,
            file_size_bytes=2048,
            extraction_method="ocr",
            full_text=(
                "يقوم الزواج الناجح على المودة والرحمة والتفاهم المتبادل بين الزوجين، "
                "ويعد الحوار الهادئ أساس حل المشكلات الأسرية.\n"
                "كما يساهم التخطيط المالي المشترك واحترام المسؤوليات في استقرار الأسرة."
            ),
        )
        self.doc_id = self.db.insert_document(doc)

        c1_text = (
            "يقوم الزواج الناجح على المودة والرحمة والتفاهم المتبادل بين الزوجين، "
            "ويعد الحوار الهادئ أساس حل المشكلات الأسرية."
        )
        c2_text = (
            "يساهم التخطيط المالي المشترك واحترام المسؤوليات اليومية في استقرار الأسرة "
            "وتعزيز الثقة المتبادلة بين أفرادها."
        )
        vecs = self.embedder.embed_passages([c1_text, c2_text])
        chunks = [
            DocumentChunk(
                document_id=self.doc_id,
                page_number=1,
                chunk_index=0,
                raw_text=c1_text,
                clean_text=c1_text,
                embedding=vecs[0].astype("float32").tobytes(),
            ),
            DocumentChunk(
                document_id=self.doc_id,
                page_number=2,
                chunk_index=1,
                raw_text=c2_text,
                clean_text=c2_text,
                embedding=vecs[1].astype("float32").tobytes(),
            ),
        ]
        self.db.insert_chunks(chunks)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_retrieve_top_k_chunks_reuses_minilm_and_returns_original_text(self):
        chunks, elapsed_ms = self.rag_engine.retrieve_top_k_chunks(
            search_engine=self.search_engine,
            question="ما هي أسس الزواج الناجح؟",
            top_k=2,
        )
        self.assertGreaterEqual(len(chunks), 1)
        self.assertLessEqual(len(chunks), 2)
        self.assertEqual(chunks[0].document_id, self.doc_id)
        self.assertEqual(chunks[0].title, "الزواج وبناء الأسرة السعيدة")
        self.assertIn("المودة والرحمة", chunks[0].text)
        self.assertGreater(chunks[0].similarity_score, 0.2)
        self.assertGreaterEqual(elapsed_ms, 0.0)

    def test_build_grounded_prompt_contains_strict_rules_and_original_passages(self):
        chunks = [
            RAGSourceChunk(
                document_id=1,
                title="الزواج وبناء الأسرة السعيدة",
                page_number=1,
                chunk_index=0,
                text="يقوم الزواج الناجح على المودة والرحمة.",
                similarity_score=0.82,
            )
        ]
        sys_p, user_p = ArabicRAGEngine.build_grounded_prompt("اشرح لي عن الزواج", chunks)
        self.assertIn("اعتماداً فقط على المقتطفات النصية", sys_p)
        self.assertIn("لم تكن الإجابة موجودة في السياق المرفق", sys_p)
        self.assertIn("الزواج وبناء الأسرة السعيدة", user_p)
        self.assertIn("الصفحة: 1", user_p)
        self.assertIn("يقوم الزواج الناجح على المودة والرحمة.", user_p)
        self.assertIn("اشرح لي عن الزواج", user_p)

    def test_answer_and_explain_with_mocked_ollama(self):
        with patch.object(self.rag_engine, "_detect_ollama_model", return_value="qwen2.5:0.5b"), \
             patch.object(
                 self.rag_engine,
                 "_generate_with_ollama",
                 return_value="يقوم الزواج الناجح بحسب النص (صفحة 1) على المودة والرحمة والتفاهم والحوار الهادئ."
             ):
            resp = self.rag_engine.answer_and_explain(
                question="اشرح لي عن الزواج الناجح",
                search_engine=self.search_engine,
                top_k=3,
            )
            self.assertEqual(resp.backend_used, "ollama")
            self.assertIn("Ollama (qwen2.5:0.5b)", resp.model_name)
            self.assertIn("المودة والرحمة", resp.answer_text)
            self.assertGreaterEqual(len(resp.sources), 1)
            self.assertTrue(resp.is_grounded_in_docs)

    def test_answer_and_explain_graceful_fallback_when_no_local_llm(self):
        with patch.object(self.rag_engine, "_detect_ollama_model", return_value=None), \
             patch.object(self.rag_engine, "_generate_with_hf_qwen", return_value=None):
            resp = self.rag_engine.answer_and_explain(
                question="ما هي الفكرة الأساسية؟",
                search_engine=self.search_engine,
                top_k=3,
                selected_doc_id=self.doc_id,
                allow_ollama=True,
                allow_hf_download=False,
            )
            self.assertEqual(resp.backend_used, "grounded_fallback")
            self.assertIn("الزواج وبناء الأسرة السعيدة", resp.answer_text)
            self.assertIsNotNone(resp.fallback_notice)
            self.assertGreaterEqual(len(resp.sources), 1)

    def test_rag_empty_library_returns_clean_arabic_message(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            empty_db = DatabaseManager(db_path=Path(empty_dir) / "empty.db")
            empty_se = SearchEngine(db_manager=empty_db, embedding_engine=self.embedder)
            resp = self.rag_engine.answer_and_explain(
                question="ما هي الفكرة الأساسية؟",
                search_engine=empty_se,
                allow_ollama=False,
                allow_hf_download=False,
            )
            self.assertFalse(resp.is_grounded_in_docs)
            self.assertEqual(resp.sources, [])
            self.assertIn("لم يتم العثور على مستندات ذات صلة بهذا الموضوع", resp.answer_text)

    def test_rag_ui_panel_renders_cleanly_without_raw_html(self):
        from streamlit.testing.v1 import AppTest

        script = """
import streamlit as st
from backend.rag_engine import RAGResponse, RAGSourceChunk
from frontend.chat_workspace import _render_rag_answer_panel

resp = RAGResponse(
    question="اشرح لي عن الزواج",
    answer_text="يقوم الزواج الناجح على المودة والرحمة والتفاهم المتبادل.",
    sources=[
        RAGSourceChunk(
            document_id=1,
            title="الزواج هو الحل",
            page_number=1,
            chunk_index=0,
            text="يقوم الزواج الناجح على المودة والرحمة.",
            similarity_score=0.78,
        )
    ],
    backend_used="qwen2.5_hf",
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    retrieval_time_ms=42.5,
    generation_time_ms=1850.0,
    grounded_prompt="[SYSTEM] strict rules\\n[USER] السياق",
)
_render_rag_answer_panel(resp)
"""
        at = AppTest.from_string(script)
        at.run(timeout=20)
        self.assertEqual(len(at.exception), 0, f"Unexpected Streamlit exceptions: {at.exception}")
        for md in at.markdown:
            self.assertNotIn("<div", md.value)
            self.assertNotIn("<span", md.value)

    def test_hardware_compatibility_and_ollama_status_errors(self):
        import io
        import json as _json

        hw = ArabicRAGEngine.check_hardware_compatibility(min_ram_gib=0.5)
        self.assertTrue(hw["cpu_64bit"])
        self.assertGreaterEqual(hw["cpu_cores"], 1)
        self.assertTrue(hw["is_compatible"])

        # 1. Server unreachable -> ollama_not_running
        dead_eng = ArabicRAGEngine(
            embedding_engine=self.embedder,
            ollama_base_url="http://127.0.0.1:19999",
            required_ollama_model="qwen2.5:3b",
        )
        st_off = dead_eng.check_ollama_status(timeout=0.2)
        self.assertFalse(st_off["server_running"])
        self.assertEqual(st_off["error_code"], "ollama_not_running")
        self.assertIn("not running", st_off["error_message"])

        # 2. Server running, but qwen2.5:3b not installed -> model_not_installed
        class _FakeResp:
            def __init__(self, payload):
                self._buf = io.BytesIO(_json.dumps(payload).encode("utf-8"))
            def read(self):
                return self._buf.read()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def _mock_urlopen_missing(req, timeout=0.8):
            if req.full_url.endswith("/api/tags"):
                return _FakeResp({"models": [{"name": "llama3.2:1b"}]})
            return _FakeResp({"models": []})

        with patch("urllib.request.urlopen", side_effect=_mock_urlopen_missing):
            st_miss = dead_eng.check_ollama_status(timeout=0.2)
            self.assertTrue(st_miss["server_running"])
            self.assertFalse(st_miss["required_model_installed"])
            self.assertEqual(st_miss["error_code"], "model_not_installed")
            self.assertIn("ollama pull qwen2.5:3b", st_miss["error_message"])

        # 3. Server running AND qwen2.5:3b installed -> ready=True
        def _mock_urlopen_ready(req, timeout=0.8):
            if req.full_url.endswith("/api/tags"):
                return _FakeResp({"models": [{"name": "qwen2.5:3b"}]})
            return _FakeResp({"models": [{"name": "qwen2.5:3b", "size": 2100000000}]})

        with patch("urllib.request.urlopen", side_effect=_mock_urlopen_ready):
            st_ok = dead_eng.check_ollama_status(timeout=0.2)
            self.assertTrue(st_ok["ready"])
            self.assertTrue(st_ok["required_model_installed"])
            self.assertEqual(st_ok["resolved_model_name"], "qwen2.5:3b")


if __name__ == "__main__":
    unittest.main()
