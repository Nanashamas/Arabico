"""
Multi-Topic Real Arabic PDF Relevance & Summarization Verification Tests
========================================================================
Tests Exact, Semantic (paraphrase), Hybrid search, and Document Summarization across
4 distinct real Arabic PDF subjects (Early Marriage, Artificial Intelligence, Education, Health)
plus an absent topic and an insufficient-text document, all inside an isolated temp workspace.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

from database.db_manager import DatabaseManager
from database.models import Document
from backend.document_service import DocumentService
from backend.embedding_engine import EmbeddingEngine
from backend.file_manager import FileManager
from backend.search_engine import SearchEngine
from backend.rag_engine import ArabicRAGEngine, NO_RELEVANT_DOCS_MSG


def _find_arabic_font() -> str:
    for cand in (
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
    ):
        if os.path.exists(cand):
            return cand
    return ""


def _create_real_arabic_pdf(path: Path, title: str, paragraphs: list) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    font_path = _find_arabic_font()
    font_name = "ar_fnt" if font_path else "helv"
    if font_path:
        page.insert_font(fontname=font_name, fontfile=font_path)

    page.insert_textbox(fitz.Rect(50, 50, 545, 115), title, fontsize=20, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)
    y = 140
    for para in paragraphs:
        page.insert_textbox(fitz.Rect(50, y, 545, y + 115), para, fontsize=12, fontname=font_name, align=fitz.TEXT_ALIGN_RIGHT)
        y += 125
    doc.save(str(path))
    doc.close()


class TestMultiTopicRelevanceAndSummarization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tp = Path(cls._tmp.name)
        cls.db = DatabaseManager(db_path=tp / "multi_topic.db")
        cls.embedder = EmbeddingEngine(storage_dir=tp / "emb")
        cls.embedder.load_model()
        cls.file_mgr = FileManager(storage_dir=tp / "pdfs")
        cls.doc_svc = DocumentService(
            db_manager=cls.db,
            embedding_engine=cls.embedder,
            file_manager=cls.file_mgr,
        )
        cls.search_engine = SearchEngine(db_manager=cls.db, embedding_engine=cls.embedder)
        cls.rag_engine = ArabicRAGEngine(embedding_engine=cls.embedder)

        raw_dir = tp / "raw_pdfs"
        raw_dir.mkdir(parents=True, exist_ok=True)

        topic_specs = [
            (
                "marriage.pdf",
                "ظاهرة الزواج المبكر وآثارها الاجتماعية",
                [
                    "يعد الزواج المبكر من القضايا الاجتماعية المهمة التي تؤثر على الفتيات القاصرات ومستقبلهن الأسري.",
                    "تؤكد الدراسات أن تزويج الفتيات في سن صغيرة قبل البلوغ الكامل يؤدي إلى تحديات نفسية ومسؤوليات أسرية مبكرة.",
                    "تدعو التوصيات المجتمعية إلى التوعية الأسرية ووضع قوانين تحدد السن القانونية للزواج لحماية الأسرة.",
                ],
            ),
            (
                "ai.pdf",
                "مقدمة في الذكاء الاصطناعي والتعلم العميق",
                [
                    "يعتبر الذكاء الاصطناعي من أبرز فروع علوم الحاسوب التي تهدف إلى بناء خوارزميات ذكية تحاكي التفكير البشري.",
                    "تعتمد الشبكات العصبية الاصطناعية العميقة على طبقات متعددة لاستخراج الأنماط من البيانات الرقمية الضخمة.",
                    "تستخدم نماذج التعلم الآلي في الرؤية الحاسوبية والترجمة الآلية والأنظمة ذاتية القيادة.",
                ],
            ),
            (
                "education.pdf",
                "تطوير التعليم وبناء المناهج الدراسية",
                [
                    "يمثل التعليم المدرسي والجامعي الركيزة الأساسية لتنمية قدرات الطلاب ومهارات التفكير النقدي.",
                    "يسهم تدريب المعلمين وتحديث المناهج التعليمية في رفع جودة المدارس وتحسين التحصيل الدراسي.",
                    "تساعد المنصات الرقمية في دعم التعلم التفاعلي داخل الفصول الدراسية وتوسيع فرص المعرفة.",
                ],
            ),
            (
                "health.pdf",
                "الرعاية الصحية والوقاية من الأمراض",
                [
                    "تركز الرعاية الصحية الوقائية على الفحص الطبي الدوري والتغذية المتوازنة للحفاظ على صحة الإنسان.",
                    "يساعد النشاط البدني المنتظم والنوم الكافي في الوقاية من الأمراض المزمنة مثل السكري وارتفاع ضغط الدم.",
                    "تعمل المستشفيات والعيادات الطبية على توفير اللقاحات وبرامج التوعية الصحية للمجتمع.",
                ],
            ),
        ]

        cls.doc_ids = {}
        for fname, title, paras in topic_specs:
            p = raw_dir / fname
            _create_real_arabic_pdf(p, title, paras)
            res = cls.doc_svc.process_and_ingest_document(p.read_bytes(), fname)
            cls.doc_ids[fname] = res["document_id"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_exact_search_early_marriage_never_returns_ai(self):
        res = self.search_engine.search("الزواج المبكر", mode="Exact")
        returned_ids = [r.document_id for r in res["results"]]
        self.assertEqual(returned_ids, [self.doc_ids["marriage.pdf"]])
        self.assertNotIn(self.doc_ids["ai.pdf"], returned_ids)
        self.assertIn("<mark", res["results"][0].highlighted_passage)

    def test_semantic_paraphrase_search_each_topic_ranks_correct_doc_and_excludes_unrelated(self):
        cases = [
            ("تزويج القاصرات في سن صغيرة", "marriage.pdf", "ai.pdf"),
            ("الشبكات العصبية والخوارزميات الحاسوبية", "ai.pdf", "marriage.pdf"),
            ("تحسين المدارس وتدريب المعلمين والطلاب", "education.pdf", "ai.pdf"),
            ("الوقاية من السكري وضغط الدم والفحص الطبي", "health.pdf", "ai.pdf"),
        ]
        for query, expected_file, forbidden_file in cases:
            res = self.search_engine.search(query, mode="Semantic")
            self.assertGreaterEqual(len(res["results"]), 1, f"No semantic result for {query}")
            self.assertEqual(res["results"][0].document_id, self.doc_ids[expected_file], f"Wrong top doc for {query}")
            returned_ids = [r.document_id for r in res["results"]]
            self.assertNotIn(self.doc_ids[forbidden_file], returned_ids, f"Unrelated doc leaked for {query}")

    def test_hybrid_search_never_leaks_unrelated_ai_document_for_early_marriage(self):
        res = self.search_engine.search("الزواج المبكر", mode="Hybrid")
        returned_ids = [r.document_id for r in res["results"]]
        self.assertIn(self.doc_ids["marriage.pdf"], returned_ids)
        self.assertNotIn(self.doc_ids["ai.pdf"], returned_ids)

    def test_unrelated_topic_returns_zero_results_and_arabic_notice(self):
        unrelated_q = "اقتصاد الفضاء واستكشاف الكواكب البعيدة"
        for mode in ("Exact", "Semantic", "Hybrid"):
            res = self.search_engine.search(unrelated_q, mode=mode)
            self.assertEqual(len(res["results"]), 0, f"Mode {mode} returned unrelated docs for absent topic!")
            self.assertIn("لم يتم العثور على مستندات ذات صلة بهذا الموضوع", res["status_message"])

        with patch.object(self.rag_engine, "_detect_ollama_model", return_value=None), \
             patch.object(self.rag_engine, "_generate_with_hf_qwen", return_value=None):
            rag_resp = self.rag_engine.answer_and_explain(
                question=unrelated_q,
                search_engine=self.search_engine,
                allow_ollama=False,
                allow_hf_download=False,
            )
            self.assertFalse(rag_resp.is_grounded_in_docs)
            self.assertEqual(rag_resp.sources, [])
            self.assertEqual(rag_resp.answer_text, NO_RELEVANT_DOCS_MSG)

    def test_topic_summarization_early_marriage_uses_only_marriage_pdf(self):
        with patch.object(self.rag_engine, "_detect_ollama_model", return_value=None), \
             patch.object(self.rag_engine, "_generate_with_hf_qwen", return_value=None):
            resp = self.rag_engine.answer_and_explain(
                question="لخص لي الزواج المبكر",
                search_engine=self.search_engine,
                allow_ollama=False,
                allow_hf_download=False,
            )
            self.assertTrue(resp.is_grounded_in_docs)
            source_ids = {s.document_id for s in resp.sources}
            self.assertEqual(source_ids, {self.doc_ids["marriage.pdf"]})
            self.assertNotIn("الذكاء الاصطناعي", resp.answer_text)
            self.assertIn("الزواج المبكر", resp.answer_text)

    def test_generic_document_summarization_targets_selected_document_only(self):
        with patch.object(self.rag_engine, "_detect_ollama_model", return_value=None), \
             patch.object(self.rag_engine, "_generate_with_hf_qwen", return_value=None):
            resp = self.rag_engine.answer_and_explain(
                question="لخّص أهم النقاط المذكورة في النص",
                search_engine=self.search_engine,
                selected_doc_id=self.doc_ids["health.pdf"],
                allow_ollama=False,
                allow_hf_download=False,
            )
            self.assertTrue(resp.is_grounded_in_docs)
            self.assertEqual({s.document_id for s in resp.sources}, {self.doc_ids["health.pdf"]})
            self.assertIn("الرعاية الصحية", resp.answer_text)
            self.assertNotIn("الذكاء الاصطناعي", resp.answer_text)

    def test_summarization_refuses_fake_summary_when_extracted_text_insufficient(self):
        sparse_doc = Document(
            original_filename="blank.pdf",
            extracted_title="مستند فارغ",
            confirmed_title="مستند فارغ",
            final_filename="مستند فارغ.pdf",
            file_path="blank.pdf",
            page_count=1,
            file_size_bytes=512,
            extraction_method="ocr",
            full_text="نص قصير",
        )
        sparse_id = self.db.insert_document(sparse_doc)
        try:
            resp = self.rag_engine.answer_and_explain(
                question="ما هي الفكرة الأساسية في المستند؟",
                search_engine=self.search_engine,
                selected_doc_id=sparse_id,
                allow_ollama=False,
                allow_hf_download=False,
            )
            self.assertFalse(resp.is_grounded_in_docs)
            self.assertEqual(resp.sources, [])
            self.assertIn("لا يتوفر نص مستخرج كافٍ", resp.answer_text)
        finally:
            self.db.delete_document(sparse_id)


if __name__ == "__main__":
    unittest.main()
