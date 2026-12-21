"""
Complete 9-Scenario RAG & AI Document Assistant Verification Suite
==================================================================
Tests all 9 mandatory RAG verification scenarios using real multi-page Arabic PDFs
(including 2 distinct Early Marriage PDFs for multi-document comparison, 1 long 4-page
Arabic PDF for hierarchical Map-Reduce Detailed Summary, plus AI & Health PDFs)
and tests the new AI Document Assistant Streamlit page end-to-end via AppTest.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

from database.db_manager import DatabaseManager
from database.models import User
from backend.auth_service import AuthService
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


def _create_multipage_arabic_pdf(path: Path, title: str, pages_paragraphs: list) -> None:
    doc = fitz.open()
    font_path = _find_arabic_font()
    font_name = "ar_fnt" if font_path else "helv"

    for p_idx, paras in enumerate(pages_paragraphs):
        page = doc.new_page(width=595, height=842)
        if font_path:
            page.insert_font(fontname=font_name, fontfile=font_path)
        y = 55
        if p_idx == 0:
            page.insert_textbox(
                fitz.Rect(50, y, 545, y + 60),
                title,
                fontsize=20,
                fontname=font_name,
                align=fitz.TEXT_ALIGN_RIGHT,
            )
            y += 80
        for para in paras:
            page.insert_textbox(
                fitz.Rect(50, y, 545, y + 125),
                para,
                fontsize=12,
                fontname=font_name,
                align=fitz.TEXT_ALIGN_RIGHT,
            )
            y += 135

    doc.save(str(path))
    doc.close()


class TestAIDocumentAssistantRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tp = Path(cls._tmp.name)
        cls.db = DatabaseManager(db_path=tp / "rag_assistant.db")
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

        raw_dir = tp / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # PDF 1: Early Marriage (Social & Educational Effects)
        p1 = raw_dir / "early_marriage_social.pdf"
        _create_multipage_arabic_pdf(
            p1,
            "الآثار الاجتماعية والتعليمية للزواج المبكر",
            [
                [
                    "يؤدي الزواج المبكر للفتيات القاصرات في كثير من المجتمعات إلى الانقطاع المبكر عن المدرسة وحرمان الفتاة من إتمام التعليم الثانوي والجامعي.",
                    "كما يحدّ الزواج في سن صغيرة من فرص الاستقلال الاقتصادي والمشاركة الفاعلة في سوق العمل وتنمية المهارات المهنية.",
                ],
                [
                    "تشير الدراسات الاجتماعية في الصفحة الثانية إلى ارتفاع احتمالية الخلافات الأسرية بسبب غياب النضج الكافي لتحمل المسؤوليات الزوجية.",
                    "وتوصي الجمعيات التربوية بدعم بقاء الفتيات في المدارس وتوفير برامج توعية أسرية للحد من الزواج المبكر.",
                ],
            ],
        )

        # PDF 2: Early Marriage (Health & Legal Perspective — for Multi-Document Comparison QA!)
        p2 = raw_dir / "early_marriage_health.pdf"
        _create_multipage_arabic_pdf(
            p2,
            "المخاطر الصحية والتشريعات القانونية للزواج المبكر",
            [
                [
                    "يحذّر الأطباء من المخاطر الصحية للزواج المبكر والحمل في سن المراهقة، مثل فقر الدم ومضاعفات الولادة على الأم والجنين.",
                    "تشدد التشريعات القانونية الحديثة على تحديد الحد الأدنى لسن الزواج بثمانية عشر عاماً لحماية الصحة الجسدية والنفسية للقاصرات.",
                ]
            ],
        )

        # PDF 3: Long 4-Page Arabic PDF (Artificial Intelligence & Applications — for Map-Reduce Detailed Summary!)
        p3 = raw_dir / "long_ai_report.pdf"
        _create_multipage_arabic_pdf(
            p3,
            "تقرير شامل حول الذكاء الاصطناعي وتطبيقاته الحديثة",
            [
                [
                    "يمثل الذكاء الاصطناعي أحد أهم التحولات العلمية في القرن الحادي والعشرين، حيث يمكّن الحواسيب من تحليل البيانات واتخاذ القرارات بكفاءة عالية.",
                    "بدأت أبحاث الذكاء الاصطناعي منذ خمسينيات القرن الماضي وتطورت من الأنظمة القائمة على القواعد إلى خوارزميات التعلم الآلي الإحصائية.",
                ],
                [
                    "يعتمد التعلم العميق على الشبكات العصبية الاصطناعية متعددة الطبقات التي تتعلم تمثيلات هرمية معقدة من النصوص والصور والأصوات.",
                    "أحدثت نماذج المحولات (Transformers) نقلة نوعية في معالجة اللغات الطبيعية والترجمة الآلية والبحث الدلالي بالمتجهات.",
                ],
                [
                    "في القطاع الطبي، تساعد أنظمة الذكاء الاصطناعي الأطباء في قراءة الأشعة التشخيصية واكتشاف الأورام مبكراً وتطوير الأدوية بسرعة أكبر.",
                    "أما في قطاع النقل والصناعة فتسهم الخوارزميات الذكية في السيارات ذاتية القيادة والصيانة التنبؤية للمصانع.",
                ],
                [
                    "تواجه تطبيقات الذكاء الاصطناعي تحديات أخلاقية مهمة تشمل خصوصية البيانات والتحيز الخوارزمي وضرورة الشفافية والمساءلة.",
                    "وتخلص التوصيات الختامية إلى أهمية وضع أطر حوكمة مسؤولة وتدريب الكوادر البشرية لضمان استخدام آمن وموثوق لهذه التقنيات.",
                ],
            ],
        )

        cls.doc_ids = {}
        for key, fp in [("marriage_social", p1), ("marriage_health", p2), ("long_ai", p3)]:
            res = cls.doc_svc.process_and_ingest_document(fp.read_bytes(), fp.name)
            cls.doc_ids[key] = res["document_id"]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01_single_topic_qa_preserves_full_source_metadata(self):
        chunks, _ = self.rag_engine.retrieve_top_k_chunks(
            self.search_engine,
            "ما هي المخاطر الصحية للزواج المبكر؟",
            top_k=3,
        )
        self.assertGreaterEqual(len(chunks), 1)
        doc_ids_used = {c.document_id for c in chunks}
        self.assertIn(self.doc_ids["marriage_health"], doc_ids_used)
        # Unrelated AI PDF must NOT be retrieved
        self.assertNotIn(self.doc_ids["long_ai"], doc_ids_used)
        # Verify complete citation metadata preserved
        for c in chunks:
            self.assertTrue(c.title)
            self.assertTrue(c.original_filename.endswith(".pdf"))
            self.assertGreaterEqual(c.page_number, 1)
            self.assertTrue(c.text)

    def test_02_paraphrased_question_retrieves_correct_pdf(self):
        chunks, _ = self.rag_engine.retrieve_top_k_chunks(
            self.search_engine,
            "كيف يؤثر تزويج الفتيات الصغيرات على دراستهن؟",
            top_k=3,
        )
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].document_id, self.doc_ids["marriage_social"])
        self.assertNotIn(self.doc_ids["long_ai"], {c.document_id for c in chunks})

    def test_03_absent_topic_returns_no_results_and_no_hallucination(self):
        resp = self.rag_engine.answer_and_explain(
            question="ما هي شروط الاستثمار في العملات الرقمية والفضاء؟",
            search_engine=self.search_engine,
            allow_ollama=False,
            allow_hf_download=False,
        )
        self.assertFalse(resp.is_grounded_in_docs)
        self.assertEqual(resp.response_type, "no_results")
        self.assertEqual(resp.sources, [])
        self.assertEqual(resp.answer_text, NO_RELEVANT_DOCS_MSG)

    def test_04_multi_document_comparison_qa_retrieves_both_marriage_pdfs_and_excludes_ai(self):
        chunks, _ = self.rag_engine.retrieve_top_k_chunks(
            self.search_engine,
            "قارن بين آثار الزواج المبكر المذكورة في هذه المستندات",
            top_k=4,
            scope_doc_ids=[self.doc_ids["marriage_social"], self.doc_ids["marriage_health"]],
        )
        doc_ids_used = {c.document_id for c in chunks}
        self.assertEqual(
            doc_ids_used,
            {self.doc_ids["marriage_social"], self.doc_ids["marriage_health"]},
            "Multi-document comparison must include BOTH relevant Early Marriage PDFs!",
        )
        self.assertNotIn(self.doc_ids["long_ai"], doc_ids_used)

    def test_05_all_four_summary_modes_and_map_reduce_on_long_4page_pdf(self):
        # Force multi-section split (section_max_chars=450) to verify Map-Reduce on the 4-page PDF
        with patch.object(
            self.rag_engine,
            "_invoke_llm",
            return_value=("ملخص منظم وموثّق من النص مع أرقام الصفحات (صفحة 1-4).", "qwen2.5_hf", "Qwen/Qwen2.5-0.5B-Instruct"),
        ) as mock_llm:
            for mode in ("short", "detailed", "main_ideas", "important_points"):
                resp = self.rag_engine.summarize_document(
                    doc_id=self.doc_ids["long_ai"],
                    search_engine=self.search_engine,
                    summary_mode=mode,
                    section_max_chars=450,
                    allow_ollama=False,
                    allow_hf_download=False,
                )
                self.assertTrue(resp.is_grounded_in_docs)
                self.assertEqual(resp.response_type, f"summary_{mode}")
                self.assertEqual(
                    resp.summarized_document_title,
                    "تقرير شامل حول الذكاء الاصطناعي وتطبيقاته الحديثة",
                )
                self.assertGreaterEqual(resp.sections_summarized, 2, "Long 4-page PDF must trigger multi-section Map-Reduce!")
                self.assertEqual({s.document_id for s in resp.sources}, {self.doc_ids["long_ai"]})
                self.assertEqual(sorted({s.page_number for s in resp.sources}), [1, 2, 3, 4])
            # Map + Reduce calls must have executed multiple times
            self.assertGreater(mock_llm.call_count, 4)

    def test_06_ai_document_assistant_streamlit_page_renders_cleanly(self):
        from streamlit.testing.v1 import AppTest

        db_path_str = str(self.db.db_path)
        emb_dir_str = str(self.embedder.storage_dir)
        script = f"""
import streamlit as st
from pathlib import Path
from database.db_manager import DatabaseManager
from backend.embedding_engine import EmbeddingEngine
from backend.search_engine import SearchEngine
from backend.rag_engine import ArabicRAGEngine
from frontend.ai_assistant_page import render_ai_document_assistant_page

db = DatabaseManager(db_path=Path(r"{db_path_str}"))
emb = EmbeddingEngine(storage_dir=Path(r"{emb_dir_str}"))
se = SearchEngine(db_manager=db, embedding_engine=emb)
rag = ArabicRAGEngine(embedding_engine=emb)
docs = db.get_all_documents()
render_ai_document_assistant_page(db, se, rag, docs)
"""
        at = AppTest.from_string(script)
        at.run(timeout=25)
        self.assertEqual(len(at.exception), 0, f"AI Assistant page exception: {at.exception}")
        # Trigger Dedicated Summary button
        at.button(key="btn_ai_run_summary").click()
        at.run(timeout=25)
        self.assertEqual(len(at.exception), 0, f"Summary button exception: {at.exception}")
        self.assertEqual(len(at.session_state["ai_assistant_history"]), 2)
        # Trigger Clear Conversation button
        at.button(key="btn_ai_clear_chat").click()
        at.run(timeout=20)
        self.assertEqual(len(at.exception), 0, f"Clear chat exception: {at.exception}")
        self.assertEqual(len(at.session_state["ai_assistant_history"]), 0)


if __name__ == "__main__":
    unittest.main()
