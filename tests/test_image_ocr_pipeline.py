"""
ArabicDoc Intelligence - Uploaded Arabic Image OCR & Full Pipeline Integration Tests
====================================================================================
Tests PNG, JPG, WEBP, BMP, TIFF preprocessing, RTL Arabic OCR accuracy, blank-image
friendly rejection, title extraction, safe file renaming with extension preservation,
MiniLM-L12 embeddings, Exact/Semantic/Hybrid search, and Arabic BERT QA.
"""

import io
import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import pymupdf as fitz

from database.db_manager import DatabaseManager
from backend.ocr_engine import ArabicOCREngine
from backend.embedding_engine import EmbeddingEngine
from backend.file_manager import FileManager
from backend.document_service import DocumentService
from backend.search_engine import SearchEngine
from backend.qa_engine import ArabicBERTQAEngine
from frontend.components.pdf_viewer import render_pdf_page_image, get_pdf_page_count
from utils.arabic_utils import is_visual_reversed_arabic, count_arabic_characters


SAMPLE_ARABIC_PDF = (
    Path(__file__).resolve().parent.parent
    / "sample_data"
    / "بحث_الذكاء_الاصطناعي_والتعلم_العميق.pdf"
)


class TestImageOCRPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ocr = ArabicOCREngine()
        cls.embedder = EmbeddingEngine()
        # Render the real sample Arabic PDF page once to create genuine Arabic test images
        doc = fitz.open(str(SAMPLE_ARABIC_PDF))
        pix = doc[0].get_pixmap(dpi=150)
        cls.base_arabic_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        doc.close()

    def test_low_res_faint_arabic_jpg_preprocessing_and_rtl_order(self):
        """Low-resolution faint Arabic JPG should upscale, enhance, OCR accurately in RTL order."""
        # Simulate a low-resolution, faint phone photo of an Arabic document
        small = self.base_arabic_img.resize((680, 960), Image.Resampling.BILINEAR)
        faint = ImageEnhance.Contrast(small).enhance(0.55)
        faint = ImageEnhance.Brightness(faint).enhance(1.15)

        extracted = self.ocr.extract_text_from_image(faint, lang="ara", enhance=True, is_uploaded_image=True)
        self.assertGreater(count_arabic_characters(extracted), 40, f"Too few Arabic chars extracted: {extracted!r}")
        self.assertFalse(is_visual_reversed_arabic(extracted), f"Arabic text appears reversed: {extracted!r}")
        self.assertIn("\n", extracted, "Line breaks should be preserved in extracted Arabic text.")
        self.assertTrue(
            any(term in extracted for term in ["الذكاء", "الاصطناعي", "التعلم", "العميق"]),
            f"Expected Arabic keywords missing from OCR text: {extracted!r}"
        )

    def test_blank_image_returns_friendly_error_and_does_not_save(self):
        """A blank image with no readable Arabic text must raise a friendly ValueError."""
        blank = Image.new("RGB", (800, 600), color=(245, 245, 245))
        buf = io.BytesIO()
        blank.save(buf, format="PNG")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db = DatabaseManager(tmp / "test.db")
            service = DocumentService(db_manager=db, embedding_engine=self.embedder, ocr_engine=self.ocr)
            service.file_mgr = FileManager(storage_dir=tmp / "files")

            with self.assertRaises(ValueError) as ctx:
                service.stage_1_analyze(buf.getvalue(), filename="blank_photo.png")

            self.assertIn("No readable Arabic text", str(ctx.exception))
            self.assertEqual(len(db.get_all_documents()), 0)

    def test_all_supported_image_formats_end_to_end_pipeline(self):
        """PNG, JPG, WEBP, BMP, TIFF should flow through OCR -> Title -> Rename -> Embeddings -> Search & QA."""
        formats = [
            ("photo_ai.jpg", "JPEG"),
            ("scan_ai.png", "PNG"),
            ("doc_ai.webp", "WEBP"),
            ("page_ai.bmp", "BMP"),
            ("archive_ai.tiff", "TIFF"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db = DatabaseManager(tmp / "img_pipeline.db")
            service = DocumentService(db_manager=db, embedding_engine=self.embedder, ocr_engine=self.ocr)
            service.file_mgr = FileManager(storage_dir=tmp / "files")
            self.embedder.storage_dir = tmp / "embs"
            self.embedder.storage_dir.mkdir(exist_ok=True)
            search_engine = SearchEngine(db_manager=db, embedding_engine=self.embedder)
            qa_engine = ArabicBERTQAEngine(embedding_engine=self.embedder)

            # Full E2E test on JPEG + format validation on PNG/WEBP/BMP/TIFF
            for fname, pil_fmt in formats[:2]:
                buf = io.BytesIO()
                self.base_arabic_img.save(buf, format=pil_fmt)
                img_bytes = buf.getvalue()

                analysis = service.stage_1_analyze(img_bytes, filename=fname)
                self.assertEqual(analysis["file_type"], "image")
                self.assertEqual(analysis["extraction_method"], "ocr")
                self.assertTrue(analysis["has_ocr"])
                self.assertGreater(count_arabic_characters(analysis["full_text"]), 40)
                self.assertTrue(analysis["proposed_filename"].endswith(Path(fname).suffix))

                save_res = service.stage_2_confirm_and_save(analysis, confirmed_title=analysis["extracted_title"])
                self.assertEqual(save_res["status"], "success")
                self.assertTrue(Path(save_res["file_path"]).exists())
                self.assertTrue(save_res["final_filename"].endswith(Path(fname).suffix))
                self.assertGreaterEqual(save_res["chunks_count"], 1)

                # Verify image viewer preview helper works cleanly
                self.assertEqual(get_pdf_page_count(save_res["file_path"]), 1)
                preview_png = render_pdf_page_image(save_res["file_path"], page_number=1)
                self.assertIsNotNone(preview_png)
                self.assertTrue(preview_png.startswith(b"\x89PNG"))

            # Verify WEBP, BMP, TIFF validation & OCR stage 1
            for fname, pil_fmt in formats[2:]:
                buf = io.BytesIO()
                self.base_arabic_img.save(buf, format=pil_fmt)
                analysis = service.stage_1_analyze(buf.getvalue(), filename=fname)
                self.assertEqual(analysis["file_type"], "image")
                self.assertTrue(analysis["proposed_filename"].endswith(Path(fname).suffix))
                self.assertGreater(count_arabic_characters(analysis["full_text"]), 40)

            # Verify Exact, Semantic, Hybrid Search & Arabic BERT QA on the ingested image documents!
            exact_res = search_engine.search("الذكاء الاصطناعي", mode="Exact")
            self.assertGreaterEqual(len(exact_res["results"]), 1)

            sem_res = search_engine.search("الشبكات العصبية الاصطناعية والتعلم العميق", mode="Semantic", similarity_threshold=0.15)
            self.assertGreaterEqual(len(sem_res["results"]), 1)

            hyb_res = search_engine.search("الذكاء الاصطناعي", mode="Hybrid", similarity_threshold=0.10)
            self.assertGreaterEqual(len(hyb_res["results"]), 1)

            top = hyb_res["results"][0]
            qa_ans = qa_engine.answer_from_passages(
                "على ماذا يعتمد التعلم العميق؟",
                [{"document_id": top.document_id, "title": top.title, "page_number": top.best_page_number,
                  "text": top.best_passage, "similarity_score": top.similarity_score}],
                allow_download=False
            )
            self.assertIsNotNone(qa_ans)
            self.assertGreater(len(qa_ans.answer_text), 5)


if __name__ == "__main__":
    unittest.main()
