"""
Unit Tests for Arabic Chunking Engine
"""

import unittest
from backend.chunking import ArabicChunker
from database.models import DocumentChunk


class TestArabicChunking(unittest.TestCase):

    def setUp(self):
        self.chunker = ArabicChunker(chunk_size_words=20, chunk_overlap_words=5, min_chunk_words=5)

    def test_chunk_page_preserves_page_number(self):
        pages_data = [
            {
                "page_number": 1,
                "text": "الذكاء الاصطناعي هو سلوك وخصائص معينة تتسم بها البرامج الحاسوبية. تجعلها تحاكي القدرات الذهنية البشرية وأنماط عملها."
            },
            {
                "page_number": 2,
                "text": "معالجة اللغات الطبيعية هي فرع من فروع علم الحاسوب والذكاء الاصطناعي المعني بتفاعل الحواسيب واللغات الطبيعية البشرية."
            }
        ]

        chunks = self.chunker.chunk_document_pages(pages_data, document_id=1)
        self.assertTrue(len(chunks) >= 2)

        # Check page provenance
        page1_chunks = [c for c in chunks if c.page_number == 1]
        page2_chunks = [c for c in chunks if c.page_number == 2]

        self.assertTrue(len(page1_chunks) >= 1)
        self.assertTrue(len(page2_chunks) >= 1)
        self.assertEqual(page1_chunks[0].page_number, 1)
        self.assertEqual(page2_chunks[0].page_number, 2)


if __name__ == "__main__":
    unittest.main()
